"""Drive ATTER with the keyboard in its own window.

Usage: python scripts/teleop.py [--scene scene|slope|bump|arena] [--version v1]

  W / S      forward / backward       Space   stop
  A / D      left / right             R       reset
  Q / E      turn left / right        Shift   hold for the rough gait
  T          slow mode on / off
  G          terrain mode on / off: high steps for small obstacles, simulation only
  J          jump on the spot, only while standing still and level, simulation only
  W/A/S/D+J  hold the direction and press J: dash that way, simulation only
  Mouse drag turns the camera, the wheel zooms, Esc closes the window.
"""
import argparse
import math
import time
from collections import deque

import glfw
import mujoco
import numpy as np

from atter.kinematics import JOINTS
from atter.teleop import Teleop
from walk import FALL_TILT, SCENES, SETTLE_TIME, ServoLink, imu_up, load

KEYS = {
    **{getattr(glfw, f"KEY_{name}"): name for name in "WASDQETGJ"},
    glfw.KEY_LEFT_SHIFT: "SHIFT",
    glfw.KEY_RIGHT_SHIFT: "SHIFT",
    glfw.KEY_SPACE: "SPACE",
}
MAX_CATCH_UP = 0.05  # s of simulation per frame; a slow computer runs in slow motion
ZONE_MARGIN = 0.15  # m, about where the first foot enters a zone
DRAG = 0.25  # deg of camera rotation per pixel
GAIT_NAMES = {"normal": "trot"}  # names that differ between the teleop and the config
RMS_TIME = 1.0  # s after a change of limits before the RMS counts
SPEED_WINDOW = {False: 0.7, True: 3.2}  # s, one round of steps of the trot and the rough gait
HELP = "W/S\nA/D\nQ/E\nShift\nT\nG\nJ\nW/A/S/D + J\nSpace\nR\nMouse", (
    "forward / backward\nleft / right\nturn\nrough gait (slope, bump)\nslow mode on / off\nterrain mode on / off (simulation only)\njump (simulation only)\ndash (simulation only)\nstop\nreset\ncamera, zoom"
)


class Simulation:
    """The robot in MuJoCo, driven by a Teleop. Knows nothing about the window."""

    def __init__(self, config, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.teleop = Teleop(config, model.opt.timestep)
        self.config = config
        self.available = config["servo"]["stall_torque"]
        self.names = [f"{leg}_{joint}" for leg in config["legs"] for joint in JOINTS]
        self.actuators = [model.actuator(name).id for name in self.names]
        self.feet = [model.geom(f"{leg}_foot").id for leg in config["legs"]]
        # Zones of the arena: name, centre and half size.
        self.zones = [
            (site.name.removeprefix("zone_").replace("_", " "), site.pos[:2], site.size[:2])
            for site in map(model.site, range(model.nsite)) if site.name.startswith("zone_")
        ]
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        self.teleop.reset()
        timestep = self.model.opt.timestep
        self.link = ServoLink(self.teleop.gait.angles, self.config["servo"]["command_rate"], timestep)
        for _ in range(round(SETTLE_TIME / timestep)):
            mujoco.mj_step(self.model, self.data)
        self.tilt = self.max_tilt = 0.0
        self.torque = np.zeros(len(self.names))
        self.fell = False
        self.jumping = False
        self.jump_height = None  # m, of the last jump or dash
        self.dash = None  # direction in the world, only for a dash
        self.dash_length = 0.0  # m
        self.average_limit = self.wanted_limit()
        self.limit_until = 0.0  # s, simulation time
        self.clear_load()
        self.track = deque(maxlen=round(max(SPEED_WINDOW.values()) / self.model.opt.timestep))

    def step(self):
        self.follow_limit()
        if not self.fell:
            self.data.ctrl[self.actuators] = self.link(self.teleop.update(imu_up(self.data)))
        self.follow_jump()
        mujoco.mj_step(self.model, self.data)
        rotation = self.data.body("base").xmat.reshape(3, 3)
        self.tilt = math.degrees(math.acos(np.clip(rotation[2, 2], -1, 1)))
        self.max_tilt = max(self.max_tilt, self.tilt)
        self.fell |= self.tilt >= FALL_TILT
        self.torque = np.abs(self.data.actuator_force[self.actuators])
        self.peak = np.maximum(self.peak, self.torque)
        self.recent.append(self.torque)
        self.recent_sum += self.torque
        if len(self.recent) > self.window:
            self.recent_sum -= self.recent.popleft()
            self.average = max(self.average, self.recent_sum.max() / self.window)
        self.squares += self.torque**2
        self.samples += 1
        self.run = (self.run + 1) * (self.torque >= 0.999 * self.available)
        self.stall_run = max(self.stall_run, self.run.max())
        self.track.append((*self.data.qpos[:2], math.atan2(rotation[1, 0], rotation[0, 0])))

    def follow_jump(self):
        """Measure the height of a jump and its load apart from the gait."""
        heights = self.data.geom_xpos[self.feet, 2]
        jumping = self.teleop.jump is not None
        if jumping != self.jumping:
            self.jumping = jumping
            self.clear_load()
            if jumping:
                self.ground = heights.copy()
                self.jump_height = 0.0
                self.stall_limit = self.teleop.jump.stall_time
                self.dash = None
                if self.teleop.jump.dash:
                    self.dash = self.data.body("base").xmat.reshape(3, 3)[:2, :2] @ self.teleop.jump.direction
                    self.dash_start = self.data.qpos[:2].copy()
        if jumping:  # the lowest foot counts
            self.jump_height = max(self.jump_height, float((heights - self.ground).min()))
            if self.dash is not None:
                self.dash_length = float((self.data.qpos[:2] - self.dash_start) @ self.dash)

    def clear_load(self):
        """Start measuring the load again."""
        self.window = round(self.config["torque_limits"]["average_time"] / self.model.opt.timestep)
        self.recent = deque()
        self.recent_sum = np.zeros(len(self.names))
        self.squares = np.zeros(len(self.names))
        self.run = np.zeros(len(self.names), dtype=int)  # samples in a row at stall
        self.samples = 0
        self.average = self.stall_run = 0.0
        self.peak = np.zeros(len(self.names))

    def wanted_limit(self):
        """Limit of the moving average, as a share of stall, in the present mode."""
        mode = self.teleop.mode
        return self.config["torque_limits"]["average"][GAIT_NAMES.get(mode, mode)]

    def follow_limit(self):
        """Use the limit of the present mode. A stricter one waits for one round of steps,
        until all feet have finished the higher steps."""
        wanted = self.wanted_limit()
        if wanted >= self.average_limit:
            self.limit_until = self.data.time + self.config["trot_gait"]["period"]
        if wanted > self.average_limit or (wanted < self.average_limit and self.data.time >= self.limit_until):
            self.average_limit = wanted
            self.clear_load()

    def rms(self):
        return math.sqrt(self.squares.max() / max(1, self.samples))

    def over_budget(self):
        """Whether a joint broke the torque_limits of the config since the last change."""
        limits = self.config["torque_limits"]
        timestep = self.model.opt.timestep
        if self.jumping:  # the jump has a stall limit only
            return bool(self.stall_run * timestep > self.stall_limit + 1e-9)
        return bool(
            self.average > self.average_limit * self.available
            or self.stall_run * timestep > limits["stall_time"] + 1e-9
            or (self.samples * timestep >= RMS_TIME and self.rms() > limits["rms"] * self.available)
        )

    def speed(self):
        """Measured speed (m/s) and yaw rate (rad/s), averaged over SPEED_WINDOW."""
        if len(self.track) < 2:
            return 0.0, 0.0
        samples = round(SPEED_WINDOW[self.teleop.rough] / self.model.opt.timestep)
        samples = min(samples, len(self.track) - 1)
        first, last = self.track[-1 - samples], self.track[-1]
        duration = samples * self.model.opt.timestep
        turned = math.remainder(last[2] - first[2], math.tau)
        return math.dist(first[:2], last[:2]) / duration, turned / duration

    def message(self):
        if self.fell:
            return "Robot fell. Press R to reset."
        if self.teleop.message:
            # One line per part and per joint, so that it fits beside the status.
            reason = self.teleop.message.replace("rejected: ", "rejected\n").replace("], ", "]\n")
            return f"Stopped: {reason}\nRelease the keys to go on, or press R."
        if self.teleop.notice:
            return f"No jump: {self.teleop.notice}"
        return ""

    def zone(self):
        """Name of the arena zone under the body, for the screen only."""
        for name, centre, half in self.zones:
            if (np.abs(self.data.qpos[:2] - centre) <= half + ZONE_MARGIN).all():
                return name
        return "flat"

    def status(self):
        """Labels and values for the screen."""
        gait = self.teleop.gait
        speed, yaw_rate = self.speed()
        top = int(self.peak.argmax())
        over = "  OVER BUDGET" if self.over_budget() else ""
        state = "fallen" if self.fell else "jumping" if self.jumping else "standing" if self.teleop.standing else "walking"
        note = " (simulation only)" if self.teleop.mode == "terrain" else ""
        load = (f"average {self.average / self.available:.0%} (limit {self.average_limit:.0%}), "
                f"RMS {self.rms() / self.available:.0%}")
        if self.jumping:
            load = (f"at stall {self.stall_run * self.model.opt.timestep:.2f} s "
                    f"(limit {self.stall_limit} s)")
        height = "none yet" if self.jump_height is None else f"{self.jump_height * 1000:.0f} mm"
        if self.dash is not None:
            height += f" high, {self.dash_length * 1000:.0f} mm far"
        if self.teleop.jump_waiting:
            state = "stopping for a dash" if any(self.teleop.request) else "getting ready to jump"
        rows = [
            ("State", f"{state}, {self.teleop.mode} gait{note}"),
            ("Speed", f"{speed * 1000:.0f} mm/s, {math.degrees(yaw_rate):+.0f} deg/s"),
            ("Target", f"{math.hypot(*gait.command[:2]) * 1000:.0f} mm/s, "
                       f"{math.degrees(gait.command[2]):+.0f} deg/s"),
            ("Tilt", f"{self.tilt:.1f} deg (max {self.max_tilt:.1f})"),
            ("Torque now", f"{self.torque.max():.3f} N m"),
            ("Torque peak", f"{self.peak[top]:.3f} N m, {self.names[top]}"),
            ("Load", load + over),
            ("Last jump", f"{height} (simulation only)"),
        ]
        return rows + [("Zone", self.zone())] if self.zones else rows


class Window:
    def __init__(self, simulation, width=1200, height=800):
        self.simulation = simulation
        if not glfw.init():
            raise RuntimeError("GLFW could not start")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.handle = glfw.create_window(width, height, "ATTER teleop", None, None)
        if not self.handle:
            glfw.terminate()
            raise RuntimeError("GLFW could not open a window")
        glfw.make_context_current(self.handle)
        glfw.swap_interval(1)

        model = simulation.model
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid = model.body("base").id
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 0.7, 150, -30
        self.option = mujoco.MjvOption()
        self.scene = mujoco.MjvScene(model, maxgeom=2000)
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.shifts = set()  # left and right Shift are one key for the driver
        self.cursor = glfw.get_cursor_pos(self.handle)
        glfw.set_key_callback(self.handle, self.on_key)
        glfw.set_window_focus_callback(self.handle, self.on_focus)
        glfw.set_cursor_pos_callback(self.handle, self.on_cursor)
        glfw.set_scroll_callback(self.handle, self.on_scroll)

    def on_key(self, _, key, scancode, action, mods):
        teleop = self.simulation.teleop
        if action == glfw.PRESS and key == glfw.KEY_R:
            self.simulation.reset()
        elif action == glfw.PRESS and key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.handle, True)
        elif key in KEYS and action != glfw.REPEAT:
            name = KEYS[key]
            if name == "SHIFT":
                (self.shifts.add if action == glfw.PRESS else self.shifts.discard)(key)
                if action == glfw.RELEASE and self.shifts:
                    return
            (teleop.press if action == glfw.PRESS else teleop.release)(name)

    def on_focus(self, _, focused):
        if not focused:
            self.shifts.clear()
            self.simulation.teleop.release_all()

    def on_cursor(self, _, x, y):
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = x, y
        buttons = (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT)
        if any(glfw.get_mouse_button(self.handle, button) == glfw.PRESS for button in buttons):
            # Set directly: the arguments of mjv_moveCamera differ between MuJoCo versions.
            self.camera.azimuth -= DRAG * dx
            self.camera.elevation = np.clip(self.camera.elevation - DRAG * dy, -89, 0)

    def on_scroll(self, _, dx, dy):
        self.camera.distance = np.clip(self.camera.distance * 0.9**dy, 0.2, 5)

    def draw(self):
        simulation = self.simulation
        viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.handle))
        mujoco.mjv_updateScene(
            simulation.model, simulation.data, self.option, None, self.camera,
            mujoco.mjtCatBit.mjCAT_ALL, self.scene,
        )
        mujoco.mjr_render(viewport, self.scene, self.context)
        labels, values = zip(*simulation.status())
        self.text(viewport, mujoco.mjtGridPos.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))
        self.text(viewport, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, *HELP)
        if simulation.message():
            self.text(viewport, mujoco.mjtGridPos.mjGRID_TOPRIGHT, simulation.message(), "")

    def text(self, viewport, position, left, right):
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, position, viewport, left, right, self.context)

    def run(self):
        timestep = self.simulation.model.opt.timestep
        previous, pending = time.perf_counter(), 0.0
        while not glfw.window_should_close(self.handle):
            glfw.poll_events()
            now = time.perf_counter()
            pending = min(pending + now - previous, MAX_CATCH_UP)
            previous = now
            while pending >= timestep:
                self.simulation.step()
                pending -= timestep
            self.draw()
            glfw.swap_buffers(self.handle)

    def close(self):
        self.context.free()
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="scene", choices=SCENES)
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    window = Window(Simulation(*load(args.version, args.scene)))
    try:
        window.run()
    finally:
        window.close()


if __name__ == "__main__":
    main()
