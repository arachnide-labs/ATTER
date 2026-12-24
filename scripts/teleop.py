"""Drive ATTER with the keyboard in its own window.

Usage: python scripts/teleop.py [--scene scene|slope|bump] [--version v1]

  W / S      forward / backward       Space   stop
  A / D      left / right             R       reset
  Q / E      turn left / right        Shift   hold for the rough gait
  T          slow mode on / off; the default on flat ground is sport, simulation only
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
from walk import FALL_TILT, SPORT_MAX_PEAK, SETTLE_TIME, imu_up, load

KEYS = {
    **{getattr(glfw, f"KEY_{name}"): name for name in "WASDQET"},
    glfw.KEY_LEFT_SHIFT: "SHIFT",
    glfw.KEY_RIGHT_SHIFT: "SHIFT",
    glfw.KEY_SPACE: "SPACE",
}
MAX_CATCH_UP = 0.05  # s of simulation per frame; a slow computer runs in slow motion
DRAG = 0.25  # deg of camera rotation per pixel
SPEED_WINDOW = {False: 0.7, True: 3.2}  # s, one round of steps of the trot and the rough gait
HELP = "W/S\nA/D\nQ/E\nShift\nT\nSpace\nR\nMouse", (
    "forward / backward\nleft / right\nturn\nrough gait (slope, bump)\nslow mode on / off\nstop\nreset\ncamera, zoom"
)


class Simulation:
    """The robot in MuJoCo, driven by a Teleop. Knows nothing about the window."""

    def __init__(self, config, model, flat=True):
        self.model = model
        self.data = mujoco.MjData(model)
        self.teleop = Teleop(config, model.opt.timestep, flat)
        self.slow = config["trot_gait"]
        self.budget = config["servo"]["stall_torque"] / 2
        self.names = [f"{leg}_{joint}" for leg in config["legs"] for joint in JOINTS]
        self.actuators = [model.actuator(name).id for name in self.names]
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        self.teleop.reset()
        for _ in range(round(SETTLE_TIME / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        self.tilt = self.max_tilt = 0.0
        self.torque = np.zeros(len(self.names))
        self.peak = np.zeros(len(self.names))
        self.fell = False
        self.sport = self.teleop.sport
        self.fast_until = 0.0  # s, simulation time
        self.track = deque(maxlen=round(max(SPEED_WINDOW.values()) / self.model.opt.timestep))

    def step(self):
        if self.sport_limits() != self.sport:
            self.sport = not self.sport
            self.peak[:] = 0  # the modes have different limits
        if not self.fell:
            self.data.ctrl[self.actuators] = self.teleop.update(imu_up(self.data))
        mujoco.mj_step(self.model, self.data)
        rotation = self.data.body("base").xmat.reshape(3, 3)
        self.tilt = math.degrees(math.acos(np.clip(rotation[2, 2], -1, 1)))
        self.max_tilt = max(self.max_tilt, self.tilt)
        self.fell |= self.tilt >= FALL_TILT
        self.torque = np.abs(self.data.actuator_force[self.actuators])
        self.peak = np.maximum(self.peak, self.torque)
        self.track.append((*self.data.qpos[:2], math.atan2(rotation[1, 0], rotation[0, 0])))

    def sport_limits(self):
        """Whether the sport torque limits apply: also while slowing down from sport,
        and for one more round of steps, until all feet have left the long stride."""
        if self.teleop.rough:
            return False
        vx, vy, rate = self.teleop.gait.command
        share = math.hypot(vx, vy) / self.slow["speed"] + abs(rate) / self.slow["turn_rate"]
        if self.teleop.sport or share > 1.001:
            self.fast_until = self.data.time + self.slow["period"]
        return self.teleop.sport or (self.sport and self.data.time < self.fast_until)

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
        if self.teleop.sport and not self.teleop.rough:
            return "SPORT MODE: simulation only, real servos not tested"
        return self.teleop.notice

    def status(self):
        """Labels and values for the screen."""
        gait = self.teleop.gait
        speed, yaw_rate = self.speed()
        top = int(self.peak.argmax())
        over = "  OVER BUDGET" if self.peak[top] > (SPORT_MAX_PEAK if self.sport else self.budget) else ""
        state = "fallen" if self.fell else "standing" if self.teleop.standing else "walking"
        return [
            ("State", f"{state}, {'rough' if self.teleop.rough else 'sport' if self.teleop.sport else 'slow'} gait"),
            ("Speed", f"{speed * 1000:.0f} mm/s, {math.degrees(yaw_rate):+.0f} deg/s"),
            ("Target", f"{math.hypot(*gait.command[:2]) * 1000:.0f} mm/s, "
                       f"{math.degrees(gait.command[2]):+.0f} deg/s"),
            ("Tilt", f"{self.tilt:.1f} deg (max {self.max_tilt:.1f})"),
            ("Torque now", f"{self.torque.max():.3f} N m"),
            ("Torque peak", f"{self.peak[top]:.3f} N m, {self.names[top]}{over}"),
        ]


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
    parser.add_argument("--scene", default="scene", choices=["scene", "slope", "bump"])
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    window = Window(Simulation(*load(args.version, args.scene), flat=args.scene == "scene"))
    try:
        window.run()
    finally:
        window.close()


if __name__ == "__main__":
    main()
