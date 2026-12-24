"""Statically stable crawl gait: one leg in the air at a time.

The gait runs in steps. Each step moves one leg and has two phases:
  1. shift: all feet stay down while the body moves to its next position, at
     least support_margin inside the triangle of the three feet that stay down;
  2. swing: the body stands still while that leg moves to its next foothold.

A step is planned completely before it starts. Every sample of every leg goes
through the inverse kinematics, so a step that breaks a joint limit or the
servo speed limit is rejected as a whole.

The only feedback is the direction of gravity from the IMU; joint angles are
the commanded ones. It is used twice:
  - Landing: a foot that touches the ground pushes its corner of the body up.
    The swing aims below the expected ground and stops at that signal.
  - Terrain: commanded angles plus the measured tilt give the height of each
    foothold. The body follows the plane through the feet, and support is judged
    along gravity, so on a slope the body leans uphill.
"""
import math

import numpy as np

from atter.kinematics import JOINTS, KinematicsError, LegKinematics


class GaitError(ValueError):
    """The commanded step cannot be executed. The gait state is unchanged."""


def compose(pose, local):
    """Apply a planar pose (x, y, yaw) given in the frame of another pose."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * local[0] - s * local[1], y + s * local[0] + c * local[1], yaw + local[2]])


def twist_motion(command, duration):
    """Planar pose change after moving at a constant (vx, vy, yaw rate)."""
    vx, vy, rate = command
    half = rate * duration / 2
    chord = duration * np.sinc(half / math.pi)
    c, s = math.cos(half), math.sin(half)
    return np.array([chord * (c * vx - s * vy), chord * (s * vx + c * vy), 2 * half])


def ease(s):
    """Cosine profile from 0 to 1, at rest on both ends."""
    return (1 - np.cos(math.pi * s)) / 2


def rotation(yaw, lean):
    """Body-to-ground rotations. lean holds x and y of the up direction in the
    body frame; it is zero when the body is level."""
    ux, uy = lean[..., 0], lean[..., 1]
    uz = np.sqrt(1 - ux**2 - uy**2)
    k = 1 / (1 + uz)
    c, s = np.cos(yaw), np.sin(yaw)
    zero, one = np.zeros_like(uz), np.ones_like(uz)
    # Shortest rotation that brings the up direction to z, then the heading.
    tilt = np.array([[1 - k * ux**2, -k * ux * uy, -ux], [-k * ux * uy, 1 - k * uy**2, -uy], [ux, uy, uz]])
    turn = np.array([[c, -s, zero], [s, c, zero], [zero, zero, one]])
    return np.einsum("ij...,jk...->...ik", turn, tilt)


RAISE_STEP = 0.001  # m, the body is raised in steps of this size to bring a step into reach
RELEASE_TIME = 0.1  # s, a step may last this much longer to finish the release


class CrawlGait:
    def __init__(self, config, dt, rough=False, angles=None):
        """config is the parsed config.yaml, dt the time between samples in seconds.
        rough selects the slower, higher steps for slopes and bumps. angles are the
        present joint targets with all feet down; the default is the standing pose."""
        g = config["gait"]
        self.config = config
        self.dt = dt
        self.support_margin = g["support_margin"]
        self.order = tuple(g["leg_order"])
        self.turn_order = {1: self.order, -1: self.order[::-1]}  # by sign of yaw rate
        self.speed_limit = config["servo"]["no_load_speed"]
        self.legs = {name: LegKinematics(config, name) for name in config["legs"]}
        if sorted(self.order) != sorted(self.legs):
            raise ValueError(f"gait leg_order must name every leg once, got {self.order}")

        stand = np.radians([config["joints"][joint]["stand"] for joint in JOINTS])
        nominal = {name: leg.forward(stand) for name, leg in self.legs.items()}
        self.foot_radius = np.linalg.norm(nominal[self.order[0]][:2])
        self.height = -nominal[self.order[0]][2]  # body above the plane of the feet
        # Footholds lie closer to the body than the standing feet, which leaves the
        # knees room to stretch at the ends of a stride.
        scale = 1 - g["stance_inset"] / self.foot_radius
        self.footholds = {name: foot[:2] * scale for name, foot in nominal.items()}
        # Last target, legs in config order.
        self.angles = np.tile(stand, len(self.legs)) if angles is None else np.array(angles)
        self.reference = np.zeros(3)  # x, y, yaw of the command, without the body shift
        self.body = np.zeros(3)  # planned x, y, yaw with the body shift
        self.last_leg = self.previous_leg = self.order[-1]
        self.command = np.zeros(3)  # speed reached so far
        self.targets = np.empty((0, len(self.angles)))
        self.sample = 0
        self.lean = None  # smoothed IMU lean
        self.smoothing = min(1.0, dt / g["lean_filter"])
        self.airborne = None  # lean while the foot is in the air
        self.landed = False
        self.corner_lean = None  # lean with the slower filter that detects a landing
        self.corner_smoothing = min(1.0, dt / g["landing_filter"])
        self.peak_rise = 0.0  # highest corner rise since the landing
        self.released = 0.0  # m, how far the landed foot has pulled back
        self.releasing = False
        self.extra_samples = round(RELEASE_TIME / dt)
        self.set_rough(rough)

    def set_rough(self, rough):
        """Choose the step shape. Only allowed between steps."""
        if not self.step_done:
            raise RuntimeError("the gait mode can only change between steps")
        g = {**self.config["gait"], **(self.config["rough_gait"] if rough else {})}
        self.rough = rough
        self.shift_samples = max(1, round(g["shift_time"] / self.dt))
        self.swing_samples = max(1, round(g["swing_time"] / self.dt))
        self.step_time = (self.shift_samples + self.swing_samples) * self.dt
        self.lift_height = g["lift_height"]
        self.probe_depth = g["probe_depth"]
        self.travel_share = g["travel_share"]
        self.landing_signal = math.sin(math.radians(g["landing_tilt"]))
        self.release_height = g["release_height"]
        self.raise_limit = g["raise_limit"]
        self.release_speed = g["release_speed"]
        self.release_share = g["release_share"]
        # Largest change per step; turning is limited by the same speed at the feet.
        change = g["acceleration"] * self.step_time
        self.max_change = np.array([change, change, change / self.foot_radius])

    @property
    def step_done(self):
        return self.sample == len(self.targets)

    def halt(self):
        """Stop at once and hold the last targets. All feet must be on the ground:
        between steps, or after a rejected swing."""
        if not self.step_done:
            if self.sample != self.shift_samples:
                raise RuntimeError("cannot halt with a foot in the air")
            self.last_leg = self.previous_leg  # this leg has not moved yet
        self.targets = self.targets[:0]
        self.sample = 0
        self.command = np.zeros(3)

    def observe(self, up):
        """Smooth the IMU reading. Call this instead of update while standing still."""
        measured = np.asarray(up, dtype=float)[:2]
        if self.lean is None:
            self.lean = self.corner_lean = measured
        lean = self.lean + self.smoothing * (measured - self.lean)
        self.corner_lean = self.corner_lean + self.corner_smoothing * (measured - self.corner_lean)
        self.lean = lean
        return lean

    def update(self, command, up):
        """Return the joint targets for the next sample.

        up is the direction opposite to gravity in the body frame, from the IMU.
        The command is read at the start of each step.
        """
        lean = self.observe(up)
        if self.step_done:
            self.targets = self.step(command, lean)
            self.sample = 0
            self.landed = False
        if self.sample == self.shift_samples:
            self.targets = np.vstack([self.targets[: self.sample], self._replan_swing(lean)])
        if self.sample == self.shift_samples + self.swing_samples // 2:
            self.airborne = self.corner_lean
        elif self.sample > self.shift_samples + self.swing_samples // 2:
            azimuth = self.legs[self.last_leg].azimuth
            rise = (self.corner_lean - self.airborne) @ [math.cos(azimuth), math.sin(azimuth)]
            if not self.landed and rise > self.landing_signal:
                self.landed = True
                self.peak_rise = rise
                self.released = 0.0
                self.releasing = self.release_height > 0
            if self.releasing:
                self._release(rise)
        if not self.landed:
            self.angles = self.targets[self.sample]
        self.sample += 1
        longest = self.shift_samples + self.swing_samples + self.extra_samples
        if self.step_done and self.releasing and self.sample < longest:
            self.targets = np.vstack([self.targets, self.targets[-1:]])  # finish the release first
        return self.angles

    def _release(self, rise):
        """Pull the landed foot back a little per sample until it carries less load.

        The tilt shows a landing late, when the target is already below the ground. The
        servo would press against the ground until the next steps of the other legs. The
        load is seen as the rise of the body corner above this foot.
        """
        self.peak_rise = max(self.peak_rise, rise)
        change = min(self.release_speed * self.dt, self.release_height - self.released)
        if rise < self.release_share * self.peak_rise or change < 1e-9:
            self.releasing = False
            return
        leg = self.legs[self.last_leg]
        i = 3 * list(self.legs).index(self.last_leg)
        angles = self.angles.copy()
        try:
            angles[i : i + 3] = leg.inverse(leg.forward(angles[i : i + 3]) + [0, 0, change])
        except KinematicsError:
            self.releasing = False  # no room left, the foot keeps its place
            return
        self.angles = angles
        self.released += change

    def step(self, command, lean=(0.0, 0.0)):
        """Plan the next step for a (vx, vy, yaw rate) command in the body frame.

        The speed approaches the command at the configured acceleration.
        Returns joint targets with shape (samples, 3 * legs), coxa, femur, knee
        per leg. Raises GaitError and keeps the state if a limit is exceeded.

        A foot on top of an obstacle can end up so close to the body that its knee has
        no room left. The body then rises for this step, by as little as possible and
        at most by raise_limit.
        """
        for i in range(round(self.raise_limit / RAISE_STEP) + 1):
            try:
                return self._plan(command, lean, self.height + i * RAISE_STEP)
            except GaitError as error:
                rejection = rejection if i else error
        raise rejection

    def _plan(self, command, lean, height):
        """The targets of step for a given height of the body above the feet."""
        change = np.asarray(command, dtype=float) - self.command
        command = self.command + np.clip(change, -self.max_change, self.max_change)

        # Turning moves the feet beside the lifted leg in opposite directions. The
        # configured order helps a counter-clockwise turn, the reverse a clockwise
        # one. While travel dominates either works, so the order is kept. Changing it
        # early in a turn, at small strides, avoids most steps out of reach.
        order = self.order
        if abs(command[2]) * self.foot_radius > 0.7 * math.hypot(command[0], command[1]):
            order = self.turn_order[1 if command[2] > 0 else -1]
        name = order[(order.index(self.last_leg) + 1) % len(order)]

        feet = self.feet(lean)
        points = np.array(list(feet.values()))
        slope_x, slope_y, level = np.linalg.lstsq(
            np.column_stack([points[:, :2], np.ones(len(points))]), points[:, 2], rcond=None
        )[0]
        slope = np.array([slope_x, slope_y])
        steepness = math.sqrt(1 + slope @ slope)

        reference = compose(self.reference, twist_motion(command, self.step_time))
        body = self._supported(reference, name, feet)
        c, s = math.cos(body[2]), math.sin(body[2])
        goal_lean = np.array([c * slope_x + s * slope_y, -s * slope_x + c * slope_y]) / steepness
        start = np.array([*self.body[:2], 0, self.body[2], *lean])
        goal = np.array([*body[:2], level + slope @ body[:2] + height * steepness, body[2], *goal_lean])
        t = np.arange(1, self.shift_samples + 1) / self.shift_samples
        shift = start + ease(t)[:, None] * (goal - start)

        # The foothold is centred on the reference halfway through its use.
        ahead = compose(reference, twist_motion(command, self.step_time * len(self.order) / 2))
        foothold = compose(ahead, [*self.footholds[name], 0])[:2]
        ground = feet[name][2] + slope @ (foothold - feet[name][:2])
        swing = self._swing_path(feet[name], foothold, ground)

        targets = np.vstack([
            self._solve(shift, feet),
            self._solve(np.tile(goal, (self.swing_samples, 1)), {**feet, name: swing}),
        ])
        self._check_speed(self.angles, targets)

        self.foothold, self.ground = foothold, swing[-1, 2] + self.probe_depth - goal[2]
        self.reference, self.body, self.angles = reference, body, targets[-1]
        self.command, self.order = command, order
        self.previous_leg, self.last_leg = self.last_leg, name
        return targets

    def feet(self, lean=(0.0, 0.0)):
        """Foot positions for the last targets: ground axes, height from the body."""
        matrix = rotation(self.body[2], np.asarray(lean, dtype=float))
        origin = [*self.body[:2], 0]
        return {
            name: origin + matrix @ leg.forward(self.angles[3 * i : 3 * i + 3])
            for i, (name, leg) in enumerate(self.legs.items())
        }

    def _replan_swing(self, lean):
        """Swing from the attitude the body really has after the shift.

        If a foot had no ground under it, the body has dropped onto that foot
        during the shift. The stance legs hold still and the swing starts from where
        the foot is now. If this is rejected, all feet are still on the ground.
        """
        self.angles = self.targets[self.shift_samples - 1]
        start = self.feet(lean)[self.last_leg]
        swing = self._swing_path(start, self.foothold, self.ground)
        leg = self.legs[self.last_leg]
        local = (swing - [*self.body[:2], 0]) @ rotation(self.body[2], lean)
        targets = np.tile(self.angles, (len(swing), 1))
        i = 3 * list(self.legs).index(self.last_leg)
        try:
            targets[:, i : i + 3] = [leg.inverse(point) for point in local]
        except KinematicsError as error:
            raise GaitError(f"swing rejected: {error}") from error
        self._check_speed(self.angles, targets)
        return targets

    def _swing_path(self, start, foothold, ground):
        """Up, across and down past the expected ground, highest at mid-stride."""
        s = np.arange(1, self.swing_samples + 1) / self.swing_samples
        across = ease(np.clip((s - 0.5) / self.travel_share + 0.5, 0, 1))
        path = np.empty((len(s), 3))
        path[:, :2] = start[:2] + across[:, None] * (foothold - start[:2])
        end = ground - self.probe_depth
        top = max(start[2], ground) + self.lift_height
        profile = np.sin(math.pi * s) ** 2
        path[:, 2] = np.where(s < 0.5, start[2] + profile * (top - start[2]), end + profile * (top - end))
        return path

    def _supported(self, pose, lifted, feet):
        """Move pose the shortest way to support_margin inside the edge that the
        two feet beside the lifted leg form. This is the only edge near the body."""
        names = list(self.legs)  # counter-clockwise around the body
        i = names.index(lifted)
        after = feet[names[(i + 1) % len(names)]][:2]
        before = feet[names[i - 1]][:2]
        edge = (before - after) / np.linalg.norm(before - after)
        inward = np.array([edge[1], -edge[0]])  # away from the lifted leg
        missing = self.support_margin - (pose[:2] - after) @ inward
        return np.array([*(pose[:2] + max(0.0, missing) * inward), pose[2]])

    def _solve(self, poses, feet):
        """Joint targets for body poses (x, y, z, yaw, lean) and feet as points or paths."""
        matrices = rotation(poses[:, 3], poses[:, 4:])
        columns = []
        for name, leg in self.legs.items():
            local = np.einsum("nji,nj->ni", matrices, feet[name] - poses[:, :3])
            try:
                columns.append(np.array([leg.inverse(point) for point in local]))
            except KinematicsError as error:
                raise GaitError(f"step rejected: {error}") from error
        return np.hstack(columns)

    def _check_speed(self, start, targets):
        speed = np.abs(np.diff(targets, axis=0, prepend=start[None])) / self.dt
        if speed.max() > self.speed_limit:
            leg, joint = divmod(int(speed.max(axis=0).argmax()), len(JOINTS))
            raise GaitError(
                f"step rejected: {list(self.legs)[leg]} {JOINTS[joint]} needs "
                f"{speed.max():.1f} rad/s, limit is {self.speed_limit} rad/s"
            )
