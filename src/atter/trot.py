"""Trot gait for flat ground: diagonal pairs of legs step in turn.

The centre of mass stays above the line between the two feet on the ground, so the
body does not have to shift before a step and moves at a steady speed. In return
the robot balances on two feet for part of the time and rocks a little.

The command is read continuously. Before a new speed is used, the rest of the
current step and the next full step of every leg go through the inverse
kinematics. A speed that breaks a limit is rejected and the last good one is kept.
"""
import math

import numpy as np

from atter.gait import GaitError, compose, ease, twist_motion
from atter.kinematics import JOINTS, KinematicsError, LegKinematics

CHECK_TIME = 0.02  # s between changes of speed
CHECK_POINTS = 8  # samples of a swing that go through the check
LIFT_STEPS = 3  # steps to reach a higher foot lift while walking; at once overloads the servos
CLIMB_SPEED = 0.03  # m/s, of the body to a new height while walking
LIMIT_MARGIN = math.radians(1)  # the check keeps this far from the joint limits


class TrotGait:
    def __init__(self, config, dt, angles=None, terrain=False):
        """config is the parsed config.yaml, dt the time between samples in seconds.
        angles are the present joint targets; the default is the standing pose.
        terrain selects the high steps for small obstacles."""
        self.config = config
        self.dt = dt
        self.speed_limit = config["servo"]["no_load_speed"]
        self.names = list(config["legs"])
        self.legs = [LegKinematics(config, name) for name in self.names]
        self.checkers = [LegKinematics(config, name) for name in self.names]
        for leg in self.checkers:
            leg.lower = leg.lower + LIMIT_MARGIN
            leg.upper = leg.upper - LIMIT_MARGIN
        self.sample = 0  # position in the period
        self.standing = True
        self._use(terrain)

        stand = np.radians([config["joints"][joint]["stand"] for joint in JOINTS])
        self.angles = np.tile(stand, len(self.legs)) if angles is None else np.array(angles)
        # Foot positions in the body frame, without the lift of the swing.
        self.feet = np.array([
            leg.forward(q) for leg, q in zip(self.legs, self.angles.reshape(-1, len(JOINTS)))
        ])
        self.check_samples = max(1, round(CHECK_TIME / dt))
        self.ramp = np.zeros(3)  # speed at the acceleration limit, before smoothing
        self.command = np.zeros(3)  # speed reached so far
        self.body = np.zeros(3)  # path walked so far: x, y, yaw
        self.ticks = 0
        self.centering = []

    def _use(self, terrain):
        """Take the step shape from the config, at the same half of the period."""
        g = {**self.config["trot_gait"], **(self.config["terrain_gait"] if terrain else {})}
        second_half = self.sample > 0
        self.terrain = terrain
        self.period = 2 * max(1, round(g["period"] / 2 / self.dt))  # samples
        self.swing = max(2, round(g["swing_share"] * self.period))
        if self.swing > self.period // 2:
            raise ValueError("trot swing_share must not exceed 0.5")
        self.sample = self.period // 2 if second_half else 0
        self.stance_time = (self.period - self.swing) * self.dt
        # Legs are listed around the body, so every second one is on a diagonal.
        self.offsets = np.array([0, self.period // 2] * (len(self.legs) // 2))
        self.lift_height = g["lift_height"]
        self.lift = self.lift_height if self.standing else min(self.lift, self.lift_height)  # now
        self.lift_change = (self.lift_height - self.lift) / LIFT_STEPS
        self.lift_top = g["lift_top"]

        stand = np.radians([self.config["joints"][joint]["stand"] for joint in JOINTS])
        footholds = np.array([leg.forward(stand) for leg in self.legs])
        radius = np.linalg.norm(footholds[0, :2])
        footholds[:, :2] *= 1 - g["stance_inset"] / radius
        self.level = footholds[0, 2] - g["body_raise"]  # height of the feet, body frame
        # While walking the body moves to its new height step by step.
        footholds[:, 2] = self.level if self.standing else self.footholds[:, 2]
        self.footholds = footholds
        self.center_samples = max(1, round(g["center_time"] / self.dt))
        change = g["acceleration"] * CHECK_TIME
        self.max_change = np.array([change, change, change / radius])
        self.smoothing = min(1.0, CHECK_TIME / g["smoothing"]) if g["smoothing"] else 1.0

    @property
    def step_start(self):
        """Whether the next sample begins a step, with all feet on the ground."""
        return self.standing or (not len(self.centering) and self.sample % (self.period // 2) == 0)

    def set_terrain(self, terrain):
        """Change the step shape. Only allowed at the start of a step. Raises GaitError
        and keeps the present shape if the new one is out of reach."""
        if not self.step_start:
            raise RuntimeError("the trot can only change at the start of a step")
        if terrain == self.terrain:
            return
        before = self.__dict__.copy()
        self._use(terrain)
        if not self.standing:
            try:
                self._check(self.command)
            except KinematicsError as error:
                self.__dict__.update(before)
                raise GaitError(f"mode rejected: {error}") from error

    def update(self, command, up=None):
        """Return the joint targets for the next sample.

        command is (vx, vy, yaw rate) in the body frame. With a zero command the
        robot slows down, puts its feet under the body and stands still. up is
        accepted so that all gaits are called alike. Raises GaitError if the speed
        is out of reach; the gait can go on with the next call.
        """
        command = np.asarray(command, dtype=float)
        if self.standing:
            if not command.any():
                return self.angles
            self.standing = False
            self.ticks = 0
            self.centering = self._center_path()
        if len(self.centering):
            self.feet, self.centering = self.centering[0], self.centering[1:]
            return self._solve(self.feet)

        if self.ticks % self.check_samples == 0:
            self._change_speed(command)
        self.ticks += 1
        if self.step_start:
            self.lift = min(self.lift + self.lift_change, self.lift_height)
        self.feet = self._move_feet()
        self._climb()
        self.body = compose(self.body, twist_motion(self.command, self.dt))
        self.sample = (self.sample + 1) % self.period
        targets = self.feet.copy()
        targets[:, 2] += self._lift(self._progress(), self.lift)
        if self._all_feet_down() and not command.any() and not self.command.any():
            self.standing = np.abs(self.feet - self.footholds).max() < 1e-6 and not self._height_left()
        return self._solve(targets)

    def _progress(self):
        """Progress of each leg's swing from 0 to 1; 1 means on the ground."""
        return np.minimum((self.sample + self.offsets) % self.period / self.swing, 1)

    def _all_feet_down(self):
        return bool((self._progress() % 1 == 0).all())

    def _lift(self, progress, height):
        rise = np.sin(math.pi * progress) ** 2
        return height * rise * (1 + self.lift_top * (1 - rise))

    def _height_left(self):
        """How far the feet still have to move, in the body frame, to the new body height."""
        left = self.level - self.footholds[0, 2]
        return left if abs(left) > 1e-9 else 0.0

    def _climb(self):
        """Move the body towards its height after a change of shape."""
        step = CLIMB_SPEED * self.dt
        change = np.clip(self._height_left(), -step, step)
        self.feet[:, 2] += change
        self.footholds[:, 2] += change

    def _landing(self, velocity):
        """Where feet land, so that they pass their foothold halfway through stance."""
        return self._carry(self.footholds, velocity, -self.stance_time / 2)

    @staticmethod
    def _carry(feet, velocity, duration):
        """Body-frame positions of resting feet after the body moved for duration.

        duration may be an array with one value per foot.
        """
        vx, vy, rate = velocity
        turn = rate * np.asarray(duration, dtype=float)
        # Same arc as twist_motion, seen from the body halfway through the turn.
        chord = duration * np.sinc(turn / math.tau)
        c, s = np.cos(turn), np.sin(turn)
        ch, sh = np.cos(turn / 2), np.sin(turn / 2)
        dx = feet[:, 0] - chord * (ch * vx - sh * vy)
        dy = feet[:, 1] - chord * (sh * vx + ch * vy)
        return np.column_stack([c * dx + s * dy, -s * dx + c * dy, feet[:, 2]])

    def _move_feet(self):
        progress = self._progress()
        after = np.minimum(progress + 1 / self.swing, 1)
        feet = self._carry(self.feet, self.command, np.where(progress < 1, 0, self.dt))
        # Close the right share of the gap that is left, so that a landing point that
        # moves with the command never makes the foot jump.
        flying = progress < 1
        share = (ease(after[flying]) - ease(progress[flying])) / (1 - ease(progress[flying]))
        feet[flying] += share[:, None] * (self._landing(self.command)[flying] - feet[flying])
        return feet

    def _center_path(self):
        """Move the body over its feet before the first step."""
        shift = (self.footholds - self.feet).mean(axis=0)
        if np.abs(shift).max() < 1e-4:
            return []
        s = np.arange(1, self.center_samples + 1) / self.center_samples
        return list(self.feet + ease(s)[:, None, None] * shift)

    def _change_speed(self, command):
        ramp = self.ramp + np.clip(command - self.ramp, -self.max_change, self.max_change)
        gap = ramp - self.command
        if not gap.any():
            return
        close = np.abs(gap) < self.max_change / 10
        speed = np.where(close, ramp, self.command + self.smoothing * gap)
        try:
            self._check(speed)
        except KinematicsError as error:
            self.ramp = self.command
            if command.any():
                raise GaitError(f"speed rejected: {error}") from error
            return  # keep the last good speed and try to slow down again later
        self.ramp, self.command = ramp, speed

    def _check(self, velocity):
        """Raise KinematicsError if walking on at this velocity breaks a limit, at the
        present body height or at the one it is moving to."""
        for shift in {0.0, self._height_left()}:
            self._check_at(velocity, np.array([0, 0, shift]))

    def _check_at(self, velocity, shift):
        landing = self._landing(velocity)
        progress = self._progress()
        flying = progress < 1
        position = (self.sample + self.offsets) % self.period
        left = np.where(flying, 0, (self.period - position) * self.dt)
        # This step: from here, or from where the foot will lift off, to the landing.
        start = self._carry(self.feet, velocity, left)
        self._check_swings(start + shift, landing + shift, np.where(flying, progress, 0))
        # Every later step.
        start = self._carry(landing, velocity, self.stance_time)
        self._check_swings(start + shift, landing + shift, np.zeros(len(landing)))

    def _check_swings(self, start, landing, progress):
        for leg, a, b, first in zip(self.checkers, start, landing, progress):
            s = np.linspace(first, 1, CHECK_POINTS)
            gap = 1 - ease(first)
            path = b + ((1 - ease(s)) / gap)[:, None] * (a - b) if gap > 0 else np.tile(b, (len(s), 1))
            path[:, 2] += self._lift(s, self.lift_height)
            angles = np.array([leg.inverse(point) for point in path])
            duration = (s[1] - s[0]) * self.swing * self.dt
            if duration > self.dt:
                speed = np.abs(np.diff(angles, axis=0)).max() / duration
                if speed > self.speed_limit:
                    raise KinematicsError(f"{leg.leg}: needs {speed:.1f} rad/s, limit is {self.speed_limit} rad/s")

    def _solve(self, feet):
        try:
            self.angles = np.concatenate([leg.inverse(foot) for leg, foot in zip(self.legs, feet)])
        except KinematicsError as error:
            raise GaitError(f"step rejected: {error}") from error
        return self.angles
