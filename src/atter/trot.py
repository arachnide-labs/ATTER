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
LIMIT_MARGIN = math.radians(1)  # the check keeps this far from the joint limits


class TrotGait:
    def __init__(self, config, dt, angles=None):
        """config is the parsed config.yaml, dt the time between samples in seconds.
        angles are the present joint targets; the default is the standing pose."""
        g = config["trot_gait"]
        self.dt = dt
        self.period = 2 * max(1, round(g["period"] / 2 / dt))  # samples
        self.swing = max(2, round(g["swing_share"] * self.period))
        if self.swing > self.period // 2:
            raise ValueError("trot swing_share must not exceed 0.5")
        self.stance_time = (self.period - self.swing) * dt
        self.lift_height = g["lift_height"]
        self.speed_limit = config["servo"]["no_load_speed"]
        self.names = list(config["legs"])
        self.legs = [LegKinematics(config, name) for name in self.names]
        self.checkers = [LegKinematics(config, name) for name in self.names]
        for leg in self.checkers:
            leg.lower = leg.lower + LIMIT_MARGIN
            leg.upper = leg.upper - LIMIT_MARGIN
        # Legs are listed around the body, so every second one is on a diagonal.
        self.offsets = np.array([0, self.period // 2] * (len(self.legs) // 2))

        stand = np.radians([config["joints"][joint]["stand"] for joint in JOINTS])
        self.footholds = np.array([leg.forward(stand) for leg in self.legs])
        radius = np.linalg.norm(self.footholds[0, :2])
        self.footholds[:, :2] *= 1 - g["stance_inset"] / radius
        self.footholds[:, 2] -= g["body_raise"]
        self.angles = np.tile(stand, len(self.legs)) if angles is None else np.array(angles)
        # Foot positions in the body frame, without the lift of the swing.
        self.feet = np.array([
            leg.forward(q) for leg, q in zip(self.legs, self.angles.reshape(-1, len(JOINTS)))
        ])
        change = g["acceleration"] * CHECK_TIME
        self.max_change = np.array([change, change, change / radius])
        self.check_samples = max(1, round(CHECK_TIME / dt))
        self.center_samples = max(1, round(g["center_time"] / dt))
        self.smoothing = min(1.0, CHECK_TIME / g["smoothing"]) if g["smoothing"] else 1.0
        self.ramp = np.zeros(3)  # speed at the acceleration limit, before smoothing
        self.command = np.zeros(3)  # speed reached so far
        self.body = np.zeros(3)  # path walked so far: x, y, yaw
        self.sample = 0  # position in the period
        self.ticks = 0
        self.standing = True
        self.centering = []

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
        self.feet = self._move_feet()
        self.body = compose(self.body, twist_motion(self.command, self.dt))
        self.sample = (self.sample + 1) % self.period
        targets = self.feet.copy()
        targets[:, 2] += self._lift(self._progress())
        if self._all_feet_down() and not command.any() and not self.command.any():
            self.standing = np.abs(self.feet - self.footholds).max() < 1e-6
        return self._solve(targets)

    def _progress(self):
        """Progress of each leg's swing from 0 to 1; 1 means on the ground."""
        return np.minimum((self.sample + self.offsets) % self.period / self.swing, 1)

    def _all_feet_down(self):
        return bool((self._progress() % 1 == 0).all())

    def _lift(self, progress):
        return self.lift_height * np.sin(math.pi * progress) ** 2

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
        """Raise KinematicsError if walking on at this velocity breaks a limit."""
        landing = self._landing(velocity)
        progress = self._progress()
        flying = progress < 1
        position = (self.sample + self.offsets) % self.period
        left = np.where(flying, 0, (self.period - position) * self.dt)
        # This step: from here, or from where the foot will lift off, to the landing.
        self._check_swings(self._carry(self.feet, velocity, left), landing, np.where(flying, progress, 0))
        # Every later step.
        self._check_swings(self._carry(landing, velocity, self.stance_time), landing, np.zeros(len(landing)))

    def _check_swings(self, start, landing, progress):
        for leg, a, b, first in zip(self.checkers, start, landing, progress):
            s = np.linspace(first, 1, CHECK_POINTS)
            gap = 1 - ease(first)
            path = b + ((1 - ease(s)) / gap)[:, None] * (a - b) if gap > 0 else np.tile(b, (len(s), 1))
            path[:, 2] += self._lift(s)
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
