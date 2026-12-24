"""Statically stable crawl gait: one leg in the air at a time.

The gait runs in steps. Each step moves one leg and has two phases:
  1. shift: all feet stay down while the body moves to its next position, at
     least support_margin inside the triangle of the three feet that stay down;
  2. swing: the body stands still while that leg moves to its next foothold.

A step is planned completely before it is returned. Every sample of every leg
goes through the inverse kinematics, so a step that breaks a joint limit or the
servo speed limit is rejected as a whole.

The planner is open loop: it tracks where the feet and the body should be and
never uses measured joint angles.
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


class CrawlGait:
    def __init__(self, config, dt):
        """config is the parsed config.yaml, dt the time between samples in seconds."""
        g = config["gait"]
        self.dt = dt
        self.shift_samples = max(1, round(g["shift_time"] / dt))
        self.swing_samples = max(1, round(g["swing_time"] / dt))
        self.step_time = (self.shift_samples + self.swing_samples) * dt
        self.lift_height = g["lift_height"]
        self.support_margin = g["support_margin"]
        self.order = tuple(g["leg_order"])
        self.turn_order = {1: self.order, -1: self.order[::-1]}  # by sign of yaw rate
        self.speed_limit = config["servo"]["no_load_speed"]
        self.legs = {name: LegKinematics(config, name) for name in config["legs"]}
        if sorted(self.order) != sorted(self.legs):
            raise ValueError(f"gait leg_order must name every leg once, got {self.order}")

        stand = np.radians([config["joints"][joint]["stand"] for joint in JOINTS])
        self.nominal = {name: leg.forward(stand) for name, leg in self.legs.items()}
        # Footholds lie closer to the body than the standing feet, which leaves the
        # knees room to stretch at the ends of a stride.
        scale = 1 - g["stance_inset"] / np.linalg.norm(self.nominal[self.order[0]][:2])
        self.footholds = {name: foot * [scale, scale, 1] for name, foot in self.nominal.items()}
        self.angles = np.tile(stand, len(self.legs))  # last target, legs in config order
        # Ground frame: origin under the starting pose, z = 0 at body height.
        self.feet = {name: foot.copy() for name, foot in self.nominal.items()}
        self.reference = np.zeros(3)  # path of the command, without the body shift
        self.body = np.zeros(3)  # planned body pose, with the body shift
        self.last_leg = self.order[-1]
        self.command = np.zeros(3)  # speed reached so far
        # Largest change per step; turning is limited by the same speed at the feet.
        change = g["acceleration"] * self.step_time
        radius = np.linalg.norm(self.nominal[self.order[0]][:2])
        self.max_change = np.array([change, change, change / radius])
        self.foot_radius = radius

    def step(self, command):
        """Plan the next step for a (vx, vy, yaw rate) command in the body frame.

        The speed approaches the command at the configured acceleration.
        Returns joint targets with shape (samples, 3 * legs), coxa, femur, knee
        per leg. Raises GaitError and keeps the state if a limit is exceeded.
        """
        change = np.asarray(command, dtype=float) - self.command
        command = self.command + np.clip(change, -self.max_change, self.max_change)

        # Turning moves the feet beside the lifted leg in opposite directions. The
        # configured order helps a counter-clockwise turn, the reverse a clockwise
        # one. While travel dominates either works, so the order is kept.
        order = self.order
        if abs(command[2]) * self.foot_radius > math.hypot(command[0], command[1]):
            order = self.turn_order[1 if command[2] > 0 else -1]
        name = order[(order.index(self.last_leg) + 1) % len(order)]
        reference = compose(self.reference, twist_motion(command, self.step_time))
        body = self._supported(reference, name)

        # The foothold is centred on the reference halfway through its use.
        ahead = twist_motion(command, self.step_time * len(self.order) / 2)
        foothold = self._place(compose(reference, ahead), self.footholds[name])

        s = np.arange(1, self.swing_samples + 1) / self.swing_samples
        start = self.feet[name]
        swing = start + ease(s)[:, None] * (foothold - start)
        swing[:, 2] += self.lift_height * np.sin(math.pi * s) ** 2  # peak at mid-swing

        targets = np.vstack([
            self._solve(self._body_path(body), self.feet),
            self._solve(np.tile(body, (self.swing_samples, 1)), {**self.feet, name: swing}),
        ])
        self._check_speed(targets)

        self.feet = {**self.feet, name: foothold}
        self.reference, self.body, self.angles = reference, body, targets[-1]
        self.command, self.order, self.last_leg = command, order, name
        return targets

    def _supported(self, pose, lifted):
        """Move pose the shortest way to support_margin inside the edge that the
        two feet beside the lifted leg form. This is the only edge near the body."""
        names = list(self.legs)  # counter-clockwise around the body
        i = names.index(lifted)
        after = self.feet[names[(i + 1) % len(names)]][:2]
        before = self.feet[names[i - 1]][:2]
        edge = (before - after) / np.linalg.norm(before - after)
        inward = np.array([edge[1], -edge[0]])  # away from the lifted leg
        missing = self.support_margin - (pose[:2] - after) @ inward
        return np.array([*(pose[:2] + max(0.0, missing) * inward), pose[2]])

    def _body_path(self, goal):
        s = np.arange(1, self.shift_samples + 1) / self.shift_samples
        return self.body + ease(s)[:, None] * (goal - self.body)

    @staticmethod
    def _place(pose, point):
        x, y, _ = compose(pose, [point[0], point[1], 0])
        return np.array([x, y, point[2]])

    def _solve(self, body_path, feet):
        """Joint targets for a body path and feet given as points or paths."""
        c, s = np.cos(body_path[:, 2]), np.sin(body_path[:, 2])
        columns = []
        for name, leg in self.legs.items():
            foot = np.broadcast_to(feet[name], (len(body_path), 3))
            dx, dy = (foot[:, :2] - body_path[:, :2]).T
            local = np.column_stack([c * dx + s * dy, -s * dx + c * dy, foot[:, 2]])
            try:
                columns.append(np.array([leg.inverse(point) for point in local]))
            except KinematicsError as error:
                raise GaitError(f"step rejected: {error}") from error
        return np.hstack(columns)

    def _check_speed(self, targets):
        speed = np.abs(np.diff(targets, axis=0, prepend=self.angles[None])) / self.dt
        if speed.max() > self.speed_limit:
            leg, joint = divmod(int(speed.max(axis=0).argmax()), len(JOINTS))
            raise GaitError(
                f"step rejected: {list(self.legs)[leg]} {JOINTS[joint]} needs "
                f"{speed.max():.1f} rad/s, limit is {self.speed_limit} rad/s"
            )
