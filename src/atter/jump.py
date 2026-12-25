"""Jump on the spot, and dash: a jump in one direction from standing still.

SIMULATION ONLY until the real servos are tested.

Both are fixed sequences of poses. The robot crouches, pushes off, pulls its feet up,
stretches the legs towards the ground and gives way while it lands. The sequence has no
feedback: the servos report no position, and the flight is only a few commands long.
Whether the robot may jump has to be checked before the start.

In the jump all legs take the same angles. In the dash the feet also move along the
direction of travel (shift), and the two feet on that side are higher than the two
behind (rise). The pattern is turned to the direction, so all four are alike.
"""
import math

import numpy as np

from atter.kinematics import JOINTS, KinematicsError, LegKinematics


class Jump:
    def __init__(self, config, dt, angles, direction=(0, 0)):
        """config is the parsed config.yaml, dt the time between samples in seconds.
        angles are the present joint targets, legs in config order. direction is a unit
        step (x, y) along one axis of the body for a dash, or zero for a jump."""
        self.direction = np.array(direction, dtype=float)
        if sorted(np.abs(self.direction)) not in ([0, 0], [0, 1]):
            raise ValueError(f"a dash goes along one axis of the body, not {tuple(direction)}")
        g = config["dash" if self.dash else "jump"]
        self.stall_time = g["stall_time"]  # s in a row, allowed at the stall torque
        self.samples = round(1 / (config["servo"]["command_rate"] * dt))  # per command
        if self.samples < 1:
            raise ValueError(f"the jump needs a sample for every command, dt is {dt} s")
        self.config = config
        self.legs = [LegKinematics(config, name) for name in config["legs"]]
        stand = {"femur": config["joints"]["femur"]["stand"], "knee": config["joints"]["knee"]["stand"]}
        phases = [*g["phases"], {**stand, "move": g["recover"], "hold": g["settle"]}]
        start = np.array(angles, dtype=float).reshape(-1, len(JOINTS))
        targets = []
        for phase in phases:
            goal = self._pose(phase)
            targets += [start + (goal - start) * i / phase["move"] for i in range(1, phase["move"] + 1)]
            targets += [goal] * phase["hold"]
            start = goal
        self.targets = np.array(targets).reshape(len(targets), -1)  # one row per command
        self.sample = 0

    @property
    def dash(self):
        return bool(self.direction.any())

    def _pose(self, phase):
        """Joint angles of all legs in a phase, shape (legs, 3)."""
        pose = np.array([0 if joint == "coxa" else phase[joint] for joint in JOINTS])
        for joint, angle in zip(JOINTS, pose):
            low, high = self.config["joints"][joint]["range"]
            if not low <= angle <= high:
                raise ValueError(f"jump pose: {joint} {angle} deg outside [{low}, {high}]")
        pose = np.radians(pose)
        shift, rise = phase.get("shift", 0), phase.get("rise", 0)
        if not (shift or rise):
            return np.tile(pose, (len(self.legs), 1))
        goal = []
        for leg in self.legs:
            ahead = np.sign(self.direction @ [math.cos(leg.azimuth), math.sin(leg.azimuth)])
            foot = leg.forward(pose) + [*(shift * self.direction), ahead * rise]
            try:
                goal.append(leg.inverse(foot))
            except KinematicsError as error:
                raise ValueError(f"dash pose: {error}") from error
        return np.array(goal)

    @property
    def done(self):
        return self.sample == len(self.targets) * self.samples

    def update(self):
        """Return the joint targets for the next sample."""
        target = self.targets[min(self.sample // self.samples, len(self.targets) - 1)]
        self.sample = min(self.sample + 1, len(self.targets) * self.samples)
        return target
