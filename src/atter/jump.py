"""Jump on the spot: a fixed sequence of poses, the same for all four legs.

SIMULATION ONLY until the real servos are tested.

The robot crouches, pushes off, pulls its feet up, stretches the legs towards the
ground and gives way while it lands. The sequence has no feedback: the servos report
no position, and the flight is only a few commands long. Whether the robot may jump
has to be checked before the start.
"""
import numpy as np

from atter.kinematics import JOINTS


class Jump:
    def __init__(self, config, dt, angles):
        """config is the parsed config.yaml, dt the time between samples in seconds.
        angles are the present joint targets, legs in config order."""
        g = config["jump"]
        self.samples = round(1 / (config["servo"]["command_rate"] * dt))  # per command
        if self.samples < 1:
            raise ValueError(f"the jump needs a sample for every command, dt is {dt} s")
        stand = {"femur": config["joints"]["femur"]["stand"], "knee": config["joints"]["knee"]["stand"]}
        phases = [*g["phases"], {**stand, "move": g["recover"], "hold": g["settle"]}]
        start = np.array(angles, dtype=float).reshape(-1, len(JOINTS))
        targets = []
        for phase in phases:
            pose = np.array([0 if joint == "coxa" else phase[joint] for joint in JOINTS])
            for joint, angle in zip(JOINTS, pose):
                low, high = config["joints"][joint]["range"]
                if not low <= angle <= high:
                    raise ValueError(f"jump pose: {joint} {angle} deg outside [{low}, {high}]")
            goal = np.tile(np.radians(pose), (len(start), 1))
            targets += [start + (goal - start) * i / phase["move"] for i in range(1, phase["move"] + 1)]
            targets += [goal] * phase["hold"]
            start = goal
        self.targets = np.array(targets).reshape(len(targets), -1)  # one row per command
        self.sample = 0

    @property
    def done(self):
        return self.sample == len(self.targets) * self.samples

    def update(self):
        """Return the joint targets for the next sample."""
        target = self.targets[min(self.sample // self.samples, len(self.targets) - 1)]
        self.sample = min(self.sample + 1, len(self.targets) * self.samples)
        return target
