"""Keyboard driving without any window code: held keys in, joint targets out.

Keys are plain names ("W", "SHIFT", ...), so a window, a test or a remote control
can feed them.
"""
import math

import numpy as np

from atter.gait import CrawlGait, GaitError

# Direction of each key as (vx, vy, yaw rate), in units of the configured speed.
MOVES = {
    "W": (1, 0, 0),
    "S": (-1, 0, 0),
    "A": (0, 1, 0),
    "D": (0, -1, 0),
    "Q": (0, 0, 1),
    "E": (0, 0, -1),
}
ROUGH = "SHIFT"
STOP = "SPACE"


def command_from_keys(keys, config):
    """Return the (vx, vy, yaw rate) command and the rough flag for the held keys.

    Opposite keys cancel. Combined keys share the speed, because travel in x, in y
    and turning all add to the stride of the outermost leg.
    """
    rough = ROUGH in keys
    g = {**config["gait"], **(config["rough_gait"] if rough else {})}
    direction = np.sum([MOVES[key] for key in keys if key in MOVES] or [(0, 0, 0)], axis=0)
    share = max(1, np.abs(direction).sum())
    return direction / share * [g["speed"], g["speed"], g["turn_rate"]], rough


class Teleop:
    """Drives the gait from held keys.

    With no key held the robot slows down, takes one round of steps to centre its
    feet and stands still. STOP, or a step the gait rejects, stops it with all feet
    down; it then ignores keys that are still held until they are released.
    """

    def __init__(self, config, dt):
        self.config = config
        self.dt = dt
        self.keys = set()
        self.reset()

    def reset(self):
        """Start again from the standing pose. Held keys must be pressed again."""
        self.gait = CrawlGait(self.config, self.dt)
        self.message = ""
        self.standing = True
        self.stopping = False
        self.blocked = bool(self._moves())
        self.idle_steps = 0

    def press(self, key):
        self.keys.add(key)
        if key == STOP:
            self.stopping = self.blocked = True
        elif key in MOVES and not self.blocked:
            self.message = ""

    def release(self, key):
        self.keys.discard(key)
        if not self._moves() and STOP not in self.keys:
            self.blocked = False

    def release_all(self):
        """Call when the window loses focus: later releases would go unseen."""
        for key in list(self.keys):
            self.release(key)

    def update(self, up):
        """Return the joint targets for the next sample; up comes from the IMU."""
        command, rough = command_from_keys(set() if self.blocked else self.keys, self.config)
        if self.gait.step_done:
            if self.stopping:
                self.gait.halt()
                self.standing, self.stopping = True, False
            self._between_steps(command, rough)
        if self.standing:
            self.gait.observe(up)
            return self.gait.angles
        try:
            return self.gait.update(command, up)
        except GaitError as error:
            self.gait.halt()
            self.standing, self.stopping = True, False
            self.blocked = bool(self._moves()) or STOP in self.keys
            self.message = str(error)
            return self.gait.angles

    def _moves(self):
        return self.keys & MOVES.keys()

    def _between_steps(self, command, rough):
        if command.any():
            self.standing = False
            self.idle_steps = 0
            # The rough gait takes longer steps, so slow down before switching to it.
            if not rough or self._load(self.gait.command) <= 1 + 1e-9:
                if rough != self.gait.rough:
                    self.gait.set_rough(rough)
        elif not self.standing and not self.gait.command.any():
            self.idle_steps += 1
            self.standing = self.idle_steps > len(self.gait.legs)

    def _load(self, command):
        """Share of the rough gait's speed that a command uses."""
        g = {**self.config["gait"], **self.config["rough_gait"]}
        return math.hypot(*command[:2]) / g["speed"] + abs(command[2]) / g["turn_rate"]
