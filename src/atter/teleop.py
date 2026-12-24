"""Keyboard driving without any window code: held keys in, joint targets out.

Keys are plain names ("W", "SHIFT", ...), so a window, a test or a remote control
can feed them.
"""
import math

import numpy as np

from atter.gait import CrawlGait, GaitError
from atter.trot import TrotGait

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
SLOW = "T"  # switches the slow mode on and off
TERRAIN = "G"  # switches the terrain mode on and off
# Modes of the trot and the config section with their speed.
MODES = {"normal": "trot_gait", "slow": "slow_gait", "terrain": "terrain_gait"}


def command_from_keys(keys, config, mode="normal"):
    """Return the (vx, vy, yaw rate) command and the rough flag for the held keys.

    Opposite keys cancel. Combined keys share the speed, because travel in x, in y
    and turning all add to the stride of the outermost leg. The rough gait has
    only one speed.
    """
    rough = ROUGH in keys
    g = config["rough_gait" if rough else MODES[mode]]
    direction = np.sum([MOVES[key] for key in keys if key in MOVES] or [(0, 0, 0)], axis=0)
    share = max(1, np.abs(direction).sum())
    return direction / share * [g["speed"], g["speed"], g["turn_rate"]], rough


class Teleop:
    """Drives the robot from held keys: the trot, or the rough crawl with ROUGH held.

    With no key held the robot slows down, puts its feet under the body and stands
    still. STOP, or a speed the gait rejects, stops it with all feet down; it then
    ignores keys that are still held until they are released.

    SLOW switches to a slower trot and back. The driver alone chooses the mode, on any
    ground. The normal speed exceeds half of the stall torque and is for simulation
    only until the real servos are tested.

    TERRAIN switches to quick high steps for small obstacles and back. The change waits
    for the start of a step and for the speed of the new mode; the robot keeps walking.
    It is for simulation only as well. SLOW leaves the terrain mode.
    """

    def __init__(self, config, dt):
        self.config = config
        self.dt = dt
        self.slow = False  # the driver's choices, kept by a reset
        self.terrain = False
        self.keys = set()
        self.reset()

    def reset(self):
        """Start again from the standing pose. Held keys must be pressed again."""
        self.gait = TrotGait(self.config, self.dt, terrain=self.terrain)
        self.rough = False
        self.message = ""  # why the gait rejected a step
        self.standing = True
        self.stopping = False  # the crawl has to stop after the present step
        self.blocked = bool(self._moves())
        self.idle_steps = 0

    @property
    def wanted(self):
        """The mode of the trot that the driver chose."""
        return "terrain" if self.terrain else "slow" if self.slow else "normal"

    @property
    def mode(self):
        """The mode the robot walks in now."""
        if self.rough:
            return "rough"
        return "terrain" if self.gait.terrain else "slow" if self.slow else "normal"

    def press(self, key):
        self.keys.add(key)
        if key == STOP:
            self.stopping = self.blocked = True
        elif key == SLOW:
            self.slow = self.terrain or not self.slow
            self.terrain = False
        elif key == TERRAIN:
            self.terrain = not self.terrain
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
        command, rough = command_from_keys(set() if self.blocked else self.keys, self.config, self.wanted)
        if command.any() and rough != self.rough:
            command = self._change_gait(rough, command)
        return self._crawl(command, up) if self.rough else self._trot(command)

    def _moves(self):
        return self.keys & MOVES.keys()

    def _change_gait(self, rough, command):
        """Change the gait if the robot can do so now; return the command to follow."""
        if rough:
            if not self.standing:
                return np.zeros(3)  # the crawl starts with all feet down under the body
            self.gait = CrawlGait(self.config, self.dt, rough=True, angles=self.gait.angles)
        else:
            if not self.gait.step_done:
                return np.zeros(3)  # finish the step, all feet must be down
            self.gait = TrotGait(self.config, self.dt, self.gait.angles, self.terrain)
        self.rough = rough
        self.stopping = False
        return command

    def _slow_enough(self):
        """Whether the robot has slowed down to the speed of the wanted mode."""
        g = self.config[MODES[self.wanted]]
        vx, vy, rate = self.gait.command
        return math.hypot(vx, vy) / g["speed"] + abs(rate) / g["turn_rate"] <= 1.001

    def _reject(self, error):
        self.message = str(error)
        self.blocked = bool(self._moves()) or STOP in self.keys

    def _trot(self, command):
        self.stopping = False  # a zero command is all the trot needs
        try:
            if self.terrain != self.gait.terrain and self.gait.step_start and self._slow_enough():
                self.gait.set_terrain(self.terrain)
            angles = self.gait.update(command)
        except GaitError as error:
            self._reject(error)
            try:
                angles = self.gait.update(np.zeros(3))
            except GaitError:
                angles = self.gait.angles  # hold the last good targets
        self.standing = self.gait.standing
        return angles

    def _crawl(self, command, up):
        if self.gait.step_done:
            if self.stopping:
                self.gait.halt()
                self.standing, self.stopping = True, False
            if command.any():
                self.standing = False
                self.idle_steps = 0
            elif not self.standing and not self.gait.command.any():
                # One round of steps without travel centres the feet.
                self.idle_steps += 1
                self.standing = self.idle_steps > len(self.gait.legs)
        if self.standing:
            self.gait.observe(up)
            return self.gait.angles
        try:
            return self.gait.update(command, up)
        except GaitError as error:
            self.gait.halt()
            self.standing, self.stopping = True, False
            self._reject(error)
            return self.gait.angles
