"""Keyboard driving without any window code: held keys in, joint targets out.

Keys are plain names ("W", "SHIFT", ...), so a window, a test or a remote control
can feed them.
"""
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
SLOW = "T"  # switches between the sport trot and the slow trot


def command_from_keys(keys, config, sport=False):
    """Return the (vx, vy, yaw rate) command and the rough flag for the held keys.

    Opposite keys cancel. Combined keys share the speed, because travel in x, in y
    and turning all add to the stride of the outermost leg. The rough gait has no
    sport speed.
    """
    rough = ROUGH in keys
    g = config["rough_gait" if rough else "sport_gait" if sport else "trot_gait"]
    direction = np.sum([MOVES[key] for key in keys if key in MOVES] or [(0, 0, 0)], axis=0)
    share = max(1, np.abs(direction).sum())
    return direction / share * [g["speed"], g["speed"], g["turn_rate"]], rough


class Teleop:
    """Drives the robot from held keys: the trot, or the rough crawl with ROUGH held.

    With no key held the robot slows down, puts its feet under the body and stands
    still. STOP, or a speed the gait rejects, stops it with all feet down; it then
    ignores keys that are still held until they are released.

    With flat=True, the caller's word that the ground is flat, the sport trot is the
    default and SLOW switches to the slow trot and back. Sport exceeds the normal
    torque limit and is for simulation only until the real servos are tested, so
    without flat=True only the slow trot is used.
    """

    def __init__(self, config, dt, flat=False):
        self.config = config
        self.dt = dt
        self.flat = flat
        self.slow = False  # the driver's choice, kept by a reset
        self.keys = set()
        self.reset()

    def reset(self):
        """Start again from the standing pose. Held keys must be pressed again."""
        self.gait = TrotGait(self.config, self.dt)
        self.rough = False
        self.message = ""  # why the gait rejected a step
        self.notice = ""
        self.standing = True
        self.stopping = False  # the crawl has to stop after the present step
        self.blocked = bool(self._moves())
        self.idle_steps = 0

    @property
    def sport(self):
        return self.flat and not self.slow

    def press(self, key):
        self.keys.add(key)
        if key == STOP:
            self.stopping = self.blocked = True
        elif key == SLOW:
            if self.flat:
                self.slow = not self.slow
            else:
                self.notice = "Only the slow trot here: sport is for flat ground only."
        elif key in MOVES and not self.blocked:
            self.message = self.notice = ""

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
        command, rough = command_from_keys(set() if self.blocked else self.keys, self.config, self.sport)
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
            self.gait = TrotGait(self.config, self.dt, self.gait.angles)
        self.rough = rough
        self.stopping = False
        return command

    def _reject(self, error):
        self.message = str(error)
        self.blocked = bool(self._moves()) or STOP in self.keys

    def _trot(self, command):
        self.stopping = False  # a zero command is all the trot needs
        try:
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
