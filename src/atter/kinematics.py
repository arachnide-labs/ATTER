"""Closed-form forward and inverse kinematics for one leg.

Positions are in the body frame, in metres. Angles are in radians, ordered
coxa, femur, knee, with the sign convention from config.yaml. The foot point is
the centre of the foot sphere (the MJCF site "<leg>_foot"), which sits
foot_radius above the sole.
"""
import math

import numpy as np

JOINTS = ("coxa", "femur", "knee")
ANGLE_TOLERANCE = 1e-6  # rad, absorbs rounding for targets exactly on a limit
SINE_TOLERANCE = 1e-9  # absorbs rounding for a fully stretched or folded leg


class KinematicsError(ValueError):
    """The leg cannot place its foot at the requested position."""


class UnreachableError(KinematicsError):
    """No joint angles reach the target, even without joint limits."""


class JointLimitError(KinematicsError):
    """The target needs at least one joint outside its range.

    angles holds the solution that was rejected, violations the joint names.
    """

    def __init__(self, message, angles, violations):
        super().__init__(message)
        self.angles = angles
        self.violations = violations


class LegKinematics:
    def __init__(self, config, leg):
        """config is the parsed config.yaml, leg a key of its "legs" section."""
        g = config["geometry"]
        self.leg = leg
        self.azimuth = math.radians(config["legs"][leg])
        self.axis_radius = g["coxa_axis_radius"]
        self.coxa = g["coxa"]
        self.femur = g["femur"]
        self.tibia = g["tibia"] - g["foot_radius"]  # knee axis to foot centre
        ranges = np.radians([config["joints"][name]["range"] for name in JOINTS])
        self.lower, self.upper = ranges.T

    def forward(self, angles):
        """Return the foot position. Joint limits are not checked."""
        coxa, femur, knee = angles
        tilt = knee - femur  # positive: foot points inward
        reach = self.coxa + self.femur * math.cos(femur) - self.tibia * math.sin(tilt)
        yaw = self.azimuth + coxa
        return np.array([
            self.axis_radius * math.cos(self.azimuth) + reach * math.cos(yaw),
            self.axis_radius * math.sin(self.azimuth) + reach * math.sin(yaw),
            self.femur * math.sin(femur) - self.tibia * math.cos(tilt),
        ])

    def inverse(self, position):
        """Return the joint angles that place the foot at position.

        Raises UnreachableError or JointLimitError; targets are never clamped.
        """
        px, py, z = (float(v) for v in position)
        if not all(map(math.isfinite, (px, py, z))):
            raise UnreachableError(f"{self.leg}: target is not finite: {(px, py, z)}")

        # Leg frame: origin on the coxa axis, x pointing away from the body.
        cos_az, sin_az = math.cos(self.azimuth), math.sin(self.azimuth)
        x = cos_az * px + sin_az * py - self.axis_radius
        y = -sin_az * px + cos_az * py
        coxa = math.atan2(y, x)

        # Two-link problem in the vertical plane, seen from the femur axis.
        u = math.hypot(x, y) - self.coxa
        sin_knee = (self.femur**2 + self.tibia**2 - u**2 - z**2) / (2 * self.femur * self.tibia)
        if abs(sin_knee) > 1 + SINE_TOLERANCE:
            raise UnreachableError(
                f"{self.leg}: foot is {math.hypot(u, z) * 1000:.1f} mm from the femur axis, "
                f"reachable is {abs(self.femur - self.tibia) * 1000:.1f} "
                f"to {(self.femur + self.tibia) * 1000:.1f} mm"
            )
        # The other solution, pi - knee, bends the knee past 90 degrees.
        knee = math.asin(max(-1.0, min(1.0, sin_knee)))
        femur = math.atan2(z, u) - math.atan2(
            -self.tibia * math.cos(knee), self.femur - self.tibia * math.sin(knee)
        )
        femur = math.remainder(femur, math.tau)

        angles = np.array([coxa, femur, knee])
        outside = (angles < self.lower - ANGLE_TOLERANCE) | (angles > self.upper + ANGLE_TOLERANCE)
        if outside.any():
            details = ", ".join(
                f"{JOINTS[i]} {math.degrees(angles[i]):.2f} deg outside "
                f"[{math.degrees(self.lower[i]):g}, {math.degrees(self.upper[i]):g}]"
                for i in np.flatnonzero(outside)
            )
            violations = tuple(JOINTS[i] for i in np.flatnonzero(outside))
            raise JointLimitError(f"{self.leg}: {details}", angles, violations)
        return angles
