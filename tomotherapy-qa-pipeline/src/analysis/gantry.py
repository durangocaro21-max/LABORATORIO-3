"""Kinematic analysis of the gantry-angle signal (numerical derivative and integral).

The derivative (angular velocity) and the integral (total rotation) are implemented with
loops (central differences and trapezoidal rule) and with vectorized NumPy functions.
"""
import numpy as np

from src.preprocessing.signal_preparation import unwrap_angle

_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz   # NumPy >= 2.0 renamed trapz


class GantrySignalAnalyzer:
    """Store a gantry angle vs time signal and compute speed and rotation.

    Parameters
    ----------
    t : array-like
        Time in seconds.
    angle_deg : array-like
        Gantry angle in degrees (wrapped between 0 and 360).
    nominal_speed : float
        Nominal angular speed in deg/s.
    """

    def __init__(self, t, angle_deg, nominal_speed):
        """Store the signal as NumPy arrays (see the class docstring for the parameters)."""
        self.t = np.asarray(t, dtype=float)
        self.angle_deg = np.asarray(angle_deg, dtype=float)
        self.nominal_speed = nominal_speed

    def unwrapped_angle(self):
        """Return the angle without the 360 -> 0 jumps.

        Returns
        -------
        numpy.ndarray
            Continuous angle in degrees.
        """
        return unwrap_angle(self.angle_deg)

    def angular_velocity_loops(self):
        """Angular velocity (derivative of the angle) with a central difference and ``for`` loops.

        The complexity is ``O(n)`` for a signal with ``n`` samples.

        Returns
        -------
        numpy.ndarray
            Angular velocity in deg/s.
        """
        theta = self.unwrapped_angle()
        n = len(theta)
        v = np.zeros(n)
        for i in range(1, n - 1):
            v[i] = (theta[i + 1] - theta[i - 1]) / (self.t[i + 1] - self.t[i - 1])
        v[0] = (theta[1] - theta[0]) / (self.t[1] - self.t[0])
        v[-1] = (theta[-1] - theta[-2]) / (self.t[-1] - self.t[-2])
        return v

    def angular_velocity_vectorized(self):
        """Angular velocity with ``numpy.gradient`` (no explicit loop).

        Returns
        -------
        numpy.ndarray
            Angular velocity in deg/s.
        """
        return np.gradient(self.unwrapped_angle(), self.t)

    def total_rotation_loops(self):
        """Total rotation (integral of the angular velocity) with the trapezoidal rule and a loop.

        Returns
        -------
        float
            Total rotation in degrees.
        """
        v = self.angular_velocity_loops()
        total = 0.0
        for i in range(len(v) - 1):
            dt = self.t[i + 1] - self.t[i]
            total += 0.5 * (v[i] + v[i + 1]) * dt
        return total

    def total_rotation_vectorized(self):
        """Total rotation with the vectorized trapezoidal rule of NumPy.

        Returns
        -------
        float
            Total rotation in degrees.
        """
        return float(_trapezoid(self.angular_velocity_vectorized(), self.t))

    def out_of_tolerance(self, tol_deg_s=0.6):
        """List the samples whose speed differs from the nominal one by more than the tolerance.

        Parameters
        ----------
        tol_deg_s : float
            Tolerance in deg/s.

        Returns
        -------
        list of int
            Indices of the samples out of tolerance (list comprehension).
        """
        v = self.angular_velocity_vectorized()
        return [i for i, val in enumerate(v) if abs(val - self.nominal_speed) > tol_deg_s]

    def summary(self, expected_rotation=None):
        """Summarize the kinematics of the signal.

        Parameters
        ----------
        expected_rotation : float, optional
            Expected total rotation in degrees (for the relative error).

        Returns
        -------
        dict
            Mean speed, total rotation, and (if given) the error with respect to the expected rotation.
        """
        total = self.total_rotation_vectorized()
        out = {"mean_speed_deg_s": float(self.angular_velocity_vectorized().mean()),
               "total_rotation_deg": float(total),
               "n_out_of_tolerance": len(self.out_of_tolerance())}
        if expected_rotation:
            out["rotation_error_pct"] = float(100 * (total - expected_rotation) / expected_rotation)
        return out
