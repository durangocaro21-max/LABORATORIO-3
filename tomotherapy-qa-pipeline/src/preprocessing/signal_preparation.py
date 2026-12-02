"""Preparation of the gantry-angle signal (Lab 1 part of the project)."""
import numpy as np
import pandas as pd

from src import config


def load_gantry_signal(raw_dir=config.DATA_RAW):
    """Read the raw gantry-angle signal.

    Parameters
    ----------
    raw_dir : pathlib.Path or str
        Folder with the raw files.

    Returns
    -------
    pandas.DataFrame
        Table with ``time_s`` and ``gantry_angle_deg``.
    """
    return pd.read_csv(type(config.DATA_RAW)(raw_dir) / config.RAW_GANTRY_FILE)


def unwrap_angle(angle_deg):
    """Remove the 0-360 degrees jumps of an angle signal.

    The raw angle jumps from about 360 back to 0 in every rotation, so it is "unwrapped" by
    accumulating the small steps between consecutive samples instead of the raw value.

    Parameters
    ----------
    angle_deg : array-like
        Angle in degrees, wrapped between 0 and 360.

    Returns
    -------
    numpy.ndarray
        Monotonic (continuous) angle in degrees.
    """
    angle_deg = np.asarray(angle_deg, dtype=float)
    unwrapped = [angle_deg[0]]
    for i in range(1, len(angle_deg)):
        step = angle_deg[i] - angle_deg[i - 1]
        if step < -180:
            step += 360
        elif step > 180:
            step -= 360
        unwrapped.append(unwrapped[-1] + step)
    return np.array(unwrapped)
