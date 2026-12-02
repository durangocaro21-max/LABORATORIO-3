"""Generation of the synthetic raw data used by the project.

The real ArcCHECK/TomoTherapy measurements of the thesis are not available yet, so the project
works with synthetic data that imitate their format:

* 2D dose images (planned reference + measured images of four classes: normal, noise_error,
  shift_error and output_error), exported as "messy" raw CSV files with typical problems
  (dead pixels, hot pixels, negative values, duplicated images, mixed scales and labels).
* A gantry-angle signal (angle vs time) of a helical delivery.
"""
import numpy as np
import pandas as pd

from src import config


def dose_map(dx=0.0, dy=0.0, size=config.IMAGE_SIZE, fov_cm=config.FOV_CM):
    """Build a planned-like relative dose map (not normalized).

    The map is the sum of a main elliptical region, a small secondary lobe and a faint ring.

    Parameters
    ----------
    dx, dy : float
        Displacement of the map in pixels (used to simulate a positioning shift).
    size : int
        Number of rows and columns of the image.
    fov_cm : float
        Half field of view in cm.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(size, size)`` with the relative dose.
    """
    x = np.linspace(-fov_cm, fov_cm, size)
    X, Y = np.meshgrid(x, x)
    pixel_cm = 2 * fov_cm / (size - 1)
    Xs, Ys = X - dx * pixel_cm, Y - dy * pixel_cm
    main = np.exp(-((Xs - 1.0) ** 2 / (2 * 2.4 ** 2) + (Ys + 0.5) ** 2 / (2 * 1.8 ** 2)))
    lobe = 0.45 * np.exp(-((Xs + 4.5) ** 2 / (2 * 1.3 ** 2) + (Ys - 3.5) ** 2 / (2 * 1.3 ** 2)))
    ring = 0.12 * np.exp(-((np.sqrt(Xs ** 2 + Ys ** 2) - 8) ** 2 / (2 * 1.2 ** 2)))
    return 0.9 * main + lobe + ring


def make_planned_reference(size=config.IMAGE_SIZE, fov_cm=config.FOV_CM):
    """Return the planned (TPS-like) reference image normalized to a maximum of 1.

    Parameters
    ----------
    size : int
        Number of rows and columns of the image.
    fov_cm : float
        Half field of view in cm.

    Returns
    -------
    numpy.ndarray
        Reference image of shape ``(size, size)``.
    """
    base = dose_map(size=size, fov_cm=fov_cm)
    return base / base.max()


def acquire_image(label, rng, size=config.IMAGE_SIZE, fov_cm=config.FOV_CM):
    """Simulate one measured image of a given class.

    Every class has a small random shift, noise and output factor (normal behaviour); one of
    them is made much larger depending on the class.

    Parameters
    ----------
    label : str
        One of ``normal``, ``noise_error``, ``shift_error`` or ``output_error``.
    rng : numpy.random.Generator
        Random number generator (so the results are reproducible).
    size : int
        Number of rows and columns of the image.
    fov_cm : float
        Half field of view in cm.

    Returns
    -------
    numpy.ndarray
        Measured image of shape ``(size, size)`` in relative dose.
    """
    peak = dose_map(size=size, fov_cm=fov_cm).max()
    shift = rng.normal(0, 0.05, 2)                    # pixels
    noise_sd = abs(rng.normal(0.007, 0.002))          # relative dose
    gain = rng.normal(1.0, 0.006)                     # output factor
    if label == "noise_error":
        noise_sd = max(rng.normal(0.013, 0.005), 0.007)
    elif label == "shift_error":
        magnitude, angle = rng.uniform(0.1, 0.6), rng.uniform(0, 2 * np.pi)
        shift = np.array([magnitude * np.cos(angle), magnitude * np.sin(angle)])
    elif label == "output_error":
        gain = 1 + rng.choice([-1, 1]) * rng.uniform(0.015, 0.04)
    return gain * dose_map(shift[0], shift[1], size, fov_cm) / peak + rng.normal(0, noise_sd, (size, size))


def generate_image_stack(rng, n_per_class=config.N_PER_CLASS, classes=config.CLASSES):
    """Generate the 3D array of measured images and the true label of each one.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    n_per_class : int
        Number of images of each class.
    classes : list of str
        Names of the classes.

    Returns
    -------
    images : numpy.ndarray
        Array of shape ``(n_images, size, size)``.
    labels : list of str
        True label of each image.
    """
    labels = [c for c in classes for _ in range(n_per_class)]
    images = np.array([acquire_image(label, rng) for label in labels])
    return images, labels


def corrupt_and_export(images, labels, rng):
    """Convert the 3D array to "exported files" with the typical problems of real data.

    Problems added: dead pixels (NaN), hot pixels, impossible negative values, files exported
    in percent instead of fraction, duplicated images, shuffled rows and inconsistent labels.

    Parameters
    ----------
    images : numpy.ndarray
        Array of shape ``(n_images, size, size)``.
    labels : list of str
        True label of each image.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    raw : pandas.DataFrame
        Wide table: ``record_id`` plus one column per pixel (``p_RR_CC``).
    meta : pandas.DataFrame
        Metadata table: ``record_id``, ``label`` (messy) and ``scale``.
    """
    n_images, size = images.shape[0], images.shape[1]
    flat = images.reshape(n_images, -1).copy()
    record_ids = np.arange(1, n_images + 1)

    n_pix = flat.size
    bad = rng.choice(n_pix, int(0.0065 * n_pix), replace=False)
    n_nan, n_hot = int(0.005 * n_pix), int(0.001 * n_pix)
    np.put(flat, bad[:n_nan], np.nan)                                    # dead diodes
    np.put(flat, bad[n_nan:n_nan + n_hot], rng.uniform(1.5, 3, n_hot))   # hot pixels
    np.put(flat, bad[n_nan + n_hot:], -0.5)                              # impossible values
    percent_ids = rng.choice(record_ids, 8, replace=False)               # files in percent
    flat[np.isin(record_ids, percent_ids)] *= 100

    pixel_names = [f"p_{r:02d}_{c:02d}" for r in range(size) for c in range(size)]
    raw = pd.DataFrame(flat, columns=pixel_names)
    raw.insert(0, "record_id", record_ids)
    raw = pd.concat([raw, raw.sample(6, random_state=1)], ignore_index=True)   # duplicated images
    raw = raw.sample(frac=1, random_state=2).reset_index(drop=True)

    messy = {"normal": ["normal", "Normal", " NORMAL"],
             "noise_error": ["noise_error", "Noise_Error", "noise error"],
             "shift_error": ["shift_error", "Shift_error", " shift error "],
             "output_error": ["output_error", "OUTPUT_ERROR", "output error"]}
    meta = pd.DataFrame({"record_id": record_ids,
                         "label": [rng.choice(messy[label]) for label in labels],
                         "scale": np.where(np.isin(record_ids, percent_ids), "percent", "fraction")})
    return raw, meta


def generate_gantry_signal(n_rotations=3, points_per_rotation=90, nominal_speed=12.0, seed=7):
    """Simulate a gantry-angle log of a helical delivery (angle vs time).

    Parameters
    ----------
    n_rotations : int
        Number of complete gantry rotations.
    points_per_rotation : int
        Number of samples per rotation.
    nominal_speed : float
        Nominal angular speed in deg/s.
    seed : int
        Seed of the random number generator (jitter of the angle).

    Returns
    -------
    pandas.DataFrame
        Table with the columns ``time_s`` and ``gantry_angle_deg`` (wrapped to 0-360).
    """
    rng = np.random.default_rng(seed)
    n = n_rotations * points_per_rotation
    dt = (360.0 / nominal_speed) / points_per_rotation
    t = np.array([i * dt for i in range(n)])
    angle = np.array([(nominal_speed * ti + rng.normal(0, 0.3)) % 360 for ti in t])
    return pd.DataFrame({"time_s": t, "gantry_angle_deg": angle})


def save_raw_dataset(output_dir=config.DATA_RAW, seed=config.RANDOM_SEED):
    """Generate the whole synthetic raw dataset and save it as CSV files.

    Files written in ``output_dir``: the raw images (wide table), their metadata, the planned
    reference image and the gantry-angle signal.

    Parameters
    ----------
    output_dir : pathlib.Path or str
        Folder where the files are written.
    seed : int
        Seed of the random number generator.

    Returns
    -------
    dict
        Paths of the written files.
    """
    rng = np.random.default_rng(seed)
    images, labels = generate_image_stack(rng)
    raw, meta = corrupt_and_export(images, labels, rng)

    paths = {
        "images": config.DATA_RAW / config.RAW_IMAGES_FILE,
        "metadata": config.DATA_RAW / config.RAW_METADATA_FILE,
        "reference": config.DATA_RAW / config.RAW_REFERENCE_FILE,
        "gantry": config.DATA_RAW / config.RAW_GANTRY_FILE,
    }
    if str(output_dir) != str(config.DATA_RAW):
        paths = {k: type(config.DATA_RAW)(output_dir) / v.name for k, v in paths.items()}
    paths["images"].parent.mkdir(parents=True, exist_ok=True)

    raw.to_csv(paths["images"], index=False, float_format="%.5f")
    meta.to_csv(paths["metadata"], index=False)
    np.savetxt(paths["reference"], make_planned_reference(), delimiter=",", fmt="%.6f")
    generate_gantry_signal().to_csv(paths["gantry"], index=False)
    return paths
