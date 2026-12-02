"""Cleaning and preparation of the raw dose images with Pandas.

The raw files contain the typical problems of exported data. The functions of this module
solve them step by step and are combined in :func:`run_cleaning_pipeline`:

1. remove duplicated images,
2. unify the scale (percent -> fraction),
3. unify the labels,
4. convert the wide table (one row per image) into a long table (one row per pixel),
5. replace impossible values by missing values,
6. detect hot pixels (without removing the noise of the images),
7. interpolate the missing pixels,
8. merge labels and reference image, keep a region of interest (ROI),
9. create new variables (difference to the plan, dose region) and go back to a 3D array.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config


@dataclass
class CleanedData:
    """Container with the result of :func:`run_cleaning_pipeline`.

    Attributes
    ----------
    images : numpy.ndarray
        Cleaned images of the ROI, shape ``(n_images, n_rows, n_cols)``.
    reference : numpy.ndarray
        Planned reference image of the ROI.
    labels : pandas.Series
        Class of each image (index = ``record_id``).
    region_table : pandas.DataFrame
        Mean absolute difference to the plan by class and dose region.
    log : dict
        Number of problems found/corrected in each cleaning step.
    example : dict
        Image with the largest number of corrected pixels: ``record_id``, ``bad_map``
        (True where a pixel was corrected) and ``clean_map`` (cleaned image).
    """

    images: np.ndarray
    reference: np.ndarray
    labels: pd.Series
    region_table: pd.DataFrame
    log: dict
    example: dict


def load_raw_dataset(raw_dir=config.DATA_RAW):
    """Read the raw CSV files of the project.

    Parameters
    ----------
    raw_dir : pathlib.Path or str
        Folder with the raw files.

    Returns
    -------
    df : pandas.DataFrame
        Wide table of images (``record_id`` + one column per pixel).
    meta_df : pandas.DataFrame
        Metadata of the images.
    planned : numpy.ndarray
        Planned reference image.
    """
    raw_dir = type(config.DATA_RAW)(raw_dir)
    df = pd.read_csv(raw_dir / config.RAW_IMAGES_FILE)
    meta_df = pd.read_csv(raw_dir / config.RAW_METADATA_FILE)
    planned = np.loadtxt(raw_dir / config.RAW_REFERENCE_FILE, delimiter=",")
    return df, meta_df, planned


def get_pixel_columns(df):
    """Return the names of the pixel columns (those that start with ``p_``).

    Parameters
    ----------
    df : pandas.DataFrame
        Wide table of images.

    Returns
    -------
    list of str
        Names of the pixel columns.
    """
    return [c for c in df.columns if c.startswith("p_")]


def inspect_raw_images(df, meta_df):
    """Summarize the problems of the raw data (used to justify every cleaning step).

    Parameters
    ----------
    df : pandas.DataFrame
        Wide table of images.
    meta_df : pandas.DataFrame
        Metadata of the images.

    Returns
    -------
    dict
        Number of duplicated ids, missing pixels, label spellings and files in percent.
    """
    pixel_cols = get_pixel_columns(df)
    return {
        "n_rows": len(df),
        "n_pixel_columns": len(pixel_cols),
        "duplicated_record_id": int(df["record_id"].duplicated().sum()),
        "missing_pixels": int(df[pixel_cols].isna().sum().sum()),
        "label_spellings": int(meta_df["label"].nunique()),
        "files_in_percent": int((meta_df["scale"] == "percent").sum()),
    }


def remove_duplicate_images(df):
    """Remove duplicated images (same ``record_id``).

    A duplicated image would count twice in the statistics and could end in the training and
    in the test set at the same time.

    Parameters
    ----------
    df : pandas.DataFrame
        Wide table of images.

    Returns
    -------
    pandas.DataFrame
        Table without duplicated images.
    """
    return df.drop_duplicates(subset="record_id").copy()


def unify_scale(df, meta_df):
    """Convert the images exported in percent (0-100) to fraction (0-1).

    Parameters
    ----------
    df : pandas.DataFrame
        Wide table of images.
    meta_df : pandas.DataFrame
        Metadata with the ``scale`` of each file.

    Returns
    -------
    pandas.DataFrame
        Wide table with all the images in fraction.
    """
    pixel_cols = get_pixel_columns(df)
    out = df.merge(meta_df[["record_id", "scale"]], on="record_id", how="left")
    is_percent = out["scale"] == "percent"
    out.loc[is_percent, pixel_cols] = out.loc[is_percent, pixel_cols] / 100
    return out.drop(columns="scale")


def normalize_labels(meta_df, classes=config.CLASSES):
    """Unify the spelling of the labels and convert them to an ordered categorical type.

    Upper/lower case, spaces and underscores are unified with the ``str`` methods, and then
    ``map`` with a dictionary is used to check that every label is a valid class.

    Parameters
    ----------
    meta_df : pandas.DataFrame
        Metadata with the messy ``label`` column.
    classes : list of str
        Valid classes.

    Returns
    -------
    pandas.DataFrame
        Copy of the metadata with a clean categorical ``label`` column.

    Raises
    ------
    ValueError
        If some label does not correspond to any valid class.
    """
    out = meta_df.copy()
    cleaned = out["label"].str.strip().str.lower().str.replace(" ", "_")
    valid = {c: c for c in classes}
    mapped = cleaned.map(valid)
    if mapped.isna().any():
        raise ValueError(f"Unknown labels found: {sorted(cleaned[mapped.isna()].unique())}")
    out["label"] = pd.Categorical(mapped, categories=classes, ordered=True)
    return out


def wide_to_long(df):
    """Convert the wide table (images x pixels) to a long table (one row per pixel).

    The row and column of every pixel are extracted from the column names with ``str.extract``.
    The long format makes it possible to clean with ``groupby`` per image and per pixel row.

    Parameters
    ----------
    df : pandas.DataFrame
        Wide table of images.

    Returns
    -------
    pandas.DataFrame
        Table with the columns ``record_id``, ``dose``, ``row`` and ``col``.
    """
    long = df.melt(id_vars="record_id", var_name="pixel", value_name="dose")
    coords = long["pixel"].str.extract(r"p_(\d+)_(\d+)").astype(int)
    long["row"], long["col"] = coords[0], coords[1]
    long = long.drop(columns="pixel")
    return long.sort_values(["record_id", "row", "col"]).reset_index(drop=True)


def remove_impossible_values(long, threshold=-0.2):
    """Replace impossible values by missing values.

    A small negative value can appear in a noisy measurement, but a very negative relative
    dose cannot be real, so only values below ``threshold`` are treated as errors.

    Parameters
    ----------
    long : pandas.DataFrame
        Long table of pixels.
    threshold : float
        Values below this number are considered impossible.

    Returns
    -------
    long : pandas.DataFrame
        Table where the impossible values are NaN.
    n_impossible : int
        Number of replaced values.
    """
    out = long.copy()
    mask = out["dose"] < threshold
    out.loc[mask, "dose"] = np.nan
    return out, int(mask.sum())


def flag_hot_pixels(long, threshold=0.25, window=5):
    """Replace hot/cold pixels by missing values.

    A pixel is a hot/cold pixel if it differs from the rolling median of its neighbours (same
    row of the same image) by more than ``threshold``. The default threshold is much bigger
    than the noise of the images, so the noise of the ``noise_error`` class is NOT removed
    (it is the pattern to be detected later).

    Parameters
    ----------
    long : pandas.DataFrame
        Long table of pixels (sorted by image, row and column).
    threshold : float
        Maximum accepted difference to the rolling median.
    window : int
        Number of neighbour pixels used for the median.

    Returns
    -------
    long : pandas.DataFrame
        Table where the hot/cold pixels are NaN.
    n_hot : int
        Number of replaced pixels.
    """
    out = long.copy()
    roll_median = out.groupby(["record_id", "row"])["dose"].transform(
        lambda s: s.rolling(window, center=True, min_periods=1).median())
    is_hot = (out["dose"] - roll_median).abs() > threshold
    out.loc[is_hot, "dose"] = np.nan
    return out, int(is_hot.sum())


def interpolate_missing(long):
    """Fill the missing pixels by linear interpolation along the row of each image.

    Interpolation is preferred to deleting pixels because the images must keep their 2D
    structure (needed for gradients and 2D Fourier transform). The planned dose is smooth, so
    interpolating between neighbours is reasonable.

    Parameters
    ----------
    long : pandas.DataFrame
        Long table of pixels with NaN values.

    Returns
    -------
    pandas.DataFrame
        Table with the new column ``bad`` (True where the pixel was corrected) and without NaN.
    """
    out = long.copy()
    out["bad"] = out["dose"].isna()
    out["dose"] = out.groupby(["record_id", "row"])["dose"].transform(
        lambda s: s.interpolate(limit_direction="both"))
    return out


def add_labels_and_reference(long, meta_df, planned):
    """Merge the class label and the planned dose of every pixel.

    Parameters
    ----------
    long : pandas.DataFrame
        Long table of pixels.
    meta_df : pandas.DataFrame
        Clean metadata (``record_id`` and ``label``).
    planned : numpy.ndarray
        Planned reference image.

    Returns
    -------
    pandas.DataFrame
        Long table with the columns ``label`` and ``planned``.
    """
    rows, cols = np.indices(planned.shape)
    planned_df = pd.DataFrame({"row": rows.ravel(), "col": cols.ravel(), "planned": planned.ravel()})
    out = long.merge(meta_df[["record_id", "label"]], on="record_id", how="left")
    return out.merge(planned_df, on=["row", "col"], how="left")


def crop_roi(long, roi=config.ROI):
    """Keep only the pixels inside the region of interest (ROI).

    The border of the images is far from the treated region, has almost no dose, and the
    diodes at the edge of the array are less reliable. In addition, the abrupt border of an
    image adds artifacts to the Fourier transform.

    Parameters
    ----------
    long : pandas.DataFrame
        Long table of pixels with ``row`` and ``col``.
    roi : tuple of int
        ``(start, stop)`` of the rows and columns that are kept.

    Returns
    -------
    pandas.DataFrame
        Long table restricted to the ROI.
    """
    mask = long["row"].between(roi[0], roi[1] - 1) & long["col"].between(roi[0], roi[1] - 1)
    return long[mask].copy()


def add_difference_variables(roi_long):
    """Create the difference to the plan and a categorical dose region.

    Parameters
    ----------
    roi_long : pandas.DataFrame
        Long table of the ROI with ``dose`` and ``planned``.

    Returns
    -------
    pandas.DataFrame
        Table with the new columns ``diff``, ``abs_diff`` and ``region`` (low/medium/high dose
        according to ``pd.cut`` of the planned dose at 20 % and 80 %).
    """
    out = roi_long.copy()
    out["diff"] = out["dose"] - out["planned"]
    out["abs_diff"] = out["diff"].abs()
    out["region"] = pd.cut(out["planned"], bins=[-np.inf, 0.2, 0.8, np.inf],
                           labels=["low dose", "medium dose", "high dose"])
    return out


def long_to_stack(roi_long, roi=config.ROI):
    """Convert the long table of the ROI back to a 3D array of images.

    Parameters
    ----------
    roi_long : pandas.DataFrame
        Long table of the ROI.
    roi : tuple of int
        ROI used to crop the images (to know the size of each image).

    Returns
    -------
    images : numpy.ndarray
        Array of shape ``(n_images, n_rows, n_rows)``.
    ids : numpy.ndarray
        ``record_id`` of every image (same order as the first axis of ``images``).
    """
    ordered = roi_long.sort_values(["record_id", "row", "col"])
    ids = np.sort(ordered["record_id"].unique())
    n = roi[1] - roi[0]
    return ordered["dose"].to_numpy().reshape(len(ids), n, n), ids


def run_cleaning_pipeline(raw_dir=config.DATA_RAW, roi=config.ROI):
    """Run the complete cleaning pipeline from the raw CSV files.

    Parameters
    ----------
    raw_dir : pathlib.Path or str
        Folder with the raw files.
    roi : tuple of int
        Region of interest to keep.

    Returns
    -------
    CleanedData
        Cleaned images, reference, labels, a summary table and a log of the corrections.
    """
    df, meta_df, planned = load_raw_dataset(raw_dir)
    log = {"raw": inspect_raw_images(df, meta_df)}

    df = remove_duplicate_images(df)
    df = unify_scale(df, meta_df)
    meta_df = normalize_labels(meta_df)

    long = wide_to_long(df)
    long, log["impossible_values"] = remove_impossible_values(long)
    long, log["hot_pixels"] = flag_hot_pixels(long)
    long = interpolate_missing(long)
    log["corrected_pixels"] = int(long["bad"].sum())
    worst = long.groupby("record_id")["bad"].sum().idxmax()
    one = long[long["record_id"] == worst].sort_values(["row", "col"])
    side = int(np.sqrt(len(one)))
    example = {"record_id": int(worst),
               "bad_map": one["bad"].to_numpy().reshape(side, side),
               "clean_map": one["dose"].to_numpy().reshape(side, side)}

    long = add_labels_and_reference(long, meta_df, planned)
    roi_long = add_difference_variables(crop_roi(long, roi))
    region_table = (roi_long.groupby(["label", "region"], observed=True)["abs_diff"]
                    .mean().unstack().round(4))

    images, ids = long_to_stack(roi_long, roi)
    reference = planned[roi[0]:roi[1], roi[0]:roi[1]]
    labels = meta_df.set_index("record_id").loc[ids, "label"].astype(str)
    log["n_images"] = int(len(ids))
    return CleanedData(images, reference, labels, region_table, log, example)


def save_cleaned_data(cleaned, output_dir=config.DATA_PROCESSED):
    """Save the cleaned images and labels in ``data/processed``.

    Parameters
    ----------
    cleaned : CleanedData
        Result of :func:`run_cleaning_pipeline`.
    output_dir : pathlib.Path or str
        Destination folder.

    Returns
    -------
    None
    """
    output_dir = type(config.DATA_PROCESSED)(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / config.PROCESSED_IMAGES_FILE, cleaned.images)
    np.save(output_dir / "reference_roi.npy", cleaned.reference)
    cleaned.labels.rename("label").to_csv(output_dir / config.PROCESSED_LABELS_FILE)
