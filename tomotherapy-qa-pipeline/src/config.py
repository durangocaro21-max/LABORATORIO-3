"""Global paths and constants shared by all the modules of the project.

Keeping them in a single file avoids "magic numbers" spread over the code and makes it
easy to change, for example, the size of the images or the region of interest (ROI).
"""
from pathlib import Path

# ---- paths (relative to the root of the project, so the code works on any computer) ----
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_FIGURES = PROJECT_ROOT / "results" / "figures"
RESULTS_TABLES = PROJECT_ROOT / "results" / "tables"

# ---- images ----
IMAGE_SIZE = 64            # images of 64 x 64 pixels
FOV_CM = 10.5              # half field of view in cm (21 cm in total, like the ArcCHECK diameter)
ROI = (6, 58)              # region of interest: rows/columns 6..57 (52 x 52 pixels)

# ---- classes ----
CLASSES = ["normal", "noise_error", "shift_error", "output_error"]
N_PER_CLASS = 30

# ---- reproducibility ----
RANDOM_SEED = 21

# ---- file names ----
RAW_IMAGES_FILE = "dose_images_raw.csv"
RAW_METADATA_FILE = "dose_images_metadata.csv"
RAW_REFERENCE_FILE = "planned_reference.csv"
RAW_GANTRY_FILE = "gantry_signal_raw.csv"
PROCESSED_IMAGES_FILE = "dose_images_clean_roi.npy"
PROCESSED_LABELS_FILE = "labels.csv"
PROCESSED_FEATURES_FILE = "features.csv"
