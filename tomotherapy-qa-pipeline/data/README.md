# data/

All the data of the project are **synthetic**: the real ArcCHECK/TomoTherapy measurements of the thesis are not available yet. They were generated with `src/preprocessing/synthetic_data.py` (fixed seed = 21), so they can be created again exactly with `python -m src.main --stage generate --regenerate`.

## `raw/` (as exported, with problems)

| File | Content | Format |
|---|---|---|
| `dose_images_raw.csv` | 126 rows (120 images + 6 duplicated) × 4097 columns. One row per image: `record_id` and one column per pixel (`p_RR_CC`, row and column, 64 × 64 pixels). Relative dose (1 = maximum of the planned dose) | wide table |
| `dose_images_metadata.csv` | `record_id`, `label` (class written in several ways) and `scale` (`fraction` or `percent`) | table, 120 rows |
| `planned_reference.csv` | Planned (TPS-like) reference image, 64 × 64 values without header | matrix |
| `gantry_signal_raw.csv` | `time_s` and `gantry_angle_deg` (wrapped between 0 and 360) of a helical delivery of 3 rotations at 12 deg/s (270 samples) | table |

Problems intentionally included in the raw images: dead pixels (empty values, about 0.5 %), hot pixels (values between 1.5 and 3), impossible negative values (−0.5), 8 files exported in percent (values multiplied by 100), 6 duplicated images, shuffled rows and 12 spellings of the 4 labels.

Classes: `normal`, `noise_error`, `shift_error` and `output_error` (30 images each).

## `processed/` (output of the preprocessing and analysis)

| File | Content |
|---|---|
| `dose_images_clean_roi.npy` | NumPy array `(120, 52, 52)` with the cleaned images of the region of interest (rows/columns 6-57) |
| `reference_roi.npy` | Planned reference image of the ROI, `(52, 52)` |
| `labels.csv` | `record_id` and clean class of every image |
| `features.csv` | 13 features (8 spatial `s_*` and 5 frequency `f_*`) and the label of every image |

The files of `processed/` are created by `python -m src.main` and can be deleted and regenerated at any time.
