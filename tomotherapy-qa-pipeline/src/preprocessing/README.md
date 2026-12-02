# src/preprocessing/

Generation, cleaning and preparation of the data.

| File | Main content |
|---|---|
| `synthetic_data.py` | `dose_map`, `make_planned_reference`, `acquire_image`, `generate_image_stack`, `corrupt_and_export` (adds the problems of real files), `generate_gantry_signal`, `save_raw_dataset` |
| `cleaning.py` | One function per cleaning step with Pandas: `remove_duplicate_images`, `unify_scale`, `normalize_labels`, `wide_to_long`, `remove_impossible_values`, `flag_hot_pixels`, `interpolate_missing`, `add_labels_and_reference` (merge), `crop_roi`, `add_difference_variables` (`pd.cut`), `long_to_stack`, and `run_cleaning_pipeline`, which combines them and returns a `CleanedData` object |
| `signal_preparation.py` | `load_gantry_signal` and `unwrap_angle` (removes the 360 → 0 jumps of the gantry angle) |

**Design idea.** Every cleaning function receives a table and returns a new one (the input is not modified), so each step can be tested and explained alone. The threshold for hot pixels is larger than the noise of the images on purpose: the noise of the `noise_error` class is the pattern to be detected and must not be removed as an outlier.

**Pandas techniques used:** `read_csv`, `drop_duplicates`, `merge`, `melt`, `str` methods, `map`, `Categorical`, `groupby` + `transform` (rolling median and interpolation), `pd.cut`, `groupby` + `agg`, `unstack`.
