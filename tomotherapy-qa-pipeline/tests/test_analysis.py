"""Unit and integration tests of the pipeline.

Run them from the root folder of the project with ``pytest`` (or ``python -m pytest tests``).
The tests use small synthetic examples with known answers, so they run in a few seconds.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.analysis import complexity, statistics
from src.analysis.dose_comparison import DoseMapAnalyzer
from src.analysis.features import FeatureTable, FrequencyFeatures, SpatialFeatures
from src.analysis.gantry import GantrySignalAnalyzer
from src.preprocessing import cleaning
from src.preprocessing.signal_preparation import unwrap_angle


def _small_reference(n=20):
    """Smooth reference image used by several tests."""
    x = np.linspace(-1, 1, n)
    return np.exp(-3 * (x[None, :] ** 2 + x[:, None] ** 2))


# ----------------------------------------------------------------- preprocessing
def test_normalize_labels_unifies_spelling():
    """Test: normalize labels unifies spelling."""
    meta = pd.DataFrame({"record_id": [1, 2, 3], "label": [" NORMAL", "Noise_Error", "shift error"]})
    out = cleaning.normalize_labels(meta)
    assert list(out["label"].astype(str)) == ["normal", "noise_error", "shift_error"]


def test_normalize_labels_rejects_unknown_class():
    """Test: normalize labels rejects unknown class."""
    meta = pd.DataFrame({"record_id": [1], "label": ["something_else"]})
    try:
        cleaning.normalize_labels(meta)
    except ValueError:
        return
    raise AssertionError("ValueError was expected")


def test_unify_scale_divides_percent_files():
    """Test: unify scale divides percent files."""
    df = pd.DataFrame({"record_id": [1, 2], "p_00_00": [50.0, 0.5], "p_00_01": [100.0, 1.0]})
    meta = pd.DataFrame({"record_id": [1, 2], "scale": ["percent", "fraction"]})
    out = cleaning.unify_scale(df, meta)
    assert np.allclose(out[["p_00_00", "p_00_01"]].values, [[0.5, 1.0], [0.5, 1.0]])


def test_remove_impossible_values_only_below_threshold():
    """Test: remove impossible values only below threshold."""
    long = pd.DataFrame({"record_id": 1, "row": 0, "col": range(4), "dose": [-0.5, -0.05, 0.3, 1.0]})
    out, n = cleaning.remove_impossible_values(long, threshold=-0.2)
    assert n == 1 and out["dose"].isna().sum() == 1 and out["dose"].iloc[1] == -0.05


def test_hot_pixel_detection_keeps_the_noise():
    """Test: hot pixel detection keeps the noise."""
    rng = np.random.default_rng(0)
    dose = 0.5 + rng.normal(0, 0.02, 40)          # noisy but smooth row
    dose[20] = 3.0                                # one hot pixel
    long = pd.DataFrame({"record_id": 1, "row": 0, "col": range(40), "dose": dose})
    out, n_hot = cleaning.flag_hot_pixels(long, threshold=0.25)
    assert n_hot == 1 and np.isnan(out["dose"].iloc[20])


def test_interpolation_fills_missing_pixels():
    """Test: interpolation fills missing pixels."""
    long = pd.DataFrame({"record_id": 1, "row": 0, "col": range(5), "dose": [0.0, 1.0, np.nan, 3.0, 4.0]})
    out = cleaning.interpolate_missing(long)
    assert out["dose"].isna().sum() == 0 and out["dose"].iloc[2] == 2.0 and out["bad"].sum() == 1


def test_wide_long_stack_round_trip():
    """Test: wide long stack round trip."""
    rng = np.random.default_rng(1)
    stack = rng.random((3, 6, 6))
    names = [f"p_{r:02d}_{c:02d}" for r in range(6) for c in range(6)]
    wide = pd.DataFrame(stack.reshape(3, -1), columns=names)
    wide.insert(0, "record_id", [10, 11, 12])
    images, ids = cleaning.long_to_stack(cleaning.wide_to_long(wide), roi=(0, 6))
    assert images.shape == (3, 6, 6) and np.allclose(images, stack) and list(ids) == [10, 11, 12]


def test_unwrap_angle_removes_jumps():
    """Test: unwrap angle removes jumps."""
    angle = np.array([350.0, 355.0, 0.0, 5.0, 10.0])
    assert np.allclose(unwrap_angle(angle), [350, 355, 360, 365, 370])


# ---------------------------------------------------------------------- features
def test_spatial_features_of_a_constant_offset():
    """Test: spatial features of a constant offset."""
    ref = _small_reference()
    feats = SpatialFeatures(ref + 0.1, ref).extract()
    assert np.isclose(feats["s_rms"], 0.1) and np.isclose(feats["s_mad"], 0.1)
    assert np.isclose(feats["s_energy"], 0.0, atol=1e-12)        # a constant has no variation


def test_gain_deviation_detects_a_scaled_image():
    """Test: gain deviation detects a scaled image."""
    ref = _small_reference()
    assert np.isclose(SpatialFeatures(1.03 * ref, ref).extract()["s_gain_dev"], 0.03)


def test_white_noise_has_more_high_frequency_power_than_a_smooth_error():
    """Test: white noise has more high frequency power than a smooth error."""
    ref = _small_reference(40)
    rng = np.random.default_rng(2)
    noisy = FrequencyFeatures(ref + rng.normal(0, 0.02, ref.shape), ref).extract()
    smooth = FrequencyFeatures(1.03 * ref, ref).extract()
    assert noisy["f_high"] > smooth["f_high"] and noisy["f_entropy"] > smooth["f_entropy"]


def test_feature_table_has_one_row_per_image():
    """Test: feature table has one row per image."""
    ref = _small_reference(16)
    images = np.stack([ref, ref + 0.01, ref * 1.02])
    labels = pd.Series(["normal", "noise_error", "output_error"], index=[5, 6, 7])
    table = FeatureTable(images, ref, labels).build()
    assert table.shape[0] == 3 and list(table.index) == [5, 6, 7] and "label" in table.columns


# -------------------------------------------------------------------- statistics
def _toy_features():
    """Toy feature table with a separable and a random feature."""
    rng = np.random.default_rng(3)
    label = np.repeat(["a", "b", "c"], 30)
    return pd.DataFrame({"separable": np.repeat([0.0, 5.0, 10.0], 30) + rng.normal(0, 0.5, 90),
                         "random": rng.normal(0, 1, 90), "label": label})


def test_fdr_is_larger_for_a_separable_feature():
    """Test: fdr is larger for a separable feature."""
    f = _toy_features()
    fdr = statistics.fdr_per_feature(f, ["separable", "random"])
    assert fdr["separable"] > 10 * fdr["random"]


def test_scatter_matrices_shape_and_symmetry():
    """Test: scatter matrices shape and symmetry."""
    f = _toy_features()
    W, B = statistics.scatter_matrices(f[["separable", "random"]], f["label"])
    assert W.shape == B.shape == (2, 2) and np.allclose(W, W.T) and np.allclose(B, B.T)


def test_auc_is_one_for_a_perfect_feature_and_half_for_random():
    """Test: auc is one for a perfect feature and half for random."""
    f = _toy_features()
    auc = statistics.auc_one_vs_rest(f, ["separable", "random"], ["a", "b", "c"])
    assert auc.loc["separable", "a"] > 0.99 and auc.loc["random", "a"] < 0.7


def test_hypothesis_test_selection_uses_kruskal_when_not_normal():
    """Test: hypothesis test selection uses kruskal when not normal."""
    rng = np.random.default_rng(4)
    f = pd.DataFrame({"skewed": np.concatenate([rng.exponential(1, 30), rng.exponential(3, 30)]),
                      "label": np.repeat(["a", "b"], 30)})
    table = statistics.normality_based_tests(f, ["skewed"], ["a", "b"])
    assert table.loc[0, "test"] == "Kruskal-Wallis"


# --------------------------------------------------------------- algorithms (Lab 1)
def test_gamma_loops_and_vectorized_are_identical():
    """Test: gamma loops and vectorized are identical."""
    ref = _small_reference(14)
    rng = np.random.default_rng(5)
    analyzer = DoseMapAnalyzer(ref, ref + rng.normal(0, 0.02, ref.shape), pixel_mm=3.0)
    g1, p1 = analyzer.gamma_index_loops()
    g2, p2 = analyzer.gamma_index_vectorized()
    assert np.allclose(g1, g2, equal_nan=True) and np.isclose(p1, p2)


def test_gamma_of_identical_images_is_zero():
    """Test: gamma of identical images is zero."""
    ref = _small_reference(14)
    gamma, rate = DoseMapAnalyzer(ref, ref).gamma_index_vectorized()
    assert np.nanmax(gamma) == 0 and rate == 100.0


def test_gradient_loops_and_vectorized_are_identical():
    """Test: gradient loops and vectorized are identical."""
    ref = _small_reference(14)
    a = DoseMapAnalyzer(ref, ref)
    assert np.allclose(a.gradient_loops()[2], a.gradient_vectorized()[2])


def test_gantry_total_rotation_of_three_turns():
    """Test: gantry total rotation of three turns."""
    t = np.arange(0, 90, 0.5)
    analyzer = GantrySignalAnalyzer(t, (12.0 * t) % 360, nominal_speed=12.0)
    assert np.isclose(analyzer.total_rotation_loops(), 12.0 * t[-1], rtol=1e-6)
    assert np.isclose(analyzer.total_rotation_loops(), analyzer.total_rotation_vectorized(), rtol=1e-6)
    assert analyzer.out_of_tolerance() == []


# -------------------------------------------------------------------- complexity
def test_empirical_order_of_a_power_law():
    """Test: empirical order of a power law."""
    sizes = np.array([10, 100, 1000, 10000])
    assert np.isclose(complexity.empirical_order(sizes, 1e-6 * sizes ** 2), 2.0)


def test_dft_loops_matches_fft():
    """Test: dft loops matches fft."""
    x = np.random.default_rng(6).random(64)
    assert np.allclose(complexity.dft_loops(x), complexity.dft_fft(x))


# ------------------------------------------------------------------- integration
def test_cleaning_pipeline_on_the_project_data():
    """Test: cleaning pipeline on the project data."""
    if not (config.DATA_RAW / config.RAW_IMAGES_FILE).exists():
        return                                    # raw data not generated yet
    cleaned = cleaning.run_cleaning_pipeline()
    n_roi = config.ROI[1] - config.ROI[0]
    assert cleaned.images.shape == (120, n_roi, n_roi)
    assert not np.isnan(cleaned.images).any()
    assert set(cleaned.labels.unique()) == set(config.CLASSES)
    assert cleaned.log["raw"]["duplicated_record_id"] == 6
