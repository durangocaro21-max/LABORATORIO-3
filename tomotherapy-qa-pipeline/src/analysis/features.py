"""Feature extraction from the dose images (object-oriented design).

All the features are calculated mainly from the **difference** between the measured and the
planned image. Two domains are used: spatial (intensity statistics and edges) and frequency
(2D power spectrum).
"""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


class ImageFeatures:
    """Base class: stores one measured image, the reference (planned) image and their difference.

    Parameters
    ----------
    image : array-like
        Measured image.
    reference : array-like
        Planned reference image (same shape as ``image``).
    """

    def __init__(self, image, reference):
        """Store the images and calculate their difference."""
        self.image = np.asarray(image, dtype=float)
        self.reference = np.asarray(reference, dtype=float)
        self.diff = self.image - self.reference

    def extract(self):
        """Calculate the features of the image (implemented by the child classes).

        Returns
        -------
        dict
            Name and value of every feature.
        """
        raise NotImplementedError


class SpatialFeatures(ImageFeatures):
    """Spatial-domain features: intensity statistics of the difference image and edges."""

    def extract(self):
        """Calculate the spatial features.

        Returns
        -------
        dict
            ``s_gain_dev`` (deviation of the total dose), ``s_rms``, ``s_mad`` (mean absolute
            difference), ``s_energy``, ``s_skew``, ``s_kurt``, ``s_edge`` (mean gradient
            magnitude of the measured image) and ``s_edge_corr`` (correlation between the
            absolute difference and the gradient of the plan).
        """
        d = self.diff
        gy, gx = np.gradient(self.image)
        gy_ref, gx_ref = np.gradient(self.reference)
        grad_ref = np.hypot(gx_ref, gy_ref)
        return {
            "s_gain_dev": abs(self.image.sum() / self.reference.sum() - 1),
            "s_rms": np.sqrt(np.mean(d ** 2)),
            "s_mad": np.mean(np.abs(d)),
            "s_energy": np.sum((d - d.mean()) ** 2),
            "s_skew": skew(d.ravel()),
            "s_kurt": kurtosis(d.ravel()),
            "s_edge": np.hypot(gx, gy).mean(),
            "s_edge_corr": np.corrcoef(np.abs(d).ravel(), grad_ref.ravel())[0, 1],
        }


class FrequencyFeatures(ImageFeatures):
    """Frequency-domain features: 2D power spectrum of the difference image."""

    def extract(self):
        """Calculate the frequency features (Hann window to reduce spectral leakage).

        Returns
        -------
        dict
            ``f_low``, ``f_mid`` and ``f_high`` (fraction of the power below 0.08, between
            0.08 and 0.25 and above 0.25 cycles/pixel), ``f_centroid`` and ``f_entropy``.
        """
        n = self.diff.shape[0]
        d = self.diff - self.diff.mean()
        window = np.outer(np.hanning(n), np.hanning(n))
        power = np.abs(np.fft.fftshift(np.fft.fft2(d * window))) ** 2
        f = np.fft.fftshift(np.fft.fftfreq(n))
        radius = np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
        total = power.sum()
        p = power / total
        return {
            "f_low": power[radius < 0.08].sum() / total,
            "f_mid": power[(radius >= 0.08) & (radius < 0.25)].sum() / total,
            "f_high": power[radius >= 0.25].sum() / total,
            "f_centroid": np.sum(radius * p),
            "f_entropy": -np.sum(p[p > 0] * np.log2(p[p > 0])),
        }


class FeatureTable:
    """Apply the feature extractors to every image and build a DataFrame.

    Parameters
    ----------
    images : numpy.ndarray
        Array of shape ``(n_images, rows, cols)``.
    reference : numpy.ndarray
        Planned reference image.
    labels : pandas.Series
        Class of each image (the index is kept in the output table).
    """

    def __init__(self, images, reference, labels):
        """Store the images, the reference and the labels."""
        self.images = images
        self.reference = reference
        self.labels = labels

    def build(self):
        """Extract the spatial and frequency features of all the images.

        Returns
        -------
        pandas.DataFrame
            One row per image, one column per feature and the column ``label``.
        """
        rows = []
        for img in self.images:
            feats = {}
            feats.update(SpatialFeatures(img, self.reference).extract())
            feats.update(FrequencyFeatures(img, self.reference).extract())
            rows.append(feats)
        table = pd.DataFrame(rows, index=self.labels.index)
        table["label"] = self.labels.values
        return table


def split_feature_columns(features):
    """Separate the feature names by domain.

    Parameters
    ----------
    features : pandas.DataFrame
        Table returned by :meth:`FeatureTable.build`.

    Returns
    -------
    feature_cols, spatial_cols, frequency_cols : list of str
        All the features, the spatial ones (``s_``) and the frequency ones (``f_``).
    """
    feature_cols = [c for c in features.columns if c != "label"]
    spatial_cols = [c for c in feature_cols if c.startswith("s_")]
    frequency_cols = [c for c in feature_cols if c.startswith("f_")]
    return feature_cols, spatial_cols, frequency_cols
