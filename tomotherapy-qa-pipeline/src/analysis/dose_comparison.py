"""Comparison between planned and measured dose images (Lab 1 part of the project).

Every algorithm is implemented twice: with explicit ``for`` loops (easy to read) and with
vectorization (fast). Both give the same result, and their computing times are compared in
:mod:`src.analysis.complexity`.
"""
import numpy as np


class DoseMapAnalyzer:
    """Store a planned/measured dose image pair and compute simple QA metrics.

    Parameters
    ----------
    planned : array-like
        Planned (reference) dose image.
    measured : array-like
        Measured dose image (same shape).
    pixel_mm : float
        Size of one pixel in millimetres (needed for the distance-to-agreement of the gamma index).
    label : str
        Name of the image pair.
    """

    def __init__(self, planned, measured, pixel_mm=3.28, label="image"):
        """Store the image pair (see the class docstring for the parameters)."""
        self.planned = np.asarray(planned, dtype=float)
        self.measured = np.asarray(measured, dtype=float)
        if self.planned.shape != self.measured.shape:
            raise ValueError("planned and measured images must have the same shape")
        self.pixel_mm = pixel_mm
        self.label = label

    def difference(self):
        """Return the difference ``measured - planned``.

        Returns
        -------
        numpy.ndarray
            Difference image.
        """
        return self.measured - self.planned

    def gradient_loops(self):
        """Central-difference gradient of the planned image with ``for`` loops.

        The formula is ``df/dx ~ (f[x+1] - f[x-1]) / 2``. The border pixels are left at zero.

        Returns
        -------
        gx, gy, magnitude : numpy.ndarray
            Gradient along columns, along rows and its magnitude.
        """
        rows, cols = self.planned.shape
        gx = np.zeros_like(self.planned)
        gy = np.zeros_like(self.planned)
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                gx[i, j] = (self.planned[i, j + 1] - self.planned[i, j - 1]) / 2
                gy[i, j] = (self.planned[i + 1, j] - self.planned[i - 1, j]) / 2
        return gx, gy, np.sqrt(gx ** 2 + gy ** 2)

    def gradient_vectorized(self):
        """Central-difference gradient of the planned image with array slicing (no loops).

        Returns
        -------
        gx, gy, magnitude : numpy.ndarray
            Same result as :meth:`gradient_loops`.
        """
        gx = np.zeros_like(self.planned)
        gy = np.zeros_like(self.planned)
        gx[1:-1, 1:-1] = (self.planned[1:-1, 2:] - self.planned[1:-1, :-2]) / 2
        gy[1:-1, 1:-1] = (self.planned[2:, 1:-1] - self.planned[:-2, 1:-1]) / 2
        return gx, gy, np.sqrt(gx ** 2 + gy ** 2)

    def gamma_index_loops(self, dose_crit_pct=3.0, dist_crit_mm=3.0, dose_thresh_pct=10.0, search=3):
        """Simplified gamma index with nested loops (local search window).

        For every pixel above the dose threshold, the neighbourhood of the planned image
        (``search`` pixels in each direction) is searched for the best combination of dose
        difference and distance: ``gamma = sqrt((dD/dD_crit)^2 + (d/d_crit)^2)``. The
        complexity is ``O(N * (2*search+1)^2)`` for an image with ``N`` pixels.

        Parameters
        ----------
        dose_crit_pct : float
            Dose-difference criterion in percent of the maximum planned dose.
        dist_crit_mm : float
            Distance-to-agreement criterion in mm.
        dose_thresh_pct : float
            Pixels below this percent of the maximum planned dose are not evaluated.
        search : int
            Half size (in pixels) of the search window.

        Returns
        -------
        gamma : numpy.ndarray
            Gamma image (NaN where the pixel is not evaluated).
        pass_rate : float
            Percentage of evaluated pixels with ``gamma <= 1``.
        """
        rows, cols = self.planned.shape
        dose_norm = self.planned.max()
        gamma = np.full(self.planned.shape, np.nan)
        for i in range(rows):
            for j in range(cols):
                if self.planned[i, j] < (dose_thresh_pct / 100.0) * dose_norm:
                    continue
                best = None
                for di in range(-search, search + 1):
                    for dj in range(-search, search + 1):
                        ii, jj = i + di, j + dj
                        if 0 <= ii < rows and 0 <= jj < cols:
                            dist_mm = ((di ** 2 + dj ** 2) ** 0.5) * self.pixel_mm
                            dose_diff_pct = 100.0 * abs(self.planned[ii, jj] - self.measured[i, j]) / dose_norm
                            g = ((dose_diff_pct / dose_crit_pct) ** 2 + (dist_mm / dist_crit_mm) ** 2) ** 0.5
                            if best is None or g < best:
                                best = g
                gamma[i, j] = best
        valid = gamma[~np.isnan(gamma)]
        pass_rate = 100.0 * np.mean(valid <= 1.0) if len(valid) else float("nan")
        return gamma, pass_rate

    def gamma_index_vectorized(self, dose_crit_pct=3.0, dist_crit_mm=3.0, dose_thresh_pct=10.0, search=3):
        """Gamma index with the same definition as :meth:`gamma_index_loops` but vectorized.

        Only the ``(2*search+1)^2`` offsets of the window are looped; every offset is applied
        to the whole image at once with array slicing.

        Parameters
        ----------
        dose_crit_pct, dist_crit_mm, dose_thresh_pct, search
            See :meth:`gamma_index_loops`.

        Returns
        -------
        gamma : numpy.ndarray
            Gamma image (NaN where the pixel is not evaluated).
        pass_rate : float
            Percentage of evaluated pixels with ``gamma <= 1``.
        """
        rows, cols = self.planned.shape
        dose_norm = self.planned.max()
        padded = np.pad(self.planned, search, constant_values=np.nan)
        best = np.full(self.planned.shape, np.inf)
        for di in range(-search, search + 1):
            for dj in range(-search, search + 1):
                shifted = padded[search + di:search + di + rows, search + dj:search + dj + cols]
                dist_mm = np.hypot(di, dj) * self.pixel_mm
                dose_diff_pct = 100.0 * np.abs(shifted - self.measured) / dose_norm
                g = np.sqrt((dose_diff_pct / dose_crit_pct) ** 2 + (dist_mm / dist_crit_mm) ** 2)
                best = np.fmin(best, g)               # fmin ignores the NaN of the padding
        evaluated = self.planned >= (dose_thresh_pct / 100.0) * dose_norm
        gamma = np.where(evaluated, best, np.nan)
        valid = gamma[~np.isnan(gamma)]
        pass_rate = 100.0 * np.mean(valid <= 1.0) if len(valid) else float("nan")
        return gamma, pass_rate

    def profile(self, row=None):
        """Return the planned and measured dose along one row of pixels.

        Parameters
        ----------
        row : int, optional
            Row index (default: the central row).

        Returns
        -------
        planned_row, measured_row : numpy.ndarray
            Dose profiles.
        """
        row = self.planned.shape[0] // 2 if row is None else row
        return self.planned[row, :], self.measured[row, :]

    def summary(self):
        """Summarize the pair of images.

        Returns
        -------
        dict
            Label, mean absolute difference and maximum of both images.
        """
        return {"label": self.label,
                "mean_abs_diff": float(np.mean(np.abs(self.difference()))),
                "max_planned": float(self.planned.max()),
                "max_measured": float(self.measured.max())}
