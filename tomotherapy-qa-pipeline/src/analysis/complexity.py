"""Computing-time measurements and complexity analysis of the algorithms of the project.

Tools seen in the course: ``time``/``timeit`` and ``cProfile`` for code profiling, and the
comparison between a conventional algorithm (nested loops) and a divide-and-conquer or
vectorized one. The empirical order of growth is estimated from the slope of the log-log plot.
"""
import cProfile
import io
import pstats
import timeit

import numpy as np
import pandas as pd
from scipy.fft import fft

from src.analysis.dose_comparison import DoseMapAnalyzer
from src.analysis.gantry import GantrySignalAnalyzer


def time_function(func, *args, repeat=3, number=1):
    """Measure the execution time of a function with ``timeit``.

    Parameters
    ----------
    func : callable
        Function to measure.
    *args
        Arguments passed to ``func``.
    repeat : int
        Number of repetitions; the best (shortest) time is returned to reduce noise.
    number : int
        Number of calls in every repetition.

    Returns
    -------
    float
        Time of one call in seconds.
    """
    times = timeit.repeat(lambda: func(*args), repeat=repeat, number=number)
    return min(times) / number


def profile_function(func, *args, top=8):
    """Profile a function with ``cProfile`` and return the main lines of the report.

    Parameters
    ----------
    func : callable
        Function to profile.
    *args
        Arguments passed to ``func``.
    top : int
        Number of lines of the report.

    Returns
    -------
    str
        Text of the profile sorted by cumulative time.
    """
    profiler = cProfile.Profile()
    profiler.enable()
    func(*args)
    profiler.disable()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(top)
    return stream.getvalue()


def empirical_order(sizes, times):
    """Estimate the order of growth ``k`` of ``time ~ size^k`` from a log-log linear fit.

    Parameters
    ----------
    sizes : array-like
        Input sizes ``n``.
    times : array-like
        Measured times.

    Returns
    -------
    float
        Slope of the fit (about 1 for ``O(n)``, about 2 for ``O(n^2)``).
    """
    slope, _ = np.polyfit(np.log(np.asarray(sizes, dtype=float)), np.log(np.asarray(times, dtype=float)), 1)
    return float(slope)


def dft_loops(x):
    """Discrete Fourier transform with two nested loops (``O(N^2)``).

    Parameters
    ----------
    x : array-like
        Real signal of ``N`` samples.

    Returns
    -------
    numpy.ndarray
        Complex spectrum of ``N`` points.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    out = np.zeros(N, dtype=complex)
    for k in range(N):
        for n in range(N):
            out[k] += x[n] * (np.cos(2 * np.pi * k * n / N) - 1j * np.sin(2 * np.pi * k * n / N))
    return out


def dft_fft(x):
    """Discrete Fourier transform with the Fast Fourier Transform, a divide-and-conquer algorithm (``O(N log N)``).

    Parameters
    ----------
    x : array-like
        Real signal.

    Returns
    -------
    numpy.ndarray
        Complex spectrum.
    """
    return fft(np.asarray(x, dtype=float))


def _gamma_case(size, vectorized):
    """Time one gamma-index calculation on a synthetic image of ``size`` x ``size`` pixels.

    Parameters
    ----------
    size : int
        Image size.
    vectorized : bool
        Use the vectorized implementation (True) or the loops (False).

    Returns
    -------
    float
        Time in seconds.
    """
    rng = np.random.default_rng(0)
    x = np.linspace(-1, 1, size)
    planned = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) * 3)
    analyzer = DoseMapAnalyzer(planned, planned + rng.normal(0, 0.01, planned.shape))
    method = analyzer.gamma_index_vectorized if vectorized else analyzer.gamma_index_loops
    return time_function(method, repeat=2)


def _derivative_case(n, vectorized):
    """Time the angular velocity and the total rotation of a signal with ``n`` samples.

    Parameters
    ----------
    n : int
        Number of samples.
    vectorized : bool
        Use the vectorized implementation (True) or the loops (False).

    Returns
    -------
    float
        Time in seconds.
    """
    t = np.arange(n) * 0.1
    angle = (12.0 * t) % 360
    analyzer = GantrySignalAnalyzer(t, angle, 12.0)
    method = analyzer.total_rotation_vectorized if vectorized else analyzer.total_rotation_loops
    return time_function(method, repeat=2)


def run_default_benchmarks():
    """Compare the loop and vectorized/divide-and-conquer versions of the main algorithms.

    Three problems are timed for several input sizes: the gamma index (loops vs vectorized),
    the angular velocity + integral of the gantry signal (loops vs vectorized) and the discrete
    Fourier transform (nested loops vs FFT).

    Returns
    -------
    timings : pandas.DataFrame
        Columns ``algorithm``, ``implementation``, ``size`` and ``time_s``.
    orders : pandas.DataFrame
        Estimated order of growth (log-log slope) of every implementation.
    """
    rows = []
    for size in [16, 24, 32, 48]:
        for name, vec in [("loops", False), ("vectorized", True)]:
            rows.append(("gamma index (image side)", name, size, _gamma_case(size, vec)))
    for n in [1000, 4000, 16000, 64000]:
        for name, vec in [("loops", False), ("vectorized", True)]:
            rows.append(("gantry derivative + integral (samples)", name, n, _derivative_case(n, vec)))
    rng = np.random.default_rng(0)
    for n in [128, 256, 512, 1024]:
        x = rng.random(n)
        rows.append(("DFT (samples)", "nested loops", n, time_function(dft_loops, x, repeat=2)))
        rows.append(("DFT (samples)", "FFT", n, time_function(dft_fft, x, repeat=5, number=20)))
    timings = pd.DataFrame(rows, columns=["algorithm", "implementation", "size", "time_s"])
    orders = (timings.groupby(["algorithm", "implementation"])
              .apply(lambda g: empirical_order(g["size"], g["time_s"]), include_groups=False)
              .rename("empirical_order").reset_index())
    return timings, orders
