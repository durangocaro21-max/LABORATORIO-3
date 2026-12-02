# tests/

`test_analysis.py` contains 23 unit and integration tests (run them from the root folder with `python -m pytest tests`).

* **Preprocessing:** label normalization (and error for unknown labels), scale unification, impossible values, hot-pixel detection that keeps the noise, interpolation, wide ↔ long ↔ 3D conversions and unwrapping of the angle.
* **Features:** features of a known offset and of a scaled image, high-frequency power of white noise, shape of the feature table.
* **Statistics:** Fisher ratio and AUC of separable vs random features, scatter matrices, selection of Kruskal-Wallis for non-normal data.
* **Algorithms:** the loop and vectorized versions of the gamma index and of the gradient are identical, the gamma index of identical images is zero, total rotation of the gantry signal.
* **Complexity:** empirical order of a known power law and DFT with loops equal to the FFT.
* **Integration:** the complete cleaning pipeline on the project data.

The tests use small examples with known answers, so they run in a few seconds (the integration test takes about 10 s).
