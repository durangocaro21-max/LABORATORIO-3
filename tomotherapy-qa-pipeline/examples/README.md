# examples/

`algorithms_demo.ipynb` is the **example code** of the project: it shows, with small examples, the main aspects of all the implemented algorithms:

1. synthetic data generation, 2. cleaning with Pandas step by step, 3. spatial and frequency features, 4. statistics (Shapiro-Wilk, Kruskal-Wallis, pairwise tests, Fisher ratio, AUC, redundancy), 5. feature selection with ReliefF and mRMR (optional libraries), 6. classification and separability, 7. gamma index with loops and vectorized, 8. derivative and integral of the gantry angle, 9. computational complexity and profiling (DFT with loops vs FFT, `cProfile`, empirical order of growth).

It needs the data of `data/processed/` (created with `python -m src.main`). The notebook already contains its outputs.
