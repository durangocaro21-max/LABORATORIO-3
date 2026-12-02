# notebooks/

The notebooks **explain the results**; they do not contain the algorithms (those are in `src/`).

| Notebook | Content |
|---|---|
| `exploration/01_exploratory_analysis.ipynb` | Exploration of the raw files (problems found), effect of the cleaning and first look at the features |
| `reporting/02_results_report.ipynb` | Report of the results: it reads `results/tables/` and `results/figures/` and interprets them (cleaning, statistics, separability, classification, gamma index, gantry signal and complexity) |

The notebooks already contain their outputs, so they can be read on GitHub without running them. To run them again: `pip install -r requirements.txt`, then `python -m src.main` (to create the tables and figures) and open the notebook from its own folder (they find the root of the project automatically, also in Google Colab after cloning the repository).

The demonstration of the algorithms is in `examples/algorithms_demo.ipynb`.
