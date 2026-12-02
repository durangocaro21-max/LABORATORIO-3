# src/

Source code of the pipeline, organized in three logical modules plus two shared files.

| Path | Content |
|---|---|
| `config.py` | Paths, image size, region of interest, class names, seed and file names. Everything that is a "constant" of the project is here. |
| `main.py` | Command-line entry point (`python -m src.main`). Runs the stages `generate`, `preprocess` and `analyze`. |
| `preprocessing/` | Data generation, cleaning and preparation (see its README). |
| `analysis/` | Features, statistics, feature selection, classification and numerical algorithms (see its README). |
| `visualization/` | Plots of the results (see its README). |

**Dependencies between modules:** `visualization` and `analysis` use `config`; `analysis` uses `preprocessing` only for the unwrapping of the gantry angle; `main.py` connects the three modules. All the imports are absolute (`from src.analysis import ...`) and the commands must be run from the root folder of the project.

Every function and class has a docstring (parameters, returns and a short description of the algorithm).
