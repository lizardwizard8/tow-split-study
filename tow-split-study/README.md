# Does random splitting overstate take-off weight prediction accuracy?

Code for the AIE683 (Machine Learning, Hacettepe University) term project of
Doğukan Günal. The study re-evaluates take-off weight (TOW) prediction on the
EUROCONTROL PRC 2024 Data Challenge dataset under four validation schemes:

| Code | Scheme | What the test fold contains |
|---|---|---|
| R  | random 5-fold (like the challenge) | flights from the same airlines, routes and days as training |
| AL | GroupKFold by airline | airlines never seen in training |
| RT | GroupKFold by route (unordered airport pair) | routes never seen in training |
| T  | temporal hold-out | October to December, trained on January to September |

## Data

Dataset for the EUROCONTROL PRC 2024 Data Challenge, 4TU.ResearchData,
DOI [10.4121/8cb8484b-dbe7-4750-8b87-a5b1dbc621b4](https://doi.org/10.4121/8cb8484b-dbe7-4750-8b87-a5b1dbc621b4), license CC BY 4.0.

Download only `flight_list.csv` (about 100 MB, 527,162 flights, all with TOW) and
put it in `data/`. The daily trajectory Parquet files are not needed for the
baselines. The data file is not stored in this repository.

## Setup and run

```bash
uv sync                                  # exact versions from uv.lock
uv run python eda.py                     # dataset checks -> results/eda.json
uv run python run_baselines.py           # 5 baselines x 4 schemes, logged to MLflow
uv run python run_baselines.py --models lightgbm --feature-set AO   # identifier-free LightGBM
uv run python analyze.py                 # tables, tests and figure -> results/
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
```

The full run takes about 25 minutes on a 2-core laptop CPU. Every fit uses
seed 42. All preprocessing (encoders, imputers, splines, scalers) is inside a
scikit-learn `Pipeline` and is fitted on the training fold only.

## Files

| Path | Content |
|---|---|
| `src/data.py` | loading, row-wise features, feature groups, OpenAP MTOW/OEW lookup |
| `src/splits.py` | the four validation schemes (same folds for every model) |
| `src/models.py` | baseline pipelines |
| `run_baselines.py` | training loop with MLflow logging |
| `analyze.py` | summary tables, statistical tests, figure |
| `results/fold_scores.csv` | every fold score with its MLflow run ID |
| `results/summary.csv` | mean scores per model and scheme with run IDs |
| `mlflow.db` | MLflow tracking database |

Every number in the report's result tables can be traced to a run ID in
`results/summary.csv` and in `mlflow.db`.
