"""Run every baseline under every validation scheme and log to MLflow.

Usage:
    uv run python run_baselines.py                     # all models, all schemes
    uv run python run_baselines.py --models lightgbm --schemes R T
"""

import argparse
import time
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error

from src.data import FEATURE_SETS, load_flights
from src.models import BASELINES, fit_params, make_model
from src.splits import SCHEMES, SEED, get_folds

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", module="sklearn.neural_network")

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run_one(df, model_name, feature_set, scheme):
    cols = FEATURE_SETS[feature_set]
    X = df[cols["cat"] + cols["num"]]
    y = df["tow"].to_numpy(dtype=float)
    folds = get_folds(df, scheme)

    rows, oof = [], np.full(len(df), np.nan)
    with mlflow.start_run(run_name=f"{model_name}|{feature_set}|{scheme}") as run:
        mlflow.log_params(
            {"model": model_name, "feature_set": feature_set, "scheme": scheme,
             "n_folds": len(folds), "seed": SEED,
             "cat_features": ",".join(cols["cat"]), "num_features": ",".join(cols["num"])}
        )
        for k, (tr, te) in enumerate(folds):
            t0 = time.time()
            model = make_model(model_name, cols["cat"], cols["num"])
            model.fit(X.iloc[tr], y[tr], **fit_params(model_name, cols["cat"]))
            pred = model.predict(X.iloc[te])
            oof[te] = pred
            r = {
                "run_id": run.info.run_id, "model": model_name, "feature_set": feature_set,
                "scheme": scheme, "fold": k, "n_train": len(tr), "n_test": len(te),
                "rmse": root_mean_squared_error(y[te], pred),
                "mae": mean_absolute_error(y[te], pred),
                "mape": 100 * mean_absolute_percentage_error(y[te], pred),
                "seconds": time.time() - t0,
            }
            rows.append(r)
            mlflow.log_metrics({f"{m}_fold{k}": r[m] for m in ["rmse", "mae", "mape"]})
            print(f"  {model_name:14s} {feature_set:3s} {scheme:2s} fold {k}: "
                  f"RMSE {r['rmse']:8.0f}  MAE {r['mae']:7.0f}  ({r['seconds']:.0f}s)", flush=True)

        fr = pd.DataFrame(rows)
        summary = {
            "rmse_mean": fr.rmse.mean(), "rmse_std": fr.rmse.std(ddof=1) if len(fr) > 1 else 0.0,
            "mae_mean": fr.mae.mean(), "mape_mean": fr.mape.mean(),
        }
        mlflow.log_metrics(summary)

        # out-of-fold predictions, kept for the statistical tests in the final paper
        (RESULTS / "oof").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"flight_id": df["flight_id"], "pred": oof}).dropna().to_parquet(
            RESULTS / "oof" / f"{model_name}__{feature_set}__{scheme}.parquet", index=False)
    return fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=BASELINES)
    ap.add_argument("--schemes", nargs="+", default=SCHEMES)
    ap.add_argument("--feature-set", default="IAO")
    ap.add_argument("--sample", type=int, default=0, help="debug: use only N rows")
    args = ap.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("tow-baselines")

    df = load_flights()
    if args.sample:
        df = df.sample(args.sample, random_state=SEED).reset_index(drop=True)
    print(f"{len(df):,} flights")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "fold_scores.csv"
    for m in args.models:
        for s in args.schemes:
            fr = run_one(df, m, args.feature_set, s)
            fr.to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
