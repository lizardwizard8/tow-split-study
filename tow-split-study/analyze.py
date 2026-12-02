"""Build the result tables and figure for the progress report from
results/fold_scores.csv and the out-of-fold predictions."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.data import load_flights
from src.splits import SEED, get_folds

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SCHEME_NAMES = {"R": "Random", "AL": "Unseen airline", "RT": "Unseen route", "T": "Later months"}
MODEL_NAMES = {"type_median": "Type median", "ridge": "Ridge (splines)", "random_forest": "Random forest",
               "mlp": "MLP", "lightgbm": "LightGBM"}

fs = pd.read_csv(RES / "fold_scores.csv")
# keep only the latest run of each (model, feature set, scheme)
last = fs.groupby(["model", "feature_set", "scheme"]).run_id.last().reset_index()
fs = fs.merge(last, on=["model", "feature_set", "scheme", "run_id"])

# skill over the type-median baseline on the very same test flights
tm = fs[fs.model == "type_median"][["scheme", "fold", "rmse"]].rename(columns={"rmse": "rmse_tm"})
fs = fs.merge(tm, on=["scheme", "fold"])
fs["skill"] = 1 - fs.rmse / fs.rmse_tm

summ = (fs.groupby(["model", "feature_set", "scheme"])
          .agg(run_id=("run_id", "first"), rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
               mae=("mae", "mean"), mape=("mape", "mean"), skill=("skill", "mean"))
          .reset_index())
r = summ[summ.scheme == "R"].set_index(["model", "feature_set"]).rmse
summ["gap_kg"] = summ.rmse - summ.set_index(["model", "feature_set"]).index.map(r)
summ["ratio_to_R"] = summ.rmse / summ.set_index(["model", "feature_set"]).index.map(r)
summ.to_csv(RES / "summary.csv", index=False)

# ---- RMSE without flights whose aircraft type never appears in training ----
df = load_flights()
y = df.tow.to_numpy(float)
seen_rows = []
for model in ["lightgbm", "random_forest"]:
    for scheme in ["AL", "RT", "T"]:
        oof = pd.read_parquet(RES / "oof" / f"{model}__IAO__{scheme}.parquet")
        pred = pd.Series(oof.pred.values, index=oof.flight_id).reindex(df.flight_id).to_numpy()
        per_fold = []
        n_unseen = 0
        for tr, te in get_folds(df, scheme):
            seen = df.aircraft_type.iloc[te].isin(set(df.aircraft_type.iloc[tr])).to_numpy()
            n_unseen += int((~seen).sum())
            e = y[te][seen] - pred[te][seen]
            per_fold.append(np.sqrt(np.mean(e ** 2)))
        seen_rows.append({"model": model, "scheme": scheme, "rmse_seen_types": np.mean(per_fold),
                          "n_unseen_type_flights": n_unseen})
seen_df = pd.DataFrame(seen_rows)
seen_df.to_csv(RES / "seen_type_rmse.csv", index=False)

# ---- statistical comparison: LightGBM vs random forest ----
tests = []
for scheme in ["R", "AL", "RT"]:
    a = fs[(fs.model == "lightgbm") & (fs.feature_set == "IAO") & (fs.scheme == scheme)].sort_values("fold")
    b = fs[(fs.model == "random_forest") & (fs.scheme == scheme)].sort_values("fold")
    d = a.rmse.to_numpy() - b.rmse.to_numpy()
    k = len(d)
    ratio = (a.n_test / a.n_train).mean()
    t = d.mean() / np.sqrt((1 / k + ratio) * d.var(ddof=1))  # Nadeau-Bengio correction
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    tests.append({"scheme": scheme, "test": "Nadeau-Bengio corrected t", "mean_diff_kg": d.mean(),
                  "ci_low": np.nan, "ci_high": np.nan, "t": t, "p": p})

# temporal hold-out has one fold: paired bootstrap over test flights
rng = np.random.default_rng(SEED)
tr, te = get_folds(df, "T")[0]
pa = pd.read_parquet(RES / "oof" / "lightgbm__IAO__T.parquet").set_index("flight_id").pred
pb = pd.read_parquet(RES / "oof" / "random_forest__IAO__T.parquet").set_index("flight_id").pred
ids = df.flight_id.iloc[te].to_numpy()
ea, eb, yt = pa.reindex(ids).to_numpy(), pb.reindex(ids).to_numpy(), y[te]
diffs = []
for _ in range(1000):
    i = rng.integers(0, len(ids), len(ids))
    diffs.append(np.sqrt(np.mean((yt[i] - ea[i]) ** 2)) - np.sqrt(np.mean((yt[i] - eb[i]) ** 2)))
lo, hi = np.percentile(diffs, [2.5, 97.5])
point = np.sqrt(np.mean((yt - ea) ** 2)) - np.sqrt(np.mean((yt - eb) ** 2))
tests.append({"scheme": "T", "test": "paired bootstrap (1000)", "mean_diff_kg": point,
              "ci_low": lo, "ci_high": hi, "t": np.nan, "p": np.nan})
pd.DataFrame(tests).to_csv(RES / "stat_tests.csv", index=False)

# ---- figure: RMSE per model and scheme ----
COLORS = {"R": "#257de0", "AL": "#f47230", "RT": "#00b894", "T": "#f2a600"}
base = summ[summ.feature_set == "IAO"]
models = [m for m in MODEL_NAMES if m in set(base.model)]
fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
w = 0.2
x = np.arange(len(models))
for j, s in enumerate(["R", "AL", "RT", "T"]):
    vals = [base[(base.model == m) & (base.scheme == s)].rmse.iloc[0] / 1000 for m in models]
    ax.bar(x + (j - 1.5) * w, vals, w * 0.9, color=COLORS[s], label=SCHEME_NAMES[s], zorder=3)
ax.set_xticks(x, [MODEL_NAMES[m].replace(" (splines)", "") for m in models], fontsize=6)
ax.set_ylabel("RMSE (tonnes)", fontsize=7)
ax.tick_params(axis="y", labelsize=6, length=0)
ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color="#e0e0e0", linewidth=0.5, zorder=0)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#9c9c9c")
ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(RES / "fig_rmse_by_split.png")

print(summ.round(3).to_string())
print(seen_df.round(1).to_string())
print(pd.DataFrame(tests).round(4).to_string())
