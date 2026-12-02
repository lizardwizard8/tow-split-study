"""Exploratory checks reported in the paper (Section III and Table I)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_flights
from src.splits import get_folds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = load_flights()
info = {
    "n_flights": len(df),
    "n_airlines": df.airline.nunique(),
    "n_types": df.aircraft_type.nunique(),
    "n_airports": pd.concat([df.adep, df.ades]).nunique(),
    "n_routes_unordered": df.route.nunique(),
    "tow_mean": df.tow.mean(), "tow_median": df.tow.median(), "tow_std": df.tow.std(),
    "share_heavy_wtc": (df.wtc == "H").mean(),
    "share_top3_airlines": df.airline.value_counts(normalize=True).head(3).sum(),
    "n_airlines_lt_1000": int((df.airline.value_counts() < 1000).sum()),
    "share_type_missing_openap": df.mtow.isna().mean(),
    "types_missing_openap": sorted(df.loc[df.mtow.isna(), "aircraft_type"].unique()),
    "share_tow_above_mtow": (df.tow > df.mtow).mean(),
    "share_tow_below_oew": (df.tow < df.oew).mean(),
    "share_oct_dec": (df.month >= 10).mean(),
    "routes_with_1_airline": float((df.groupby("route").airline.nunique() == 1).mean()),
}

# test-fold composition per scheme: how different are the folds?
comp = []
for s in ["R", "AL", "RT", "T"]:
    for k, (tr, te) in enumerate(get_folds(df, s)):
        d = df.iloc[te]
        comp.append({
            "scheme": s, "fold": k, "n_test": len(te),
            "share_heavy": (d.wtc == "H").mean(),
            "tow_std": d.tow.std(),
            "n_airlines_test": d.airline.nunique(),
            "types_unseen_in_train": int(len(set(d.aircraft_type) - set(df.iloc[tr].aircraft_type))),
            "flights_with_unseen_type": int((~d.aircraft_type.isin(set(df.iloc[tr].aircraft_type))).sum()),
        })
comp = pd.DataFrame(comp)
comp.to_csv(OUT / "fold_composition.csv", index=False)

# per-airline profile (anonymised codes shortened to 6 characters)
air = (df.groupby("airline")
         .agg(n=("tow", "size"), share_heavy=("wtc", lambda x: (x == "H").mean()),
              n_types=("aircraft_type", "nunique"), tow_median=("tow", "median"))
         .sort_values("n", ascending=False))
air.index = air.index.str[:6]
air.to_csv(OUT / "airline_profile.csv")

(OUT / "eda.json").write_text(json.dumps(info, indent=2, default=float))
print(json.dumps(info, indent=2, default=float))
print(comp.round(3).to_string())
print(air.head(12).round(3).to_string())
