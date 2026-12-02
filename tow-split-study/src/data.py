"""Data loading and feature building for the PRC 2024 take-off weight study.

Every feature here is computed row by row (or from a fixed external table),
so nothing is learned from the data at this step and no information can leak
between training and test folds. All fitted preprocessing lives in the
scikit-learn pipelines in models.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Feature groups (see the paper, Section III)
# I = identifiers, A = aircraft, O = operational
CAT_I = ["airline", "adep", "ades"]
NUM_I = ["dow", "hour"]
CAT_A = ["aircraft_type", "wtc"]
NUM_A = ["mtow", "oew"]
NUM_O = ["flight_duration", "taxiout_time", "flown_distance", "mean_speed"]

FEATURE_SETS = {
    # all baseline models use every available group
    "IAO": {"cat": CAT_I + CAT_A, "num": NUM_I + NUM_A + NUM_O},
    # early look at the identifier-free setting
    "AO": {"cat": CAT_A, "num": NUM_A + NUM_O},
}


def openap_table(types):
    """MTOW and OEW per ICAO type from OpenAP. Missing types stay NaN."""
    from openap import prop

    rows = []
    for t in types:
        try:
            a = prop.aircraft(t)
            rows.append({"aircraft_type": t, "mtow": a["mtow"], "oew": a["oew"]})
        except Exception:
            rows.append({"aircraft_type": t, "mtow": np.nan, "oew": np.nan})
    return pd.DataFrame(rows)


def load_flights(path=None):
    """Load the full labelled flight list (527,162 flights) and add features."""
    path = Path(path) if path else DATA_DIR / "flight_list.csv"
    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])
    offblock = pd.to_datetime(df["actual_offblock_time"])
    df["month"] = df["date"].dt.month
    df["dow"] = df["date"].dt.dayofweek
    df["hour"] = offblock.dt.hour
    df["mean_speed"] = df["flown_distance"] / df["flight_duration"]  # nm per minute

    # unordered airport pair, so A->B and B->A are the same route group
    a, b = df["adep"], df["ades"]
    df["route"] = np.where(a < b, a + "-" + b, b + "-" + a)

    ac = openap_table(sorted(df["aircraft_type"].unique()))
    df = df.merge(ac, on="aircraft_type", how="left")
    return df
