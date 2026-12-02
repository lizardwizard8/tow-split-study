"""Baseline models. All preprocessing is inside a Pipeline, so encoders,
imputers, splines and scalers are fitted on the training fold only."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    SplineTransformer,
    StandardScaler,
)

SEED = 42


class TypeMedian(BaseEstimator, RegressorMixin):
    """Median TOW of the aircraft type in the training fold.
    Unseen types fall back to the overall training median."""

    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.medians_ = s.groupby(X["aircraft_type"]).median().to_dict()
        self.global_ = float(np.median(y))
        return self

    def predict(self, X):
        return X["aircraft_type"].map(self.medians_).fillna(self.global_).to_numpy()


def _onehot():
    # rare and unseen categories go to one shared "infrequent" column
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)


def _ordinal():
    # unseen categories become -1, which LightGBM treats as missing
    return OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
    )


def make_model(name, cat, num):
    if name == "type_median":
        return TypeMedian()

    if name == "ridge":
        pre = ColumnTransformer(
            [
                ("cat", _onehot(), cat),
                (
                    "num",
                    make_pipeline(
                        SimpleImputer(strategy="median"),
                        SplineTransformer(n_knots=5, degree=3),
                        StandardScaler(),
                    ),
                    num,
                ),
            ]
        )
        return Pipeline([("pre", pre), ("model", Ridge(alpha=1.0))])

    if name == "random_forest":
        pre = ColumnTransformer(
            [("cat", _ordinal(), cat), ("num", SimpleImputer(strategy="median"), num)]
        )
        rf = RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            max_features=0.5,
            max_samples=0.25,
            n_jobs=-1,
            random_state=SEED,
        )
        return Pipeline([("pre", pre), ("model", rf)])

    if name == "mlp":
        pre = ColumnTransformer(
            [
                ("cat", _onehot(), cat),
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
            ]
        )
        mlp = MLPRegressor(
            hidden_layer_sizes=(128, 64),
            batch_size=1024,
            learning_rate_init=1e-3,
            alpha=1e-4,
            max_iter=25,
            early_stopping=False,  # a random inner split would ignore the grouping
            random_state=SEED,
        )
        reg = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
        return Pipeline([("pre", pre), ("model", reg)])

    if name == "lightgbm":
        pre = ColumnTransformer(
            [("cat", _ordinal(), cat), ("num", "passthrough", num)]
        )
        lgb = LGBMRegressor(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        return Pipeline([("pre", pre), ("model", lgb)])

    raise ValueError(name)


def fit_params(name, cat):
    """Extra fit arguments (LightGBM needs to know which columns are categorical)."""
    if name == "lightgbm":
        return {"model__categorical_feature": list(range(len(cat)))}
    return {}


BASELINES = ["type_median", "ridge", "random_forest", "mlp", "lightgbm"]
