"""The four validation schemes. Every model uses exactly the same folds."""

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

SEED = 42
N_FOLDS = 5


def get_folds(df, scheme):
    """Return a list of (train_idx, test_idx) pairs for one scheme.

    R  : random 5-fold, like the challenge
    AL : GroupKFold by airline (test airlines never seen in training)
    RT : GroupKFold by route (test routes never seen in training)
    T  : temporal hold-out, train January-September, test October-December
    """
    idx = np.arange(len(df))
    if scheme == "R":
        cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        return list(cv.split(idx))
    if scheme == "AL":
        cv = GroupKFold(n_splits=N_FOLDS)
        return list(cv.split(idx, groups=df["airline"].to_numpy()))
    if scheme == "RT":
        cv = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        return list(cv.split(idx, groups=df["route"].to_numpy()))
    if scheme == "T":
        is_test = df["month"].to_numpy() >= 10
        return [(idx[~is_test], idx[is_test])]
    raise ValueError(scheme)


SCHEMES = ["R", "AL", "RT", "T"]
