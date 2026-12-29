"""Calibrate A with training OOF and rank B against normal OOF."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


def calibrate(df):
    oof = df[df.eval_set == "OOF"]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof.A_score, oof.label)
    df["A_prob"] = iso.predict(df.A_score)
    nB = np.sort(oof.loc[oof.label == 0, "B_score"].to_numpy())
    df["B_normal_pct"] = np.searchsorted(nB, df.B_score, side="right") / len(nB) * 100
    te = df[df.eval_set == "TEST"]
    cal = pd.DataFrame([
        dict(model="A RandomForest", score="raw predict_proba", TEST_Brier=brier_score_loss(te.label, te.A_score.clip(0, 1))),
        dict(model="A RandomForest", score="isotonic (OOF fit)", TEST_Brier=brier_score_loss(te.label, te.A_prob)),
    ])
    return df, cal


