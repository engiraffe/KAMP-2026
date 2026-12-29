"""Trailing-window features and fixed segment holdout."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .paths import TRACE_KEY
from .preprocessing import SIGNALS as SIG

WINDOW, STRIDE, TEST_EVERY = 10, 1, 5
EPS = 1e-12


def channel_features(x, p):
    f = {}
    mu = x.mean(1)
    xc = x - mu[:, None]
    m2, m3, m4 = (xc**2).mean(1), (xc**3).mean(1), (xc**4).mean(1)
    rms, absmean, absmax = np.sqrt((x**2).mean(1)), np.abs(x).mean(1), np.abs(x).max(1)
    f.update({f"{p}_mean": mu, f"{p}_std": np.sqrt(m2), f"{p}_rms": rms, f"{p}_absmean": absmean,
            f"{p}_absmax": absmax, f"{p}_max": x.max(1), f"{p}_min": x.min(1), f"{p}_ptp": x.max(1) - x.min(1),
            f"{p}_skew": m3 / (m2**1.5 + EPS), f"{p}_kurt": m4 / (m2**2 + EPS) - 3,
            f"{p}_crest": absmax / (rms + EPS), f"{p}_impulse": absmax / (absmean + EPS),
            f"{p}_diffstd": np.diff(x, axis=1).std(1),
            f"{p}_mcr": (np.diff(np.sign(xc), axis=1) != 0).mean(1)})
    den = (xc**2).sum(1) + EPS
    for k in (1, 2, 3):
        f[f"{p}_ac{k}"] = (xc[:, :-k] * xc[:, k:]).sum(1) / den
    return f


def corr_rows(a, b):
    ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (ac * bc).sum(1) / (np.sqrt((ac**2).sum(1) * (bc**2).sum(1)) + EPS)


def make_windows(data):
    out = []
    for (src, seg), g in data.sort_values(["source", "segment_id", "pos_in_seg"]).groupby(["source", "segment_id"], sort=False):
        if len(g) < WINDOW:
            continue
        w = sliding_window_view(g[list(SIG)].to_numpy(float), WINDOW, axis=0)[::STRIDE]
        end = np.arange(WINDOW - 1, len(g), STRIDE)
        v0, v1, cur = w[:, 0], w[:, 1], w[:, 2]
        feat = {}
        for arr, p in ((v0, "v0"), (v1, "v1"), (cur, "cur")):
            feat.update(channel_features(arr, p))
        feat.update(corr_v0_v1=corr_rows(v0, v1), corr_v0_cur=corr_rows(v0, cur), corr_v1_cur=corr_rows(v1, cur),
                    rms_diff_v0_v1=feat["v0_rms"] - feat["v1_rms"],
                    rms_ratio_v0_v1=feat["v0_rms"] / (feat["v1_rms"] + EPS))
        meta = pd.DataFrame({"source": src, "segment_id": seg,
                            "source_row": g["source_row"].to_numpy()[end], "pos_in_seg": end,
                            "seg_len": len(g), "t_end": g["TimeStamp"].to_numpy()[end],
                            "label": int(g["Equipment_state"].iloc[0]),
                            "split": "test" if int(seg[1:]) % TEST_EVERY == TEST_EVERY // 2 else "train"})
        out.append(pd.concat([meta, pd.DataFrame(feat)], axis=1))
    return pd.concat(out, ignore_index=True)


META = [*TRACE_KEY, "pos_in_seg", "seg_len", "t_end", "label", "split"]


def feature_sets(cols):
    temporal = ["cur_ac1", "cur_ac2", "cur_ac3", "cur_mcr", "cur_diffstd"]
    vib = [c for c in cols if c.startswith(("v0_", "v1_"))]
    cur_mag = [c for c in cols if c.startswith("cur_") and c not in temporal]
    rel = ["corr_v0_v1", "corr_v0_cur", "corr_v1_cur", "rms_diff_v0_v1", "rms_ratio_v0_v1"]
    base = vib + cur_mag + rel
    return {"F1_진동": (vib, False), "F2_+전류크기": (vib + cur_mag, False), "F3_+채널관계": (base, False),
            "F4_+H1잔차": (base, True), "F5_+전류시간구조": (base + temporal, True)}


