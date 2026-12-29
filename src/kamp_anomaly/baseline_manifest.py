"""
전처리 데이터에서 행 단위 RMS-IQR 분류와 H1/H2/H3 값을 계산해 baseline_manifest.csv를 만든다.

원칙
  - segment 안에서 직전 10개 샘플의 RMS를 쓰고, 10개가 안 되는 행은 not_evaluable로 둔다.
  - IQR 범위와 H1 회귀는 전체 정상 데이터로 정한다. 오류 원인 설명에만 쓰며 모델 성능 평가에는 쓰지 않는다.

출력:  data/baseline_manifest.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .paths import MANIFEST, PREPROCESSED, require_file
from .preprocessing import SIGNALS

WINDOW = 10
EPS = 1e-6
COLUMNS = ["source", "segment_id", "source_row", "RMS_Detected", "Outlier_Category",
           "H1_Residual_AI0", "H1_Residual_AI1", "H2_ND", "H3_Current_Amplitude"]


def segment_rms(data):
    squared = data[list(SIGNALS)].pow(2)
    rolled = squared.groupby([data["source"], data["segment_id"]], sort=False).rolling(WINDOW, min_periods=WINDOW).mean()
    return rolled.droplevel([0, 1]).reindex(data.index).pow(0.5)


def build_manifest(data):
    data = data.sort_values(["source", "source_row"]).reset_index(drop=True)
    rms = segment_rms(data)
    ready = rms.notna().all(axis=1)
    normal = rms[ready & data["source"].eq("normal")]
    if normal.empty:
        raise ValueError(f"No normal segment has {WINDOW} consecutive samples")

    q1, q3 = normal.quantile(.25), normal.quantile(.75)
    outside = (rms < q1 - 1.5 * (q3 - q1)) | (rms > q3 + 1.5 * (q3 - q1))
    detected = outside.any(axis=1)

    ai0, ai1, current = (rms[col] for col in SIGNALS)
    out = data[["source", "segment_id", "source_row"]].copy()
    out["RMS_Detected"] = detected
    out["Outlier_Category"] = np.select([~ready, detected], ["not_evaluable", "RMS 검출"], "RMS 미검출")
    for name, vibration in (("AI0", ai0), ("AI1", ai1)):
        model = LinearRegression().fit(normal[[current.name]], normal[vibration.name])
        predicted = model.intercept_ + model.coef_[0] * current
        out[f"H1_Residual_{name}"] = (vibration - predicted).abs()
    out["H2_ND"] = (ai0 - ai1) / (ai0 + ai1 + EPS)
    out["H3_Current_Amplitude"] = current
    return out[COLUMNS]


def main():
    manifest = build_manifest(pd.read_csv(require_file(PREPROCESSED)))
    manifest.to_csv(MANIFEST, index=False)
    print(manifest.groupby(["source", "Outlier_Category"]).size().to_string())
    print("저장:", MANIFEST)


if __name__ == '__main__':
    from .paths import cli
    cli(main, 'Build the row-level RMS-IQR baseline manifest.')
