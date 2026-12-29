# 리팩토링 기록

기준은 제출 브랜치 `feature/Archive`의 커밋 `083e278249e3c03f10bc4d51b2a85f3f4a09982d`다.

| 기존 경로 | 공개용 경로 |
|---|---|
| `00_Sensor_Overview.py` | `eda/sensor_overview.py` |
| `01_Cycle.py` | `eda/cycle_exploration.py` |
| `02_Cycle_Validation.py` | `eda/cycle_validation.py` |
| `03_operating_regime.py` | `eda/operating_regime.py` |
| `04_current_vibration.py` | `eda/current_vibration_relationship.py` |
| `05_physics_informed_anomaly.py` | `eda/physics_informed_anomaly.py` |
| `06_cycle_shape_analysis.py` | `eda/cycle_shape_analysis.py` |
| `07_robustness_gap.py` | `eda/robustness_gap_analysis.py` |
| `04_Data_Processing/preprocess.py` | `src/kamp_anomaly/preprocessing.py` |
| `07_Feature_Engineering/07_01_Feature.py` | `src/kamp_anomaly/cycle_features.py` |
| `05_EDA/05_Cycle/05_EDA_4_Outlier_Cycle.py` | `src/kamp_anomaly/cycle_analysis.py` |
| `05_EDA/05_Cycle/05_EDA_5_Merge_Cycle.py` | `src/kamp_anomaly/cycle_merge.py` |
| `07_Feature_Engineering/07_02_Feature_validation.py` | `src/kamp_anomaly/feature_validation.py` |
| `07_Feature_Engineering/07_03_Final_Feature_Selection.py` | `src/kamp_anomaly/feature_selection.py` |
| `08_Modeling/08_01_model_comparison.py` | `src/kamp_anomaly/model_comparison.py`, `feature_engineering.py` |
| `08_Modeling/08_02_Model_Error_Analysis.py` | `src/kamp_anomaly/error_analysis.py` |
| `08_Modeling/08_03_Final_Alarm_Policy.py` | `src/kamp_anomaly/alarm_policy.py`, `calibration.py` |
| `KAMP_11_12_Independent/run_11_12.py` | `src/kamp_anomaly/independent_analysis.py` |
| `KAMP_11_12_Independent/11_Process_Interpretation/11_01_Process_Interpretation.py` | `src/kamp_anomaly/process_interpretation.py` |
| `KAMP_11_12_Independent/12_Optimization_Decision/12_01_Operation_Decision.py` | `src/kamp_anomaly/decision_support.py` |
| `KAMP_11_12_Independent/tests/test_independent_pipeline.py` | `tests/test_pipeline.py` |
| `10_01_finalize_features.py`, `10_04_manifest_all.py` (`feature/preprocessing-pipeline` 브랜치) | `src/kamp_anomaly/baseline_manifest.py` |
| `data/10_04_manifest_all.csv` | `data/baseline_manifest.csv`(실행 중 생성) |
| `data/processed/`, `data/preprocessed_data.csv` | `outputs/preprocessing/` |
| `07_Feature_Engineering/{Data,Experiments,Final_Selection}/` | `outputs/{cycle_features,feature_validation,feature_selection}/` |
| `05_EDA/05_Cycle/results/cycle_outlier/` | `outputs/cycle_analysis/` |
| `08_Modeling/results/` | `outputs/modeling/` |
| `11_12_results/{11,12}/` | `outputs/{interpretation,decisions}/`, 파일명 숫자 접두어 제거 |

## 제외 목록

- `07_Feature_Engineering/07_03_FinalFeatureSelection.py`는 0바이트 파일이다. 실제 실행 목록의 선정 스크립트에는 파일명에 밑줄이 있다.
- `07_Feature_Engineering/이전실험/`, `05_EDA_공통`, `04_Data_Processing/04_EDA_Gap.py`, `04_Data_Processing/04_gap_validation.py`, `05_EDA/`의 기타 탐색·센서별 실험은 핵심 실행과 유지한 EDA에서 참조하지 않는다.
- 기존 CSV, PNG, 생성 JSON, 보고서, Git 메타데이터, IDE 설정, 실행 캐시와 가상환경을 제외했다. 학습 데이터에서 결정되는 모델·경보 설정 JSON은 `outputs/modeling/`에 재생성한다.
- 새 SHA-256 manifest는 독립 분석에서 모델 소스를 검사할 때 사용한다. 파일 변경은 검증 실패로 처리한다.

## 실행 검증과 회귀 결과

Python 3.13.15 환경에서 `requirements.txt`의 고정 버전 8개와 설치된 의존성을 확인했다. 이후 새 가상환경에 `requirements.txt`를 설치하고, KAMP 원본 CSV 두 개만 둔 폴더에서 `python run_all.py`를 처음부터 끝까지 실행해 아래와 같은 결과를 얻었다.

- 기준본과 리팩토링본을 비공개 작업 폴더에서 각각 전체 진입점으로 실행했다. 전처리부터 특징 선정까지 생성한 결과를 사용해 원본의 `python run_all.py --from 08`과 공개용 `python run_all.py --from model_comparison`을 동일한 스레드 설정(OMP 2, OpenBLAS 1, joblib 최대 4)으로 재실행했고, 오류 분석·경보·운영 의사결정까지 완료했다.
- `python -m unittest discover -s tests -v`로 테스트 13개를 통과했다. 합성 입력으로 0.15초 경계, trailing window, 고정 holdout과 그룹 검증, OOF 보정, 연속경보, 네 상태, 원본 행 추적, 필수 입력 누락, 해시 변경 시 실행 차단과 읽기 전용 계약을 검사했다.
- 선택 EDA 스크립트 8개를 실제 데이터로 실행했다. 핵심 및 EDA 모듈 CLI 도움말 20개, `python run_all.py --help`, 공개용 경로에서 `python run_all.py --from interpretation`도 확인했다.
- `baseline_manifest` 단계는 팀 파일 `10_04_manifest_all.csv`와 20,599행을 대조했다. 판정과 분류는 모두 같고 수치 차이는 최대 `6e-14`였다.
- 전처리 20,599행, 15,299개 윈도우의 56개 모델 특징, 학습·테스트 분할, 26개 후보 모델과 선택 임계값, 확률·점수·경보, 운영 KPI를 대조했다. CSV 86개와 주요 모델·경보·감사 JSON을 비교했다. 추적 키가 있는 표는 `source`, `segment_id`, `source_row` 기준으로 정렬했다. 키·판정은 동일했으며 부동소수점 허용 오차는 상대 `1e-8`, 절대 `1e-10`이었다. 경로 표기와 소스 해시의 의도된 변경을 제외하고 평가 결과는 일치했다.

| 항목 | 제출 기준 | 새 실행 |
|---|---:|---:|
| 정상 / 이상 전처리 행 | 19,999 / 600 | 19,999 / 600 |
| 정상 / 이상 segment | 599 / 21 | 599 / 21 |
| 평가 가능 테스트 윈도우 | 3,168 | 3,168 |
| 합의 경보 Recall / Precision / F1 | 1.000 / 0.963 / 0.981 | 1.000 / 0.963 / 0.981 |
| 정상 윈도우 오경보율 | 0.16% | 0.16% |
| 이상 segment 탐지 / 정상 segment 오경보 | 4/4 / 2/106 | 4/4 / 2/106 |
| 전체 평가불가 행(정상 / 이상) | 5,300(5,128 / 172) | 5,300(5,128 / 172) |
