# 데이터 접근과 입력 스키마

[KAMP 무료 제조 AI 데이터셋 카탈로그](https://www.kamp-ai.kr/aidataList)에서 `소성가공`으로 검색하고, 대회 과제명과 데이터 설명을 대조한 뒤 안내 절차에 따라 파일을 확보한다. 일반 프레스벤딩 데이터와 과제의 소성가공 예지보전 데이터는 설비와 스키마를 대조해 구별한다.

| 로컬 입력 | 필수 컬럼 및 역할 |
|---|---|
| `data/press_data_normal.csv` | 정상 시계열. `TimeStamp`, `AI0_Vibration`, `AI1_Vibration`, `AI2_Current`, `Equipment_state` |
| `data/outlier_data.csv` | 이상 시계열. 정상 CSV와 동일한 스키마 |
| `data/baseline_manifest.csv` | 실행 중에 만들어지는 행 단위 RMS-IQR 분석 결과. 직접 준비하지 않는다. `source`, `segment_id`, `source_row`, `RMS_Detected`, `Outlier_Category`, `H1_Residual_AI0`, `H1_Residual_AI1`, `H2_ND`, `H3_Current_Amplitude` |

`TimeStamp`는 파싱 가능한 시간이어야 한다. 센서 값은 유한한 숫자, `Equipment_state`는 0 또는 1이다. 필수 값 결측 행과 완전 중복 행은 제출 규칙에 따라 제거한다. `source_row`는 제거 전 CSV의 0부터 시작하는 행 번호다. 0.15초 초과 간격 또는 비증가 시간에서 원래 입력 순서대로 새 segment를 연다.

`baseline_manifest.csv`는 `baseline_manifest` 단계가 전처리 결과에서 만든다. 추적 키는 유일하며 예측 키에 대응한다. 이 표의 IQR 범위와 회귀는 전체 정상 데이터로 정하고 오류 원인 설명에만 쓴다. 성능 비교에 쓰는 RMS-IQR 기준은 모델 비교 단계가 학습 구간의 정상 데이터로 따로 정한다.

원본, manifest, 실행 결과는 모두 KAMP 데이터이거나 그 가공물이므로 저장소에 올리지 않는다. `.gitignore`가 `data/`와 `outputs/`를 제외한다. 이용조건과 출처 표기는 [데이터 이용조건](../DATA_NOTICE.md)을 따른다.
