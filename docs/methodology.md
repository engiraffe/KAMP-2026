# 방법론

전처리는 `source`, `segment_id`, `source_row`를 보존한다. AI2 peak-to-peak cycle 특징과 검증은 공정 설명을 지원한다. 이상 cycle 분석이 cycle ID를 참조하므로 cycle 특징을 먼저 생성한다. 예측 모델은 별도의 trailing window 특징을 계산한다.

10개 연속 샘플의 마지막 행에서 평가한다. segment 경계와 미래 데이터를 사용하지 않는다. `segment_number % 5 == 2`를 고정 테스트로 둔다. 나머지는 시드 42의 5-fold `StratifiedGroupKFold`로 분리한다. 스케일러는 fold 학습 범위에서 fit한다. H1 회귀, RMS 정상 기준 및 Mahalanobis의 기준은 학습 범위의 정상 데이터에 근거한다. OOF PR-AUC로 모델을 선택하고 A의 임계값은 OOF F1, B의 임계값은 정상 OOF 점수의 99% 분위수에서 선택한다. A의 isotonic 보정도 OOF로 학습한다.

두 모델의 판정이 모두 참이면 경보, 한 모델만 참이면 주의다. 10샘플 윈도우가 없는 행은 평가불가다. 연속경보 후보 `k = 1, 2, 3, 5`는 OOF에서 비교한다. 제출 정책은 `k=1`이다. test 결과는 최종 집계와 오류 분석에 사용한다.

독립 해석은 모델 소스를 고정 SHA-256 manifest와 대조하고 최종 예측, 오류 진단, 기여도, 팀 manifest를 읽는다. 점검 큐와 운영 KPI는 `outputs/interpretation/`과 `outputs/decisions/`에 기록한다.
