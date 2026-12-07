# V3 · M0~M4 지표와 ROC

[화면용 지표](M0_M4_metrics.csv)는 16조건 × 5방법 × 3예측 유형의 240행이다. `model`은 CNN, `knn`은 Memory Bank, `combined`는 0.8 × CNN + 0.2 × Memory Bank다. 정확도는 0~1이므로 백분율로 표시할 때 100을 곱한다. `forget_gap`은 같은 조건의 Reference와 삭제 대상 이미지에서 비교한 값이다.

MIA ROC-AUC는 이 실험에서 CNN 손실로 계산했고, CSV의 `prediction_type=model` 행에 기록했다. ROC 곡선에는 [조건별 점수 파일](roc_files.csv)을 사용한다. M4 v2의 점수 파일은 여러 조건을 함께 담으므로 `case_id`와 `arm=v2`를 적용한다.

`fit_seconds`는 해당 기록의 미세조정 또는 재학습 시간이다. `prediction_seconds`와 Base·Reference 학습 시간은 별개다. M1은 가중치 갱신이 0회이며 삭제 작업 전체 시간과 메모리 처리 시간을 별도 열에 담았다. 측정값이 없는 칸은 비워 두었다. 전체 지표·측정 범위·대조군은 [원본 conditions.json](../../B_reports/step5/followup/conditions.json)과 [원본 metrics.csv](../../B_reports/step5/followup/metrics.csv)에 있다.
