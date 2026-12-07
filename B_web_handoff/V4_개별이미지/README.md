# V4 · 삭제 전후의 개별 이미지

[파일 색인](prediction_files.csv)에서 같은 `case_id`의 M0, 원하는 삭제 방법, Reference를 고른다. `V4_image_predictions.zip` 안의 `web_predictions/<case_id>/<method>/model_predictions.parquet`를 열고 `sample_id`와 `eval_set`으로 맞춘다. 각 파일은 Forget 500장, Retain 9,500장, Validation 2,000장, Public Test 2,000장이다. 같은 조건의 6개 파일은 이미지 ID와 순서가 모두 일치한다.

`class_names`의 순서대로 `model_probs`, `knn_probs`, `combined_probs`를 읽으면 CNN·Memory Bank·결합 확률을 그릴 수 있다. `neighbor_ids`와 `neighbor_distances`로 이웃 이미지를 조회한다.

기존 팀 코드의 사례 정렬에는 두 값을 사용할 수 있다. 삭제 후 모델과 Reference의 이미지별 Gap이 큰 순서는 아직 차이가 큰 이미지를 보여 준다. 삭제 후 Gap에서 삭제 전 Gap을 뺀 변화량은 음수일수록 개선 폭이 크고 양수일수록 악화 폭이 크다. 한 번의 비교에서는 같은 예측 유형을 사용한다. 이미지별 Gap은 `0.5 × Σ |모델 확률 − Reference 확률|`이다.
