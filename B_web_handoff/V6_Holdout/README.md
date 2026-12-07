# V6 · 최종 모델과 정답 가림 평가

[최종 예측 색인](holdout_files.csv)은 이미지 M4 v2 16조건과 Aegis 2.0 텍스트 M2 4조건을 지정한다. `model`과 `checkpoint_sha256`은 평가 직전에 고정한 연구 체크포인트를 가리킨다. `predictions`는 입력과 같은 `sample_id`를 가진 예측 CSV다. `prediction_type`별로 세 행이 생기므로 이미지 한 조건은 500장·1,500행, 텍스트 한 조건은 100개·300행이다.

| Release 자산 | 내용 |
|---|---|
| `V6_image_M4v2_holdout.zip` | 후속 이미지 Holdout. 데이터셋당 정답 가림 이미지 500장과 입력 CSV, 확정 M4 v2 연구 체크포인트, 같은 표본의 v2·v1·Reference 예측, 설정 해시·예측 로그·채점 기록 |
| `V6_Aegis_M2_and_first_holdout.zip` | 최초 평가의 이미지 M4 v1·텍스트 M2 결과와 비교용 Reference, 텍스트 모델·특징 변환기·Memory Bank, 입력 목록과 예측·채점 기록. 최초 이미지의 정답 가림 입력도 포함한다. |

Aegis 텍스트의 입력 본문은 A가 관리하는 정답 가림 원본에서 `holdout_inputs.csv`의 `input_path`로 연결한다. Holdout 정답은 A가 별도로 관리한다. 후속 이미지 평가는 최초 이미지 평가와 표본이 다르다. 두 모델을 직접 비교할 때는 후속 평가에서 같은 표본을 사용한 v1·v2 값을 사용한다. 기존 검증 기록의 팀 공식 승인 상태는 `false`다. [Holdout 결과 엑셀](../../B_reports/step5/STEP5_02_Holdout_실험결과.xlsx) · [후속 검증 기록](../../B_reports/step5/followup/verification.json)
