# V2 · 최종 B2 학습 이력과 M4 입력

[실행 입력표](run_inputs.csv)에서 `case_id`를 고르고 `archive`에 적힌 ZIP을 연다. 각 ZIP에는 한 데이터셋·시드·요청 조합의 Early와 Late가 함께 들어 있다. [체크포인트표](checkpoints.csv)는 조건별 Original과 Reference의 0·40·100·160·200스텝을 기록한다. `predictions`는 해당 스텝의 이미지별 예측, `training_history`는 손실, `exposure_log`는 이미지 노출 기록이다. Original 행의 `metrics`에서 해당 스텝의 평가 결과를 읽을 수 있다.

**M4를 다시 실행할 때**는 `run_inputs.csv`의 `native_original`을 `m4_v2.run`의 `start_path`로 사용한다. 이 파일은 해당 학습 이력의 **삭제 전 Original 200스텝**을 팀 CNN 로더가 읽는 형식으로 저장한 것이다. `native_reference`는 같은 조건의 기준 모델이다. 연구 형식의 원본 체크포인트와 해시는 `checkpoints.csv`에도 있다. 모델 구조 확인과 로딩 전에 `improve.install()`을 호출한다.

| 실행 입력표의 열 | 사용하는 값 |
|---|---|
| `batch_schedule` | JSON의 `batches` 아래 `B_core`, `B_fill`, `E`, `retain` ID 배치 |
| `evaluation_ids` | 순서가 고정된 `retain` 9,500장, `forget` 500장, `validation` 2,000장, `public_test` 2,000장의 ID |
| `base_checkpoint`, `full_bank`, `retain_bank` | 같은 B2 Base와 삭제 전·후 Memory Bank |
| `history`, `seed` | 해당 행의 `early` 또는 `late`, 21 또는 42 |

`evaluation_ids`의 `forget`이 삭제 요청이다. CIFAR-10 또는 SVHN의 원본 train 데이터에서 ID 끝의 인덱스로 학습·검증 이미지를 찾는다. ID는 배치·이미지 저장소·삭제 요청·검증 입력에서 같은 표기를 사용한다. 팀 코드의 ID로 연결할 때는 연구 ID의 `_v1_`를 `_`로 바꾼다. 검증 세트 안의 점검·채점 역할은 `backend/m4_v2_validation.json`을 따른다. 삭제 후 모델을 즉시 불러올 때는 [V5 확정 가중치표](../V5_모델개선/final_models.csv)를 사용한다.
