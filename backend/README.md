# Backend (Flask + flask-restx)

`data_pipeline/`이 만든 분할·삭제 요청 파일을 그대로 읽는 **Step 1 API(#1~#6)** 에, **Step 2(CNN·Memory Bank·M1·예측, #7~#12, #16)** 를 같은 방식(flask-restx)으로 더한 서버입니다.
Memory Bank는 따로 API를 만들지 않고 기존 API(#7, #8, #12, #16) 안에서 처리합니다. Swagger 문서는 `/api/docs`에 열립니다.

## 파일 3개만 보면 됩니다

| 파일 | 하는 일 |
|---|---|
| `app.py` | API 전체 (Namespace별로 URL ↔ Resource 클래스 연결). **여기부터 읽으세요** |
| `cnn.py` | CNN 모델(명세서 6.1, 128차원 특징), M0 학습, 예측. Flask 없이 동작 |
| `memory_bank.py` | Memory Bank 만들기, k-NN 검색, 결합 예측, M1 삭제. Flask 없이 동작 |

`app.py` 안은 위에서부터 이 순서입니다.

1. 데이터 파이프라인 규칙과 `data_pipeline/` 산출물을 읽는 함수들 (Step 1)
2. 학습용 데이터 함수 `split_samples`, `load_images`, `known_labels` (Step 2)
3. DB 테이블: `Split`, `DeletionRequest` (Step 1) / `TrainedModel`, `Experiment`, `UnlearningRun`, `Job` (Step 2)
4. 화면: `/` → `frontend/templates/index.html` (Step 1 화면), `/experiments` → `experiments.html` (Step 3 결과 비교 화면)
5. Namespace: `datasets`, `splits`, `deletion-requests`, `samples` (Step 1) / `models`, `experiments`, `jobs`, `unlearning`, `predictions` (Step 2)

요약은 DB(`instance/pipeline_api.db`)에, 큰 파일은 폴더에 저장됩니다. `data/`, `instance/`, `artifacts/`는 git에 올리지 않습니다.

```
data/                                  ← data_pipeline 산출물 (분할 CSV, forget_requests.csv)
data/api_runs/seed42/                  ← data/ 와 다른 시드를 API로 만들 때
artifacts/models/<model_id>/base.pt               ← 학습된 가중치 (Base Checkpoint)
artifacts/models/<model_id>/bank.npz              ← Memory Bank 1,500개 (삭제 전)
artifacts/models/<model_id>/bank_after_m1.npz     ← Memory Bank 1,000개 (M1 삭제 후)
artifacts/unlearning/<unlearning_id>/predictions.npz  ← M1 삭제 전후 예측 (CNN / Memory Bank / 결합)
```

## 전체 흐름

```
① GET  /api/datasets/                 어떤 데이터셋이 있나?
② POST /api/splits/generate           분할 만들기 (data_pipeline 실행 또는 기존 산출물 사용) → split_id
③ POST /api/deletion-requests/        삭제 요청 등록 (Base 9,500 / Episode 500) → deletion_request_id  ← 여기까지가 Step 1
④ POST /api/models/train              Base 9,500장으로 M0 학습 → 끝나면 Memory Bank 자동 생성 → job_id
⑤ GET  /api/jobs/<job_id>             1~2초마다 확인 (progress.percent 0 → 100)
⑥ GET  /api/models/<model_id>         학습 곡선 + 정확도 + Memory Bank 상태(1,500개)
⑦ GET  /api/predictions/<sample_id>   이미지 하나의 CNN / Memory Bank / 결합 예측
⑧ POST /api/unlearning (M1)           Memory Bank 에서 Episode 500개 삭제 → job_id
⑨ GET  /api/predictions/<sample_id>   다시 보면 삭제 전(before) / 후(after) 비교  ← 여기까지가 Step 2 시연
⑩ POST /api/experiments/              실험 설정 저장 (지금은 queued 상태로 저장만)
```

## API 설명 (#번호 = 명세서 핵심 19개 중 번호)

오류는 flask-restx 방식대로 `{"message": "..."}` 입니다. 상태 코드는 400(잘못된 요청) / 404(없음) / 409(아직 준비 안 됨) / 503(`data/raw`에 원본 없음)입니다.
요청 JSON 모양이 틀리면 flask-restx가 `{"errors": {...}, "message": "Input payload validation failed"}` 로 400을 돌려줍니다.
`sample_id`는 data_pipeline 형식 `cifar10_train_000123` 입니다.

### #1 `GET /api/datasets/` — 데이터셋 목록
CIFAR-10, SVHN 두 개. 이름, 사용 목적, 이미지 모양, 클래스 이름, 출처를 돌려줍니다.
```json
[ { "dataset_id": "cifar10", "name": "CIFAR-10", "modality": "image", "purpose": "기본 모델 및 Unlearning 검증",
    "image_shape": [32, 32, 3], "num_classes": 10, "class_names": ["airplane", "..."], "source": "https://..." }, ... ]
```

### #2 `GET /api/datasets/<dataset_id>/summary` — 데이터셋 개수 보기
`data/raw`의 공식 train/test 개수와 클래스별 개수. 원본이 없으면 503 (`python data_pipeline/load_dataset.py`를 먼저 실행).
```json
{ "dataset_id": "cifar10", "dataset_version": "v1", "total": 60000,
  "train": { "count": 50000, "class_counts": [ { "class_id": 0, "class_name": "airplane", "count": 5000 }, ... ] },
  "test":  { "count": 10000, "class_counts": [ ... ] } }
```

### #3 `POST /api/splits/generate` — 분할 만들기
요청:
```json
{ "dataset_id": "cifar10", "seed": 21 }
```
`data_pipeline/split_dataset.py` → `create_episode.py`를 그대로 실행해 분할과 삭제 요청 파일을 만듭니다. 시드는 파이프라인 규칙대로 21 또는 42만 됩니다.
시드가 `data/`의 기존 산출물과 같으면 그 파일을 그대로 쓰고(덮어쓰지 않음), 다르면 `data/api_runs/seed{seed}/`에 같은 형식으로 만듭니다.
같은 데이터셋·시드를 다시 요청하면 새로 만들지 않고 200으로 돌려줍니다 (처음이면 201).
```json
{ "split_id": "split_20835ba5092846d1", "dataset_id": "cifar10", "seed": 21,
  "splits": [ { "split": "train", "source_split": "train", "count": 10000, "class_counts": [1000, ...] }, ... ],
  "checks": { "duplicate_ids": 0, "sizes_ok": true },
  "files": { "split_manifest": "data/manifests/split_manifest.csv", ... },
  "split_hash": "...", "manifest_sha256": "..." }
```

### #4 `GET /api/splits/<split_id>` — 분할 보기
#3과 같은 응답. 없는 ID면 404입니다.

### #5 `POST /api/deletion-requests/` — 삭제 요청 등록
요청:
```json
{ "split_id": "split_20835ba5092846d1", "scenario": "S1" }
```
`create_episode.py`가 만든 `forget_requests.csv`에서 요청 하나를 읽어 등록합니다. ID는 파이프라인 규칙대로 `{dataset}_seed{seed}_{scenario}`입니다.
- `S1` (Balanced Random): 클래스마다 50장 → Episode 500장
- `S2` (Class-Concentrated): 클래스 3에서 500장 (파이프라인 규칙상 클래스 3만 가능)
- `seed`는 분할 시드와 같아야 합니다 (`create_episode.py`가 분할 시드를 씀).

필수 검증(중복 0건, Base + Episode = Train, Episode 500장, 같은 시드로 다시 뽑아도 같은지)을 `checks`에 담습니다.
```json
{ "deletion_request_id": "cifar10_seed21_S1", "scenario": "S1", "scenario_name": "Balanced Random",
  "base_count": 9500, "episode_count": 500, "episode_class_counts": [50, ...],
  "checks": { "overlap_ids": 0, "union_equals_train": true, "episode_count_ok": true, "reproduced": true } }
```

### #6 `GET /api/deletion-requests/<deletion_request_id>` — 삭제 요청 보기
#5와 같은 응답에 더해, 삭제 대상 500장의 `sample_id`와 라벨(`episode_samples`)을 줍니다.
```json
{ "...": "...", "episode_samples": [ { "sample_id": "cifar10_train_000123", "label": 3 }, ... ] }
```

### #7 `POST /api/models/train` — M0 학습 + Memory Bank 생성 (비동기)
요청:
```json
{ "split_id": "split_20835ba5092846d1", "deletion_request_id": "cifar10_seed21_S1",
  "config": { "epochs": 5, "batch_size": 50, "lr": 0.001 } }
```
`config`를 비우면 명세서 7장 기본값(5 에폭, batch 50, lr 0.001)을 쓰고, 시드는 분할 시드를 씁니다.

- `deletion_request_id`를 **주면**: 명세서 8.1처럼 **Base 9,500장**으로 학습합니다(Base Checkpoint). 학습이 끝나면 같은 작업 안에서 **Memory Bank**를 만듭니다.
- **안 주면**: Train 10,000장 전체로 학습하고 Memory Bank는 만들지 않습니다. 이 모델로는 #12, #16을 쓸 수 없습니다.

**Memory Bank란? (명세서 6.2, 6.3)** 학습된 CNN으로 이미지 1,500장(Base 1,000장 클래스당 100장 + Episode 500장)의 **128차원 특징 벡터**를 뽑아 저장한 "특징 저장소"입니다. 각 항목에 sample_id, 클래스, base/episode 구분을 같이 기록합니다. 새 이미지가 오면 특징이 가장 비슷한 5개(Cosine Distance k-NN, k=5)를 찾아 그 클래스로 예측하고, 최종 예측은 `0.8 × CNN 확률 + 0.2 × k-NN 확률`입니다. 이렇게 하면 "저장된 데이터만 지우기(M1)"와 "CNN 고치기(M2, M3)"의 효과를 따로 볼 수 있습니다.

학습은 오래 걸리므로 **바로 202**와 `job_id`를 돌려주고 뒤에서 학습합니다. 작업은 한 번에 하나씩 실행됩니다.
```json
{ "model_id": "model_4be1...", "job_id": "job_36db...", "method": "M0", "train_on": "base",
  "split_id": "split_20835ba5092846d1", "deletion_request_id": "cifar10_seed21_S1",
  "config": { "epochs": 5, "batch_size": 50, "lr": 0.001, "seed": 21 },
  "status": "queued", "result": null, "memory_bank": null }
```

### #8 `GET /api/models/<model_id>` — 모델 정보 + 학습 결과 + Memory Bank 상태
`status`는 학습 작업의 상태(`queued` → `running` → `succeeded` / `failed`)입니다. 학습이 끝나면 `result`와 `memory_bank`가 채워집니다.
```json
{ "model_id": "model_4be1...", "status": "succeeded", "train_on": "base",
  "result": {
    "num_train_images": 9500,
    "history": [ { "epoch": 1, "train_loss": 1.62, "train_accuracy": 0.41, "val_loss": 1.55, "val_accuracy": 0.44 }, ... ],
    "final": { "train": {"loss": ..., "accuracy": ...}, "validation": {...}, "public_test": {...} },
    "checkpoint": "artifacts/models/model_4be1.../base.pt", "checkpoint_sha256": "...",
    "memory_bank": "artifacts/models/model_4be1.../bank.npz" },
  "memory_bank": {
    "counts": { "base": 1000, "episode": 500, "total": 1500 }, "deleted": false,
    "deletion_request_id": "cifar10_seed21_S1", "feature_dim": 128,
    "base_class_counts": [100, ...], "episode_class_counts": [50, ...],
    "base_ids": ["cifar10_train_000031", ...], "episode_ids": ["cifar10_train_000022", ...] } }
```
`history`로 Loss/Accuracy 곡선을, `final.public_test.accuracy`로 M0의 최종 성능을 보여주면 됩니다.
M1(#12) 뒤에는 `memory_bank`가 삭제 후 상태로 바뀝니다: `counts`가 `base 1000 / episode 0`, `deleted: true`, `episode_ids: []`. (지운 Episode 목록은 #6에서 볼 수 있습니다.)
체크포인트는 학습이 **끝난 뒤 한 번만** 저장됩니다. 에폭 중간 체크포인트는 아직 없습니다 (Step 3에서 Step 0/40/100/160/200 저장 추가 예정).

### #9 `POST /api/experiments/` — 실험 요청 저장 (지금은 저장만)
요청:
```json
{ "split_id": "split_20835ba5092846d1", "deletion_request_id": "cifar10_seed21_S1",
  "run_mode": "mock", "config": { "history": "early", "method": "M2" } }
```
Unlearning 비교 실험의 **설정을 저장만** 합니다. 실행 코드는 아직 없어서 작업은 `queued`로 남습니다 (Step 3에서 붙일 부분). 202와 `job_id`를 돌려줍니다.
```json
{ "experiment_id": "exp_3847...", "job_id": "job_2d94...", "run_mode": "mock", "config": {...}, "status": "queued" }
```

### #10 `GET /api/experiments/<experiment_id>` — 실험 보기
#9에서 저장한 설정과 상태를 돌려줍니다. 없는 ID면 404입니다.

### #11 `GET /api/jobs/<job_id>` — 작업 진행 상황
```json
{ "job_id": "job_36db...", "operation": "train_base", "target_id": "model_4be1...",
  "status": "running", "progress": { "stage": "training", "percent": 36, "message": "epoch 2/5 - val_acc 0.41" },
  "result": null, "error": null }
```
`operation`: `train_base`(Base로 학습) / `train_full`(Train 전체로 학습) / `experiment` / `unlearning`.
`status`가 `succeeded`나 `failed`가 될 때까지 1~2초마다 호출하면 됩니다. 성공하면 `result`, 실패하면 `error: {code, message}`가 채워집니다.
작업 상태는 DB에 저장되어 서버를 다시 켜도 남습니다. 다만 서버가 꺼질 때 실행 중이던 학습·Unlearning은 이어서 할 수 없어 `failed`(`server_restarted`)로 바뀝니다.

### #12 `POST /api/unlearning` — Unlearning 실행 (지금은 M1만, 비동기)
요청:
```json
{ "model_id": "model_4be1...", "method": "M1" }
```
**M1 Memory Deletion (명세서 9장)**: Memory Bank에서 Episode 500개를 지웁니다. **CNN은 건드리지 않습니다.**
삭제 전후로 Episode 500장과 Public Test 2,000장의 예측(CNN / Memory Bank / 결합)을 계산해 `artifacts/unlearning/`에 저장합니다.

- 지금은 `method: "M1"`만 됩니다. 다른 값은 400입니다 (M2~M4는 다음 단계).
- Memory Bank가 없는 모델, 학습이 안 끝난 모델, 이미 M1을 한 모델은 409입니다.

202와 `job_id`를 돌려주고, 끝나면 #11의 `result`에 결과가 들어갑니다.
```json
{ "unlearning_id": "unl_15bc...", "job_id": "job_eb1e...", "model_id": "model_4be1...", "method": "M1", "status": "queued" }
```
작업이 끝난 뒤 #11의 `result`:
```json
{ "unlearning_id": "unl_15bc...", "method": "M1",
  "memory_bank": { "total": 1000, "base_count": 1000, "episode_count": 0, ... },
  "checks": { "episode_items_after_is_0": true, "base_items_after_is_1000": true,
              "base_features_unchanged": true, "cnn_unchanged": true },
  "accuracy": {
    "episode":     { "before": { "cnn": 0.81, "knn": 0.93, "combined": 0.85 },
                     "after":  { "cnn": 0.81, "knn": 0.62, "combined": 0.80 } },
    "public_test": { "before": {...}, "after": {...} } },
  "predictions_file": "artifacts/unlearning/unl_15bc.../predictions.npz" }
```
(정확도 숫자는 모양을 보여주기 위한 예시입니다.) M1은 CNN을 그대로 두므로 `cnn` 정확도는 전후가 같고, Memory Bank(`knn`)와 결합(`combined`) 예측만 바뀝니다.

### #16 `GET /api/predictions/<sample_id>?model_id=...` — 이미지 하나의 예측
요청 예: `GET /api/predictions/cifar10_train_000022?model_id=model_4be1...`

이미지 하나에 대해 **CNN / Memory Bank(k-NN) / 결합** 예측을 돌려줍니다. Memory Bank에 없는 Public Test 이미지도 됩니다.
- `role`: Memory Bank에 들어 있으면 `base`/`episode`, 아니면 `null`
- `label`: 정답. **Holdout 이미지는 `null`** (명세서 3.3 정답 가림)
- `before`: M1 삭제 **전** 기준, `after`: M1 삭제 **후** 기준 (M1 전이면 `null`)
- k-NN은 질의 이미지 자신을 이웃 후보에서 뺍니다 (명세서 6.2).
- 오류: `model_id`가 없거나 틀리면 400, 다른 데이터셋이나 없는 이미지면 404, Memory Bank가 없는 모델이면 409
```json
{ "sample_id": "cifar10_train_000022", "model_id": "model_4be1...", "label": 2, "label_name": "bird",
  "role": "episode", "class_names": ["airplane", ...],
  "before": {
    "cnn":      { "probs": [0.0, 0.0, 0.97, ...], "pred": 2 },
    "knn":      { "probs": [0.0, 0.0, 1.0, ...], "pred": 2,
                  "neighbors": [ { "sample_id": "cifar10_train_004417", "label": 2, "role": "episode", "distance": 0.01 }, ... ] },
    "combined": { "probs": [...], "pred": 2 } },
  "after": { "cnn": {...}, "knn": { ..., "neighbors": [ ...role 이 모두 "base"... ] }, "combined": {...} } }
```
`before`와 `after`를 나란히 보여주면 "삭제 전후 차이"를 이미지 단위로 확인할 수 있습니다 (Step 2 완료 기준).

### ➕ `GET /api/samples/<sample_id>/image` — 이미지 보기 (명세서 외 추가)
명세서 핵심 19개에는 없는 화면용 API입니다. `sample_id`로 32x32 PNG를 돌려줍니다. 삭제 대상 목록과 k-NN 이웃 이미지를 보여줄 때 씁니다.

## `data_pipeline/` 과의 관계

`data_pipeline/`은 A(데이터 담당)의 코드이고, **이 서버는 그 코드를 고치지 않고 import 해서 부르기만** 합니다.

| `data_pipeline/` | 이 서버에서 쓰는 곳 |
|---|---|
| `split_dataset.py` (`main()`, `DATA_DIR`, `RAW_DIR`, `SEED`) | #3 분할 생성. 경로·시드 변수만 바꿔 `main()`을 실행 |
| `create_episode.py` (`main()`, `select_episode()`) | #3에서 삭제 요청 파일 생성, #5에서 같은 결과가 다시 나오는지 확인 |
| 산출물 `labeled/*_labels.csv` | #7 학습·#12 평가·#16 정답 표시 (Holdout 정답은 읽지 않음) |
| 산출물 `forget_requests.csv` | #5, #6 삭제 요청, #7 Base/Episode 나누기 |
| `data/raw` (`load_dataset.py`가 받은 원본) | #2 개수, #7·#12·#16 이미지, 이미지 보기 |

즉, **`data_pipeline/`은 "데이터를 어떻게 나누나", `app.py`는 "요청을 받아 그 결과를 읽고 돌려주나"**, `cnn.py`·`memory_bank.py`는 "모델 계산"으로 나뉩니다. `cnn.py`와 `memory_bank.py`는 Flask를 import 하지 않아서 나중에 B(모델 담당)의 `ml/` 폴더로 옮기기 쉽습니다.

## 다음 단계에서 추가할 것 (Step 3~)

- 학습 중간 체크포인트 저장 (Step 0/40/100/160/200, 명세서 8.5)
- #12에 M2(Retain Fine-tuning), M3(Rollback + Replay) 추가, #9 실험 실행 코드 붙이기
- Early/Late/Reference 학습 이력 실험, 지표 계산(#13~#15)
- Holdout 예측/평가(#17, #18), 결과 내보내기(#19)
