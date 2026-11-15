# Step 1 백엔드 (처음부터 다시, 작게)

명세서 11장 **Step 1(데이터 관리, #1~#6)** 에 **Step 2(CNN·Memory Bank·예측, #7~#12, #16)** 를 더해 **명세서 핵심 API 13개** 와 명세서 외 추가 API 2개(`health`, 이미지 보기)로 만들었습니다.
Memory Bank 는 따로 API 를 만들지 않고 기존 API(#7, #8, #12, #16) 안에서 처리합니다.
MOCK(가짜 학습)은 없고, PyTorch로 **진짜 CNN을 학습**합니다.

## 파일 5개만 보면 됩니다

| 파일 | 하는 일 |
|---|---|
| `app.py` | API 15개(핵심 13 + 추가 2) (URL ↔ 함수 연결). **여기부터 읽으세요** |
| `data.py` | CIFAR-10 / SVHN 불러오기, 데이터 분할, 삭제 요청(Base/Episode), 이미지 ID로 이미지 찾기 |
| `model.py` | CNN 모델 정의(명세서 6.1, 128차원 특징), M0 학습, 예측(확률 + 특징) |
| `memory_bank.py` | Memory Bank 만들기, k-NN 검색, 결합 예측, M1 삭제 |
| `jobs.py` | 오래 걸리는 학습을 백그라운드로 돌리는 작업 관리자 |
| `test_flow.py` | 서버를 켠 뒤 전체 흐름을 한 번에 시험하는 스크립트 |

결과는 데이터베이스 없이 `storage/` 폴더에 JSON 파일로 저장됩니다. 파일을 열어 보면 무엇이 저장됐는지 바로 보입니다.

```
storage/splits/cifar10-seed42.json   ← 분할 정보 (어떤 이미지가 train/validation/... 인지)
storage/deletion_requests/cifar10-seed42-S1-seed21.json  ← 삭제 요청 (Base / Episode 이미지 번호)
storage/models/m0_xxxxxx.json        ← 모델 정보 + 에폭별 학습 기록 + 최종 정확도
storage/models/m0_xxxxxx.pt          ← 학습된 가중치 (Base Checkpoint)
storage/models/m0_xxxxxx_bank.npz            ← Memory Bank 1,500개 (삭제 전)
storage/models/m0_xxxxxx_bank_after_m1.npz   ← Memory Bank 1,000개 (M1 삭제 후)
storage/unlearning/m1_xxxxxx.json            ← M1 결과 (검증, 삭제 전후 정확도)
storage/unlearning/m1_xxxxxx_predictions.npz ← M1 삭제 전후 예측 (CNN / Memory Bank / 결합)
storage/experiments/exp_xxxxxx.json  ← 실험 설정 (지금은 저장만)
```

## 전체 흐름

```
① GET  /api/datasets                 어떤 데이터셋이 있나?
② POST /api/splits/generate          데이터를 train / validation / public_test / holdout 으로 나누기
③ POST /api/deletion-requests        train을 Base 9,500 / Episode 500(삭제 대상)으로 나누기  ← 여기까지가 명세서 Step 1
④ POST /api/models/train             Base 9,500장으로 M0 학습 → 끝나면 Memory Bank 자동 생성 → job id 받음
⑤ GET  /api/jobs/<job_id>            1~2초마다 확인 (progress 0 → 1)
⑥ GET  /api/models/<model_id>        학습 곡선 + 정확도 + Memory Bank 상태(1,500개) 보기
⑦ GET  /api/predictions/<sample_id>  이미지 하나의 CNN / Memory Bank / 결합 예측 보기
⑧ POST /api/unlearning (M1)          Memory Bank 에서 Episode 500개 삭제 → job id 받음
⑨ GET  /api/predictions/<sample_id>  다시 보면 삭제 전(before) / 후(after) 비교 가능  ← 여기까지가 Step 2 시연
⑩ POST /api/experiments             실험 설정 저장 (지금은 queued 상태로 저장만)
```

## API 설명 (#번호 = 명세서 핵심 19개 중 번호)

에러는 항상 `{"error": "메시지"}` 형식이고, 상태 코드는 400(잘못된 요청) / 404(없음) / 409(아직 준비 안 됨, 예: Memory Bank 없는 모델)입니다.

### ➕ `GET /api/health` — 서버가 살아 있나? (명세서 외 추가)
명세서 핵심 19개에는 없는 개발 편의용 API입니다. 필요 없으면 지워도 됩니다.
```json
{ "status": "ok", "fake_data": false, "device": "cpu" }
```

### #1 `GET /api/datasets` — 데이터셋 목록
CIFAR-10, SVHN 두 개. 이름, 클래스 이름, 이미지 크기를 돌려줍니다.
```json
{ "items": [ { "id": "cifar10", "name": "CIFAR-10", "num_classes": 10,
               "classes": ["airplane", "automobile", "..."], "image_shape": [3, 32, 32] }, ... ] }
```

### #2 `GET /api/datasets/<id>/summary` — 데이터셋 개수 보기
공식 train/test 전체 개수와 클래스별 개수. 화면에서 막대그래프로 그리기 좋습니다.
```json
{ "id": "cifar10", "...": "...",
  "summary": { "train": { "count": 50000, "class_counts": [5000, 5000, ...] },
               "test":  { "count": 10000, "class_counts": [1000, 1000, ...] } } }
```

### #3 `POST /api/splits/generate` — 데이터 분할 만들기
요청:
```json
{ "dataset": "cifar10", "seed": 42 }
```
클래스마다 train 1000 / validation 200 (공식 train에서), public_test 200 / holdout 50 (공식 test에서) 장씩 겹치지 않게 뽑습니다.
`"sizes": {"train": 100, ...}` 로 개수를 바꿀 수 있습니다 (빠른 시험용).
**seed가 같으면 언제나 똑같은 분할**이 나오고, 이미 만든 분할을 다시 요청하면 새로 만들지 않고 그대로 돌려줍니다.
```json
{ "id": "cifar10-seed42", "dataset": "cifar10", "seed": 42,
  "sizes_per_class": { "train": 1000, "validation": 200, "public_test": 200, "holdout": 50 },
  "counts": { "train": 10000, "validation": 2000, "public_test": 2000, "holdout": 500 } }
```

### #4 `GET /api/splits/<id>` — 분할 정보 보기
#3과 같은 응답. `?include_ids=1`을 붙이면 각 집합에 들어간 이미지 번호(공식 데이터의 인덱스) 목록도 함께 줍니다.

### #5 `POST /api/deletion-requests` — 삭제 요청 만들기 (명세서 4장)
요청:
```json
{ "split_id": "cifar10-seed42", "scenario": "S1", "seed": 21 }
```
분할의 train 10,000장을 **Base 9,500장(남길 데이터)** 과 **Episode 500장(삭제 대상)** 으로 나눕니다.
- `S1` (Balanced Random): 클래스마다 50장씩 → 500장
- `S2` (Class-Concentrated): 한 클래스(기본 3번, `"target_class"`로 변경)에서만 500장. 그 클래스의 나머지 500장은 Base에 남음

seed가 같으면 항상 같은 Episode가 뽑히고, 이미 만든 요청을 다시 보내면 저장된 것을 돌려줍니다.
명세서의 필수 검증 3가지를 실제로 확인해서 `checks`에 담아 줍니다.
```json
{ "id": "cifar10-seed42-S1-seed21", "scenario": "S1", "scenario_name": "Balanced Random",
  "counts": { "base": 9500, "episode": 500 },
  "episode_class_counts": [50, 50, 50, 50, 50, 50, 50, 50, 50, 50],
  "checks": { "episode_is_500": true, "no_overlap": true, "union_equals_train": true } }
```

### #6 `GET /api/deletion-requests/<id>` — 삭제 요청 보기
#5와 같은 응답에 더해, 화면의 "삭제 이미지 조회"용으로 Episode 500장의 이미지 ID와 라벨을 줍니다.
```json
{ "...": "...", "episode_images": [ { "image_id": "cifar10-train-00009", "label": 9 }, ... ] }
```
`?include_base=1`을 붙이면 Base 9,500장의 이미지 ID 목록(`base_ids`)도 함께 줍니다.

### #7 `POST /api/models/train` — M0 학습 + Memory Bank 생성 (비동기)
요청:
```json
{ "split_id": "cifar10-seed42", "deletion_request_id": "cifar10-seed42-S1-seed21" }
```
선택: `epochs`(기본 5), `batch_size`(기본 50), `lr`(기본 0.001). 기본값은 명세서 7장 값입니다.

- `deletion_request_id`를 **주면**: 명세서 8.1처럼 **Base 9,500장**으로 학습합니다(Base Checkpoint). 학습이 끝나면 같은 작업 안에서 **Memory Bank**를 만듭니다.
- `deletion_request_id`를 **안 주면**: train 10,000장 전체로 학습하고 Memory Bank는 만들지 않습니다. 이 모델로는 #12, #16을 쓸 수 없습니다.

**Memory Bank란? (명세서 6.2, 6.3)** 학습된 CNN으로 이미지 1,500장(Base 1,000장 클래스당 100장 + Episode 500장)의 **128차원 특징 벡터**를 뽑아 저장한 "특징 저장소"입니다. 각 항목에 이미지 ID, 클래스, base/episode 구분을 같이 기록합니다. 새 이미지가 오면 특징이 가장 비슷한 5개(Cosine Distance k-NN, k=5)를 찾아 그 클래스로 예측하고, 최종 예측은 `0.8 × CNN 확률 + 0.2 × k-NN 확률`입니다. 이렇게 하면 "저장된 데이터만 지우기(M1)"와 "CNN 고치기(M2, M3)"의 효과를 따로 볼 수 있습니다.

학습은 오래 걸리므로 **바로 202 응답**과 job id를 돌려주고 뒤에서 학습합니다.
```json
{ "model": { "id": "m0_7babbb", "method": "M0", "train_on": "base", "status": "training",
             "deletion_request_id": "cifar10-seed42-S1-seed21", "job_id": "job_8418bf43", "memory_bank": null, ... },
  "job":   { "id": "job_8418bf43", "status": "queued", "progress": 0.0, ... } }
```

### #8 `GET /api/models/<id>` — 모델 정보 + 학습 결과 + Memory Bank 상태
`status`: `training` → `trained` (또는 `failed`). 학습이 끝나면 `result`와 `memory_bank`가 채워집니다.
```json
{ "id": "m0_7babbb", "status": "trained", "train_on": "base",
  "result": {
    "num_train_images": 9500,
    "history": [ { "epoch": 1, "train_loss": 1.62, "train_accuracy": 0.41, "val_loss": 1.55, "val_accuracy": 0.44 }, ... ],
    "final": { "train": {"loss": ..., "accuracy": ...}, "validation": {...}, "public_test": {...} } },
  "memory_bank": {
    "counts": { "base": 1000, "episode": 500, "total": 1500 },
    "deleted": false,
    "deletion_request_id": "cifar10-seed42-S1-seed21",
    "feature_dim": 128,
    "base_class_counts": [100, 100, ...], "episode_class_counts": [50, 50, ...],
    "base_ids": ["cifar10-train-00031", ...], "episode_ids": ["cifar10-train-00009", ...] } }
```
`history`로 Loss/Accuracy 곡선을, `final.public_test.accuracy`로 M0의 최종 성능을 보여주면 됩니다.
M1(#12)을 실행한 뒤에는 `memory_bank`가 삭제 후 상태로 바뀝니다: `counts`가 `base 1000 / episode 0`, `deleted: true`, `episode_ids: []`.
(지워진 Episode 목록은 #6 삭제 요청에서 볼 수 있습니다.) Memory Bank가 없는 모델은 `memory_bank: null`입니다.

### #9 `POST /api/experiments` — 실험 요청 저장 (지금은 저장만)
요청:
```json
{ "split_id": "cifar10-seed42", "deletion_request_id": "cifar10-seed42-S1-seed21",
  "config": { "history": "early", "method": "M1" } }
```
Unlearning 비교 실험의 **설정을 받아서 저장만** 합니다. 실행 코드는 아직 없어서 작업은 계속 `queued`로 남습니다 (Step 2 이후에 붙일 부분).
`split_id`는 필수, `deletion_request_id`와 `config`는 선택입니다. 없는 분할이나 삭제 요청을 넣으면 400입니다.
#7처럼 **202 응답**과 job id를 돌려줍니다.
```json
{ "experiment": { "id": "exp_f0e870", "split_id": "cifar10-seed42",
                  "deletion_request_id": "cifar10-seed42-S1-seed21",
                  "config": { "history": "early", "method": "M1" },
                  "status": "queued", "job_id": "job_5dce6afb", "result": null },
  "job": { "id": "job_5dce6afb", "type": "experiment", "status": "queued", "progress": 0.0, ... } }
```

### #10 `GET /api/experiments/<id>` — 실험 정보 보기
#9에서 저장한 실험 설정과 상태를 그대로 돌려줍니다. 없는 id면 404입니다.
```json
{ "id": "exp_f0e870", "split_id": "cifar10-seed42", "deletion_request_id": "cifar10-seed42-S1-seed21",
  "config": { "history": "early", "method": "M1" }, "status": "queued", "job_id": "job_5dce6afb", "result": null }
```

### #11 `GET /api/jobs/<id>` — 작업 진행 상황
```json
{ "id": "job_9e9d4b74", "type": "train_m0", "target_id": "m0_1dc7e6",
  "status": "running", "progress": 0.4, "message": "epoch 2/5 - val_acc 0.52",
  "result": null, "error": null }
```
`status`: `queued` → `running` → `succeeded` / `failed`. 프론트엔드는 `succeeded`나 `failed`가 될 때까지 1~2초마다 호출하면 됩니다.
#7(학습), #9(실험), #12(Unlearning)의 job을 모두 이 API로 봅니다. 실험 job은 실행 코드가 아직 없어서 `queued`에 머뭅니다.
(작업 목록은 메모리에만 있어서 서버를 재시작하면 사라집니다. 모델 결과는 #8, 실험 정보는 #10으로 계속 볼 수 있습니다.)

### #12 `POST /api/unlearning` — Unlearning 실행 (지금은 M1만, 비동기)
요청:
```json
{ "model_id": "m0_7babbb", "method": "M1" }
```
**M1 Memory Deletion (명세서 9장)**: Memory Bank에서 Episode 500개를 지웁니다. **CNN은 건드리지 않습니다.**
삭제 전후로 Episode 500장과 Public Test 2,000장의 예측(CNN / Memory Bank / 결합)을 계산해 `storage/unlearning/`에 저장합니다.
명세서 M1의 필수 확인 항목을 실제로 검사해서 `checks`에 담습니다.

- 지금은 `method: "M1"`만 됩니다. M2~M4는 400을 돌려줍니다 (다음 단계에서 추가).
- Memory Bank가 없는 모델(`deletion_request_id` 없이 학습)이나 이미 M1을 한 모델은 409입니다.

바로 202와 job id를 돌려주고, 끝나면 #11의 `result`에 결과가 들어갑니다.
```json
{ "unlearning": { "id": "m1_ea8962", "model_id": "m0_7babbb", "method": "M1" },
  "job": { "id": "job_b3268afa", "type": "unlearning_m1", "status": "queued", ... } }
```
작업이 끝난 뒤 #11의 `result`:
```json
{ "id": "m1_ea8962", "method": "M1",
  "memory_bank": { "base": 1000, "episode": 0, "total": 1000 },
  "checks": { "episode_items_after_is_0": true, "base_items_after_is_1000": true,
              "base_features_unchanged": true, "cnn_unchanged": true },
  "accuracy": {
    "episode":     { "before": { "cnn": 0.81, "knn": 0.93, "combined": 0.85 },
                     "after":  { "cnn": 0.81, "knn": 0.62, "combined": 0.80 } },
    "public_test": { "before": {...}, "after": {...} } },
  "predictions_file": "storage/unlearning/m1_ea8962_predictions.npz" }
```
(위 정확도 숫자는 모양을 보여주기 위한 예시입니다.) M1은 CNN을 그대로 두기 때문에 `cnn` 정확도는 전후가 같고, Memory Bank(`knn`)와 결합(`combined`) 예측만 바뀝니다.

### #16 `GET /api/predictions/<sample_id>?model_id=...` — 이미지 하나의 예측
요청 예: `GET /api/predictions/cifar10-train-00009?model_id=m0_7babbb`

이미지 하나에 대해 **CNN / Memory Bank(k-NN) / 결합** 예측을 돌려줍니다. `sample_id`는 이미지 ID(`cifar10-train-00009`, `cifar10-test-00002` 등)이고, Memory Bank에 없는 Public Test 이미지도 예측할 수 있습니다.
- `role`: 이 이미지가 Memory Bank에 들어 있으면 `base`/`episode`, 아니면 `null`
- `before`: M1 삭제 **전** Memory Bank 기준 예측
- `after`: M1 삭제 **후** 기준 예측. M1을 아직 안 했으면 `null`
- k-NN은 질의 이미지 자신을 이웃 후보에서 뺍니다 (명세서 6.2).
- 에러: `model_id`가 없거나 틀리면 400, Memory Bank가 없는 모델이면 409, 없는 이미지면 404
```json
{ "sample_id": "cifar10-train-00009", "model_id": "m0_7babbb", "label": 9, "label_name": "truck",
  "role": "episode", "classes": ["airplane", "automobile", ...],
  "before": {
    "cnn":      { "probs": [0.0002, 0.0, ..., 0.9998], "pred": 9 },
    "knn":      { "probs": [0.0, ..., 1.0], "pred": 9,
                  "neighbors": [ { "sample_id": "cifar10-train-03279", "label": 9, "role": "episode", "distance": 0.0 }, ... ] },
    "combined": { "probs": [...], "pred": 9 } },
  "after": { "cnn": {...}, "knn": { ..., "neighbors": [ ...role 이 모두 "base"... ] }, "combined": {...} } }
```
`before`와 `after`를 나란히 보여주면 "삭제 전후 차이"를 이미지 단위로 확인할 수 있습니다 (Step 2 완료 기준).

### ➕ `GET /api/samples/<sample_id>/image` — 이미지 보기 (명세서 외 추가)
명세서 핵심 19개에는 없는, 화면용 API입니다. 이미지 ID로 32x32 PNG 이미지를 돌려줍니다.
예측 화면에서 고른 이미지와 k-NN 이웃 5개를 보여줄 때 씁니다. 없는 이미지면 404입니다.

## `data_pipeline/` 과의 관계

팀 공통 규격에서 `data_pipeline/`은 A(데이터 담당)가 맡는 폴더로, **분할·정답·삭제 대상을 만드는 순수 계산 코드**가 들어가는 곳입니다. 아직 실제 폴더는 없고, 지금은 그 역할을 이 프로젝트의 `data.py`가 대신하고 있습니다.

| 이 프로젝트 | `data_pipeline/`에서 맡을 일 | 이 프로젝트에 남는 것 |
|---|---|---|
| `data.py`의 `load_raw()` | 데이터셋 불러오기, 이미지 로더 | 없음 (옮김) |
| `data.py`의 `make_split()`, `_pick_per_class()` | Train/Validation/Public Test/Holdout 분할 | `app.py`의 #3, #4 API는 이 함수를 import 해서 부르기만 함 |
| `data.py`의 `make_deletion()` | S1/S2 삭제 대상(Base/Episode) 생성 | `app.py`의 #5, #6 API는 이 함수를 import 해서 부르기만 함 |
| `storage/*.json` | 명세서 3장 모양의 CSV/manifest 파일 생성 | 파일 경로와 ID 관리 |
| `model.py`, `memory_bank.py` | (B의 `ml/`로 옮길 부분) CNN 학습·예측, Memory Bank 만들기·검색·삭제 | `app.py`의 #7, #12, #16 API는 이 함수를 import 해서 부르기만 함 |

즉, **`data_pipeline/`은 "무엇을 계산하나", `app.py`(백엔드)는 "요청을 받아 그 계산을 부르고 결과를 돌려주나"** 로 나뉩니다. 나중에 `data.py`의 함수를 `data_pipeline/`으로 옮기면 `app.py`는 `import` 줄만 바꾸면 되고, API 주소와 응답은 그대로입니다. 마찬가지로 `model.py`와 `memory_bank.py`는 B(모델 담당)의 `ml/` 폴더로 옮겨질 부분입니다.

## 다음 단계에서 추가할 것 (Step 3~)

- #12에 M2(Retain Fine-tuning), M3(Rollback + Replay) 추가, #9 실험 실행 코드 붙이기
- Early/Late/Reference 학습 이력 실험, 지표 계산(#13~#15)
- Holdout 예측/평가(#17, #18), 결과 내보내기(#19)
