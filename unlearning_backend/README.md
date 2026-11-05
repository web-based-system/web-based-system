# Machine Unlearning 웹 시스템 — Flask 백엔드 (C 담당)

명세서 **13장 백엔드 구현**의 핵심 API 19개를 모두 갖춘 Flask 서버 틀입니다.

- **실제로 동작하는 부분:** 데이터셋 목록·요약, 데이터 분할(시드 고정, 이미지 ID 저장, 중복 검사, 재현성 검사), S1/S2 삭제 요청, Early/Late/Reference 배치 일정(Episode 4회 노출 검증), SQLite 저장, 비동기 작업 관리(`/api/jobs/{id}`), 지표 계산(Accuracy·Loss·Prediction Gap·MIA ROC-AUC), Holdout 정답 대조 평가, 결과 ZIP 내보내기
- **임시(MOCK) 응답인 부분:** CNN 학습, 학습 이력 실험의 Loss/Accuracy 곡선, 이미지별 예측 확률, Unlearning(M1~M4) 실행, Holdout 예측
  → 응답에 항상 `"mock": true`가 붙습니다. B가 `app/services/model_service.py`, `unlearning_service.py`의 `# MOCK` 블록만 실제 코드로 바꾸면 API·프론트엔드는 그대로 쓸 수 있습니다.

> 지표는 **예측 확률로부터 실제로 계산**합니다. 즉, 지금 나오는 숫자는 가짜 예측을 실제 공식으로 계산한 값이고, 예측이 실제 모델로 바뀌면 지표도 자동으로 실제 값이 됩니다.

---

## 1. 실행 방법

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# (선택) 실제 CIFAR-10/SVHN을 쓰려면
pip install torch torchvision
python scripts/download_data.py   # 원본 데이터 미리 다운로드 (data/raw/)

python run.py                     # http://127.0.0.1:5000
```

다른 터미널에서 전체 흐름을 한 번에 시험해 볼 수 있습니다.

```bash
python scripts/demo_flow.py
```

테스트 실행:

```bash
pytest -q
```

### 데이터 소스 모드

| 모드 | 조건 | 설명 |
|---|---|---|
| `torchvision` | torchvision 설치됨 | 실제 CIFAR-10/SVHN 라벨과 이미지 사용 |
| `synthetic` | torchvision 없음 | 공식 데이터와 같은 크기의 **가짜 라벨**과 색상 이미지. 화면·API 개발용. 연구 결과에 쓰면 안 됨 |

기본값은 `auto`(설치 여부에 따라 자동 선택)입니다. `/api/health`로 현재 모드를 확인할 수 있습니다.

### 환경 변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `UNLEARN_DATASET_SOURCE` | `auto` | `auto` / `torchvision` / `synthetic` |
| `UNLEARN_DB` | `instance/unlearning.db` | SQLite 파일 |
| `UNLEARN_DATA_DIR` | `data/` | 원본·분할·정답·예측 파일 |
| `UNLEARN_RUNS_DIR` | `runs/` | 체크포인트·실험 결과 |
| `UNLEARN_JOB_WORKERS` | `1` | 동시에 실행할 작업 수 (GPU 1개면 1) |
| `UNLEARN_MOCK_DELAY` | `0.05` | MOCK 작업의 진행 흉내 대기 시간(초) |

---

## 2. 폴더 구조

```
unlearning_backend/
├── run.py                      # 서버 실행
├── config.py                   # 설정
├── app/
│   ├── __init__.py             # 앱 팩토리, 에러 처리, CORS
│   ├── db.py                   # SQLite 스키마와 헬퍼
│   ├── jobs.py                 # 비동기 작업 실행·상태 기록
│   ├── api/                    # URL 라우트 (얇게 유지)
│   │   ├── datasets.py  splits.py  deletion.py  models.py
│   │   ├── experiments.py  jobs.py  unlearning.py
│   │   └── predictions.py  holdout.py
│   └── services/               # 실제 로직 (팀원이 교체하는 곳)
│       ├── data_service.py     # (A) 분할·삭제 요청·배치 일정   ✅ 실제
│       ├── model_service.py    # (B) CNN 학습·이력·예측         ⚠️ MOCK
│       ├── unlearning_service.py # (B) M0~M4                    ⚠️ MOCK (Memory Bank 선택은 실제)
│       ├── metrics_service.py  # 정량 평가                        ✅ 실제
│       ├── pipeline.py         # (C) 작업 흐름 연결               ✅ 실제
│       ├── export_service.py   # (C) ZIP 내보내기                 ✅ 실제
│       └── mock.py             # 결정적 가짜 값 생성기
├── scripts/  download_data.py  demo_flow.py
└── tests/test_api.py
```

생성되는 파일 (명세서 3.2, 16장):

```
data/
├── raw/                                   # torchvision 원본
├── splits/{split_id}/
│   ├── manifests/dataset_manifest.json    # 출처·버전·시드·파일 해시
│   ├── manifests/split_manifest.csv       # 이미지 ID ↔ 집합 (라벨 없음)
│   ├── labeled/{train,validation,public_test}_labels.csv
│   ├── holdout/holdout_inputs.csv         # ID + 입력 파일 경로만
│   ├── holdout/holdout_labels.csv         # 정답 (평가 때만 읽음)
│   ├── holdout/inputs/*.png
│   ├── holdout/holdout_log.jsonl          # 확정·예측·평가 시각 로그
│   └── predictions/holdout_predictions.csv
└── deletion_requests/{id}/forget_requests.csv
runs/experiments/{exp_id}/
├── batch_schedule.json  exposure_log.csv  checkpoint_manifest.csv
└── predictions/{reference|unlearning_run_id}.npz   # 샘플별 CNN/kNN/결합 확률
```

---

## 3. 비동기 작업 규칙

학습·실험·Unlearning·Holdout 예측은 **요청 즉시 `202 Accepted`와 작업 ID**를 돌려주고 백그라운드에서 실행됩니다.

```json
{ "model": {...}, "job": { "id": "job_1a2b3c4d5e", "status": "queued", "progress": 0 } }
```

프론트엔드는 `GET /api/jobs/{id}`를 1~2초마다 호출해 `status`가 `succeeded` 또는 `failed`가 될 때까지 기다립니다.

```json
{
  "id": "job_1a2b3c4d5e", "type": "experiment", "target_id": "exp_96d23b496f",
  "status": "running", "progress": 0.42, "message": "r_early step 20/200",
  "result": null, "error": null,
  "created_at": "...", "started_at": "...", "finished_at": null
}
```

`status`: `queued` → `running` → `succeeded` | `failed`. 실패 시 `error`에 원인이 들어갑니다. 서버가 재시작되면 실행 중이던 작업은 `failed`로 바뀝니다.

## 4. 에러 형식

```json
{ "error": { "code": "not_found", "message": "실험 'exp_x'을(를) 찾을 수 없습니다.", "details": null } }
```

| 상태 | 의미 |
|---|---|
| 400 | 필수 필드 누락, 잘못된 값 |
| 404 | 대상 없음 |
| 409 | 아직 준비되지 않음 (예: 실험 완료 전 Unlearning 요청) |

---

## 5. API 목록

✅ = 실제 구현, ⚠️ = MOCK 값 포함, ➕ = 명세서 외 추가(화면 개발 편의용)

| # | 메서드 · 경로 | 상태 | 화면 |
|---|---|---|---|
| 1 | `GET /api/datasets` | ✅ | V1 |
| 2 | `GET /api/datasets/{id}/summary` | ✅ | V1 |
| 3 | `POST /api/splits/generate` | ✅ | V1, V6 |
| 4 | `GET /api/splits/{id}` | ✅ | V1, V6 |
| 5 | `POST /api/deletion-requests` | ✅ | V1 |
| 6 | `GET /api/deletion-requests/{id}` | ✅ | V1 |
| 7 | `POST /api/models/train` | ⚠️ 비동기 | V5 |
| 8 | `GET /api/models/{id}` | ⚠️ | V5 |
| 9 | `POST /api/experiments` | ⚠️ 비동기 (배치 일정은 실제) | V2 |
| 10 | `GET /api/experiments/{id}` | ✅ | V2, V3 |
| 11 | `GET /api/jobs/{id}` | ✅ | 전체 |
| 12 | `POST /api/unlearning` | ⚠️ 비동기 | V3 |
| 13 | `GET /api/experiments/{id}/metrics` | ⚠️ (계산은 실제) | V3 |
| 14 | `GET /api/experiments/{id}/history` | ⚠️ | V2 |
| 15 | `GET /api/experiments/{id}/samples` | ⚠️ (정렬·Gap 계산은 실제) | V4 |
| 16 | `GET /api/predictions/{sample_id}` | ⚠️ | V4 |
| 17 | `POST /api/holdout/predict` | ⚠️ 비동기 (해시·파일 관리는 실제) | V6 |
| 18 | `POST /api/holdout/evaluate` | ✅ | V6 |
| 19 | `GET /api/experiments/{id}/export` | ✅ | V3, V6 |
| ➕ | `GET /api/health` | ✅ | |
| ➕ | `GET /api/images/{image_id}.png` | ✅ | V1, V4 이미지 그리드 |
| ➕ | `GET /api/splits`, `/api/deletion-requests`, `/api/models`, `/api/experiments`, `/api/jobs` | ✅ | 목록 |
| ➕ | `GET /api/unlearning/methods`, `GET /api/unlearning/{id}`, `GET /api/holdout/{id}` | ✅ | |

**이미지 ID 형식:** `{dataset}-{train|test}-{원본 인덱스 5자리}` 예) `cifar10-train-01234` (원본 인덱스를 그대로 보존)

### 일반적인 호출 순서

```
splits/generate → deletion-requests → (models/train) → experiments → jobs 대기
→ unlearning(M1, M2, M3, M4) → jobs 대기 → metrics / history / samples / predictions
→ holdout/predict → jobs 대기 → holdout/evaluate → export
```

---

### 1. `GET /api/datasets`

```json
{
  "items": [
    { "id": "cifar10", "code": "D1", "name": "CIFAR-10", "num_classes": 10,
      "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
      "image_shape": [3, 32, 32], "purpose": "기본 모델 및 Unlearning 검증", "level": "20~100%",
      "url": "https://docs.pytorch.org/...", "official_sizes": {"train": 50000, "test": 10000}, "supported": true },
    { "id": "svhn", "code": "D2", "...": "..." },
    { "id": "cifar100", "supported": false },
    { "id": "aegis2", "supported": false }
  ],
  "source": "torchvision"
}
```

### 2. `GET /api/datasets/{id}/summary`

원본 클래스 분포와 이 데이터셋으로 만든 분할·삭제 요청 목록. (torchvision 모드에서 첫 호출 시 다운로드가 일어날 수 있음)

```json
{
  "dataset": { "id": "cifar10", "...": "..." },
  "source": "torchvision",
  "official": { "train": {"count": 50000, "class_counts": [5000, 5000, "..."]},
                "test":  {"count": 10000, "class_counts": [1000, "..."]} },
  "splits": [ { "id": "cifar10-seed21", "seed": 21,
                "counts": {"train": 10000, "validation": 2000, "public_test": 2000, "holdout": 500},
                "class_counts": {"train": [1000, "..."], "...": "..."}, "validation_passed": true } ],
  "deletion_requests": [ { "id": "cifar10-seed21-S1-seed21", "scenario": "S1", "episode": 500, "base": 9500,
                           "validation_passed": true } ]
}
```

### 3. `POST /api/splits/generate`

요청:
```json
{ "dataset": "cifar10", "seed": 21 }
```
`config`로 클래스당 개수를 바꿀 수 있습니다 (기본: train 1000, validation 200, public_test 200, holdout 50).

응답 `201`:
```json
{
  "id": "cifar10-seed21", "dataset": "cifar10", "seed": 21, "source": "torchvision",
  "config": { "train_per_class": 1000, "validation_per_class": 200, "public_test_per_class": 200, "holdout_per_class": 50 },
  "counts": { "train": {"count": 10000, "class_counts": [1000, "..."]}, "validation": {"count": 2000, "...": "..."},
              "public_test": {"count": 2000}, "holdout": {"count": 500} },
  "files": { "train_labels": "splits/cifar10-seed21/labeled/train_labels.csv", "split_manifest": "...",
             "holdout_inputs": "...", "holdout_labels": "...", "dataset_manifest": "..." },
  "content_hash": "3f1c...",
  "validation": {
    "no_overlap": true, "overlap_counts": {"train&validation": 0, "...": 0},
    "counts_match": true, "train_val_from_official_train": true, "test_holdout_from_official_test": true,
    "reproducible": true, "passed": true
  },
  "synthetic": false
}
```
같은 데이터셋·시드로 다시 호출하면 같은 ID에 덮어쓰고, 이전 결과와 해시를 비교해 `validation.reproducible`에 기록합니다 (첫 생성 시에는 `null`).

### 4. `GET /api/splits/{id}`

3번 응답과 같은 형식. `?set=train|validation|public_test&limit=100&offset=0`을 붙이면 이미지 목록이 추가됩니다. **Holdout 정답은 API로 제공하지 않습니다.**

```json
{ "...": "...",
  "images": { "set": "train", "total": 10000, "limit": 2, "offset": 0,
              "items": [ {"image_id": "cifar10-train-00011", "label": 9, "image_url": "/api/images/cifar10-train-00011.png"} ] } }
```

### 5. `POST /api/deletion-requests`

요청:
```json
{ "split_id": "cifar10-seed21", "scenario": "S2", "seed": 21, "target_class": 3 }
```
- `S1` Balanced Random: 클래스마다 50장, 총 500장 (`target_class` 무시)
- `S2` Class-Concentrated: `target_class`(기본 3)에서 500장, 나머지 500장은 Base에 유지

응답 `201` (6번과 같은 형식, `images` 제외)

### 6. `GET /api/deletion-requests/{id}`

`?role=episode|base&limit=100&offset=0`

```json
{
  "id": "cifar10-seed21-S1-seed21", "split_id": "cifar10-seed21",
  "scenario": "S1", "scenario_name": "Balanced Random", "seed": 21, "target_class": null,
  "counts": { "train": 10000, "base": 9500, "episode": 500,
              "class_counts": { "base": [950, 950, "..."], "episode": [50, 50, "..."] } },
  "files": { "forget_requests": "deletion_requests/cifar10-seed21-S1-seed21/forget_requests.csv" },
  "content_hash": "e583...",
  "validation": { "no_overlap": true, "union_equals_train": true, "episode_is_500": true,
                  "reproducible": null, "passed": true },
  "images": { "role": "episode", "total": 500, "limit": 2, "offset": 0,
              "items": [ {"image_id": "cifar10-train-00011", "label": 9, "role": "episode",
                          "image_url": "/api/images/cifar10-train-00011.png"} ] }
}
```
`counts.class_counts`는 V1의 클래스별 Base/Episode Stacked Bar에 그대로 쓰면 됩니다.

### 7. `POST /api/models/train` ⚠️

```json
{ "deletion_request_id": "cifar10-seed21-S1-seed21", "name": "base-cnn", "kind": "base",
  "config": { "epochs": 5, "lr": 0.001, "batch_size": 50, "seed": 21 } }
```
`deletion_request_id`가 있으면 Base 9,500장으로, 대신 `split_id`를 주면 Train 10,000장으로 학습합니다. 응답 `202`: `{ "model": {...}, "job": {...} }`

### 8. `GET /api/models/{id}` ⚠️

```json
{
  "id": "model_ab12cd34ef", "name": "base-cnn", "kind": "base",
  "split_id": "cifar10-seed21", "deletion_request_id": "cifar10-seed21-S1-seed21",
  "config": { "epochs": 5, "optimizer": "adam", "lr": 0.001, "batch_size": 50, "seed": 21, "architecture": "cnn_baseline" },
  "status": "succeeded", "job_id": "job_...", "checkpoint_path": "runs/models/model_ab12cd34ef/checkpoint.json",
  "config_hash": "9d0e...",
  "metrics": { "history": [ {"epoch": 1, "train_loss": 2.01, "val_acc": 0.5} ], "final_val_acc": 0.70,
               "train_time_sec": 62.5, "n_train": 9500 },
  "mock": true
}
```

### 9. `POST /api/experiments` ⚠️

Early 또는 Late 학습과 그에 대응하는 Reference(R_early / R_late)를 함께 실행합니다. 끝나면 M0(Original) 결과가 자동으로 만들어집니다.

```json
{ "deletion_request_id": "cifar10-seed21-S1-seed21", "schedule": "early", "seed": 21,
  "base_model_id": "model_ab12cd34ef", "name": "S1-early" }
```
응답 `202`: `{ "experiment": {...}, "job": {...} }`

### 10. `GET /api/experiments/{id}`

```json
{
  "id": "exp_96d23b496f", "name": "S1-early", "split_id": "cifar10-seed21",
  "deletion_request_id": "cifar10-seed21-S1-seed21", "base_model_id": null,
  "schedule": "early", "seed": 21, "config": { "lr": 0.0003, "steps": 200, "batch_size": 50, "optimizer": "adam" },
  "status": "succeeded", "job_id": "job_...",
  "result": {
    "runs": { "early": {"steps": 200, "episode_exposures": 2000}, "r_early": {"steps": 200, "episode_exposures": 0} },
    "schedule_checks": { "episode_each_4_times": true, "no_episode_in_base_batches": true, "total_steps_200": true,
                         "batch_size_50": true, "reference_episode_exposures_0": true },
    "checkpoint_steps": [0, 40, 100, 160, 200], "original_run_id": "ul_..."
  },
  "unlearning_runs": [ { "id": "ul_...", "method": "M0", "method_name": "Original", "params": {}, "status": "succeeded" } ],
  "mock": true
}
```

### 11. `GET /api/jobs/{id}`

3절 참고.

### 12. `POST /api/unlearning` ⚠️

```json
{ "experiment_id": "exp_96d23b496f", "method": "M2", "params": { "steps": 50, "lr": 0.0001 } }
```
| method | 이름 | 기본 params |
|---|---|---|
| M0 | Original | `{}` |
| M1 | Memory Deletion | `{}` |
| M2 | Retain Fine-tuning | `{"steps": 50, "lr": 0.0001}` |
| M3 | Rollback + Replay | `{}` |
| M4 | Student Improvement | `{"strategy": "A", "steps": 50, "lr": 0.0001}` |

응답 `202`: `{ "unlearning_run": {...}, "job": {...} }`. 완료 후 `GET /api/unlearning/{id}`의 `result`에 지표, 비용, `mia_roc`, `memory_bank_episode_count`(M1 이상이면 0)가 들어갑니다.

### 13. `GET /api/experiments/{id}/metrics` ⚠️

`?method=M2`로 필터, `?include_roc=1`이면 MIA ROC 곡선 점(`mia_roc: [{fpr, tpr}]`) 포함. 열은 `metrics.csv`와 같습니다.

```json
{
  "experiment_id": "exp_96d23b496f",
  "items": [ {
    "experiment_id": "exp_96d23b496f", "unlearning_run_id": "ul_d9a6aa53ed", "method": "M2",
    "schedule": "early", "dataset": "cifar10", "seed": 21,
    "forget_acc": 0.644, "retain_acc": 0.8089, "test_acc": 0.5655,
    "forget_loss": 1.3295, "retain_loss": 1.0054, "test_loss": 1.4966,
    "gap_forget": 0.2147, "gap_retain": 0.1778, "gap_test": 0.1812,
    "mia_auc": 0.558, "runtime_sec": 9.313, "grad_updates": 50, "checkpoint_mb": 1.1,
    "class_acc": [0.535, 0.585, 0.595, 0.545, 0.54, 0.54, 0.605, 0.555, 0.57, 0.585],
    "mock": true, "created_at": "...", "method_name": "Retain Fine-tuning"
  } ],
  "mock": true
}
```
- `gap_*`: Reference 대비 평균 Prediction Gap (명세서 10.2)
- `mia_auc`: Loss 기반 MIA ROC-AUC (S1: Episode 500 ↔ Public Test 500, S2: 클래스 3의 200 ↔ 200)
- `class_acc`: Public Test 클래스별 정확도

### 14. `GET /api/experiments/{id}/history` ⚠️

```json
{
  "experiment_id": "exp_96d23b496f", "schedule": "early", "reference_run": "r_early", "status": "succeeded",
  "timeline": {
    "early":   [ {"phase": "E", "start_step": 1, "end_step": 40, "uses_episode": true},
                 {"phase": "B_core", "start_step": 41, "end_step": 200, "uses_episode": false} ],
    "r_early": [ {"phase": "B_fill", "start_step": 1, "end_step": 40, "uses_episode": false},
                 {"phase": "B_core", "start_step": 41, "end_step": 200, "uses_episode": false} ]
  },
  "checkpoint_steps": [0, 40, 100, 160, 200],
  "runs": {
    "early": [ {"step": 0, "phase": "base", "loss": 1.2, "train_acc": 0.55, "val_acc": 0.55,
                "prediction_gap": 0.0, "episode_images": 0, "checkpoint": true},
               {"step": 1, "phase": "E", "loss": 1.2019, "train_acc": 0.5512, "val_acc": 0.5212,
                "prediction_gap": 0.1283, "episode_images": 50, "checkpoint": false} ],
    "r_early": [ "... 201개 (step 0~200)" ]
  },
  "schedule_checks": { "episode_each_4_times": true, "...": true },
  "mock": true
}
```
`timeline`은 V2 Training Timeline, `runs`는 Line Chart, `checkpoint: true`는 Checkpoint Marker에 사용합니다.

### 15. `GET /api/experiments/{id}/samples` ⚠️

`?subset=forget|retain|test&method=M2(또는 run_id=)&sort=gap_desc&limit=50&offset=0`

`sort`: `gap_desc`, `gap_asc` (Reference와의 차이), `change_desc`, `change_asc` (Original 대비 변화), `confidence_asc`, `confidence_desc` (정답 확률), `image_id`

```json
{
  "experiment_id": "exp_96d23b496f", "unlearning_run_id": "ul_d9a6aa53ed", "method": "M2",
  "subset": "forget", "sort": "gap_desc", "total": 500, "limit": 1, "offset": 0,
  "mean_gap_to_reference": 0.2147,
  "items": [ {
    "image_id": "cifar10-train-16153", "label": 1, "image_url": "/api/images/cifar10-train-16153.png",
    "pred_original": 1, "pred_after": 1, "pred_reference": 1,
    "prob_true_original": 0.7514, "prob_true_after": 0.7498,
    "gap_to_reference": 0.396, "change_from_original": 0.1551, "improved": false
  } ],
  "mock": true
}
```
`improved`: Unlearning 후 Reference와의 차이가 Original보다 줄었는지 (V4 개선/악화 사례 비교).

### 16. `GET /api/predictions/{sample_id}` ⚠️

`?experiment_id=exp_...&method=M2` (또는 `run_id=`). `sample_id`는 이미지 ID입니다.

```json
{
  "sample_id": "cifar10-train-16153", "image_url": "/api/images/cifar10-train-16153.png", "label": 1,
  "subset": "forget", "experiment_id": "exp_96d23b496f", "unlearning_run_id": "ul_d9a6aa53ed", "method": "M2",
  "cnn":         { "probs": [0.0057, 0.8372, "... 10개"], "pred": 1 },
  "memory_bank": { "probs": [0.0, 0.4, 0.0, "..."], "pred": 1,
                   "neighbors": [ {"image_id": "cifar10-train-37508", "label": 6, "role": "base",
                                   "distance": 0.2063, "image_url": "/api/images/cifar10-train-37508.png"} ] },
  "final":       { "probs": [0.0046, 0.7498, "..."], "pred": 1, "weights": {"cnn": 0.8, "memory_bank": 0.2} },
  "original":    { "probs": ["..."], "pred": 1 },
  "reference":   { "probs": ["..."], "pred": 1 },
  "gap_to_reference": 0.396, "gap_original_to_reference": 0.3909,
  "mock": true
}
```
`neighbors`는 k=5, 자기 자신은 제외됩니다. M1 이상이면 Episode 이웃이 나오지 않습니다. `final = 0.8 × cnn + 0.2 × memory_bank`는 실제 계산입니다.

### 17. `POST /api/holdout/predict` ⚠️

```json
{ "split_id": "cifar10-seed21", "model_id": "model_...", "unlearning_run_id": "ul_..." }
```
(`model_id`, `unlearning_run_id`는 선택) 모델·설정 해시를 먼저 기록(`frozen_at`)하고, **holdout_inputs.csv만 읽어** 예측해 `predictions/holdout_predictions.csv`에 저장합니다.

응답 `202`:
```json
{ "holdout_run": { "id": "ho_9052990a9f", "status": "frozen", "model_hash": "...", "config_hash": "...",
                   "frozen_at": "...", "mock": true }, "job": { "id": "job_...", "status": "queued" } }
```

### 18. `POST /api/holdout/evaluate`

```json
{ "holdout_run_id": "ho_9052990a9f" }
```
저장된 예측 파일과 별도 정답 파일(`holdout_labels.csv`)을 대조합니다. 세 파일의 이미지 ID가 다르면 `409`.

```json
{
  "id": "ho_9052990a9f", "status": "evaluated", "predictions_path": "splits/cifar10-seed21/predictions/holdout_predictions_ho_9052990a9f.csv",
  "frozen_at": "...", "predicted_at": "...", "evaluated_at": "...",
  "evaluation": { "n": 500, "accuracy": 0.126, "class_acc": [0.1, "..."],
                  "confusion_matrix": [[5, 4, "..."], "..."],
                  "id_check": {"inputs_match_labels": true, "predictions_match_inputs": true},
                  "mock_predictions": true }
}
```
(MOCK 예측은 정답을 보지 않고 무작위로 만들기 때문에 정확도가 약 10%입니다.)

### 19. `GET /api/experiments/{id}/export`

ZIP 파일 다운로드. 포함 파일:

```
data/manifests/dataset_manifest.json, split_manifest.csv
data/labeled/train_labels.csv, validation_labels.csv, public_test_labels.csv
data/holdout/holdout_inputs.csv, holdout_labels.csv, holdout_log.jsonl
data/predictions/holdout_predictions*.csv
experiment/forget_requests.csv, request.json
experiment/batch_schedule.json, exposure_log.csv, checkpoint_manifest.csv
experiment/training_history.csv, metrics.csv, method_config.json
experiment/model_predictions.csv        # 명세서의 model_predictions.parquet 대신 CSV
environment.json
```

---

## 6. 팀원별 연결 방법

### B (모델·Unlearning)
1. `app/services/model_service.py`
   - `train_model()`: torch로 CNN 학습 후 `checkpoint.pt` 저장, 같은 키로 반환
   - `run_schedule()`: `batches`의 이미지 ID 순서대로 학습. Step 0/40/100/160/200에서 모델·Optimizer·난수 상태 저장
   - `predict_sample()`: 실제 CNN 확률과 Memory Bank k-NN 이웃 반환 (cosine, k=5, 자기 자신 제외)
   - `predict_holdout()`: `holdout/inputs/*.png`로 예측
   - 다 바꾸면 `MOCK = False`
2. `app/services/unlearning_service.py`의 `apply()`: M1~M4 실제 구현
3. 반환 dict의 **키 이름은 유지**해 주세요. 키를 바꾸거나 추가해야 하면 C와 먼저 맞춥니다.

이미지 ID → 원본 인덱스: `data_service.parse_image_id("cifar10-train-01234") → ("cifar10", "train", 1234)`

### A (데이터·실험 관리)
분할·삭제 요청·배치 일정은 `data_service.py`에 이미 구현되어 있습니다. 규칙을 바꿀 때는 여기서 수정하고 `pytest`로 검증하세요.

### D (프론트엔드)
- 지금 바로 모든 API를 호출할 수 있습니다 (MOCK 값도 같은 입력이면 항상 같은 값).
- CORS가 열려 있어 `localhost:5173` 등 다른 포트에서 호출 가능합니다.
- 응답의 `"mock": true`를 화면에 작은 배지로 표시해 두면, 나중에 실제 값으로 바뀐 것을 확인하기 쉽습니다.
- 이미지는 `<img src="http://127.0.0.1:5000/api/images/cifar10-train-01234.png">`

---

## 7. 팀과 맞춰야 할 것 (TODO)

- [ ] B의 실제 `metrics.csv` 열 이름이 13번 응답의 키와 같은지
- [ ] 체크포인트 파일 형식(`.pt`)과 저장 위치
- [ ] M4 개선 방향(A/B/C)이 정해지면 `DEFAULT_PARAMS["M4"]` 수정
- [ ] `model_predictions.parquet` 필요 시 pandas/pyarrow 추가
- [ ] SVHN은 클래스 불균형이라 S2 대상 클래스·분할이 가능한지 확인 (부족하면 400 에러)
- [ ] 작업 큐: 현재 스레드 풀(1개). 학습이 길어지면 RQ/Celery 또는 별도 프로세스로 교체 (`app/jobs.py`의 `submit()`만 수정)
