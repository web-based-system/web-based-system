# DB 설명서 (SQLite)

- 파일: `backend/instance/pipeline_api.db` (git 제외). 다른 DB 는 환경 변수 `DATABASE_URL=sqlite:///경로` 로 지정합니다.
- 표는 서버가 켜질 때 `db.create_all()` 로 만들어집니다 (`app.py` + 각 `*_api.py` 의 `register()`).
- **요약·상태만 DB 에** 두고, 큰 파일(분할 CSV, 체크포인트, 확률, 결과 JSON)은 `data/`, `artifacts/` 에 저장합니다.
  DB 행에는 그 파일의 위치나 SHA-256 이 들어갑니다.
- 시각은 모두 UTC. ID 는 `접두사_` + UUID(16진수 32자).
- 서버가 켜질 때 `queued`/`running` 인 작업은 이어서 할 수 없으므로 `failed (server_restarted)` 로 바뀝니다.

## 관계

```
split ─┬─< deletion_request ─┬─< trained_model ─< unlearning_run
       │                     └─< experiment ─┬─< experiment_run
       │                                     ├─< ablation_run  (+ unlearning_method)
       │                                     └─< holdout_finalization ─< holdout_prediction
       │                                                               └─< holdout_evaluation
job : 학습·실험·Unlearning·Ablation·확정 작업 하나마다 한 행 (target_id 로 위 표의 행을 가리킴)
library_item / library_split_nickname : 저장소 화면의 닉네임·자동 이름
public_baseline : B0 공개 Baseline 결과 (학생 모델과 분리 저장)
```

## 표

| 표 | 만드는 곳 | 주요 열 | 설명 |
|---|---|---|---|
| `split` | `app.py` | split_id(PK), dataset_id, dataset_version, seed, data_dir, split_hash, manifest_sha256, splits(JSON), checks(JSON) | 데이터셋 하나의 분할 요약. sample_id 목록은 `data_dir/manifests/split_manifest.csv` |
| `deletion_request` | `app.py` | deletion_request_id(PK), split_id(FK), scenario(S1/S2), seed, target_class, request_hash, forget_requests_sha256, base_count, episode_count, base/episode_class_counts(JSON), checks(JSON) | 삭제 요청. Episode ID 는 `forget_requests.csv` (S2 다른 클래스는 `artifacts/deletion_requests/`) |
| `trained_model` | `app.py` | model_id(PK), job_id, split_id(FK), deletion_request_id(FK), config(JSON) | M0(Base Checkpoint). 파일 `artifacts/models/<id>/{base.pt, bank.npz, bank_after_m1.npz}` |
| `unlearning_run` | `app.py` | unlearning_id(PK), job_id, model_id(FK), method | Step 2 방식 M1 실행 (`artifacts/unlearning/<id>/`) |
| `experiment` | `app.py` | experiment_id(PK), job_id, split_id(FK), deletion_request_id(FK), run_mode(mock/research), config(JSON: seed, model_id, FT 설정, m4) | 학습 이력 실험. 파일 `artifacts/experiments/<id>/` (checkpoints, batches.npz, exposure_log.csv, predictions.npz, history.json, metrics.json) |
| `experiment_run` | `app.py` | run_id(PK), job_id, experiment_id(FK), history, method, config(JSON) | 끝난 실험에 M1~M4 를 설정 바꿔 다시 실행 (B3 등). `artifacts/unlearning/<run_id>/{row.json, predictions.npz}` |
| `job` | `app.py` | job_id(PK), operation, target_id, status(queued/running/succeeded/failed), progress(JSON), result(JSON), error(JSON), created_at, updated_at | 모든 비동기 작업의 상태 (GET /api/jobs/{id}) |
| `public_baseline` | `step4_api.py` | baseline_id(PK), name, dataset_id, scenario, history, source_url, commit_hash, metrics(JSON), cost(JSON), training_seconds, notes | B0 공개 구현 결과 |
| `unlearning_method` | `m4_api.py` | method_id(PK), name, preset(baseline/v1/v2/custom), params(JSON: older/recent 의 lr·steps·restore_best) | M4 방법 설정. 실험은 이 설정을 config.m4 로 복사해 둠 |
| `ablation_run` | `ablation_api.py` | ablation_id(PK), job_id, experiment_id(FK), method_id, history | M4 Ablation. 결과 `artifacts/ablation/<id>/result.json` |
| `holdout_finalization` | `holdout_api.py` | finalization_id(PK), job_id, experiment_id, run_id, history, method(M0~M4), model_tag, run_mode | 최종 모델 확정. `artifacts/holdout/<id>/finalization.json` (가중치·설정 해시, 재현 확인) |
| `holdout_prediction` | `holdout_api.py` | predictions_id(PK), finalization_id, path, sha256, n_samples | 정답 없이 만든 예측 파일 (`holdout_predictions_<id>.csv`, 마지막 것은 `data_dir/predictions/holdout_predictions.csv` 에도) |
| `holdout_evaluation` | `holdout_api.py` | evaluation_id(PK), finalization_id, predictions_id, result(JSON) | 정답 대조 결과. 같은 내용이 `evaluation_<id>.json` 에도 저장 |
| `library_item` | `library_api.py` | item_id(PK), kind, ref_id, split_id, deletion_request_id, nickname, auto_name, detail | 저장소 화면의 항목 이름 |
| `library_split_nickname` | `library_api.py` | split_id(PK), nickname | 분할 닉네임 (삭제 요청에도 자동으로 붙음) |

`candidate_deletion`, `candidate_run`, `ft_preset` 표가 오래된 DB 에 남아 있을 수 있습니다. 예전 코드가 만든 표로 지금 코드는 쓰지 않습니다.

## 파일 ↔ DB 일치 검사

- `tests/test_results_match.py`: 웹 API 가 보여 주는 지표·이력·최종 평가 요약이 저장 파일과 같은지, 예측 파일 SHA-256 이 DB 기록과 같은지 확인합니다.
- `backend/recompute.py`: `predictions.npz` 로 지표를 다시 계산해 `metrics.json` 과 비교합니다.
