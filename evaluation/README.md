# A Step2·Step3 평가·검증 인터페이스

> Step3는 기존 함수를 바꾸지 않고 `evaluation.step3`에 추가했다. 고정 Reference·Gap·MIA·M3 예측 비교는 [Step3 안내](../docs/A_STEP3_GUIDE.md), 최신 팀 브랜치의 NPZ·체크포인트 연결은 [브랜치 호환 안내](../docs/A_STEP3_BRANCH_COMPATIBILITY.md)를 따른다. 기존 Step2 계약은 아래에 그대로 설명한다.

이 패키지는 모델을 학습하거나 실제 M1 삭제를 수행하지 않는다. B가 전달한 결과를 검증·집계하고, 전체 평가 자료가 필요하면 외부 팀 CNN의 저장된 가중치로 추론한다. 실행 순서는 [A Step2 안내](../docs/A_STEP2_GUIDE.md), 데이터/필드 명세는 [공통 계약](../contracts/README.md)을 따른다. Flask·DB를 import하지 않으며 torch는 tensor 비교와 명시적인 모델 내보내기 경로에서 사용한다.

## 파일과 공개 함수

| 파일·함수 | 입력 → 출력 | 핵심 조건 |
| --- | --- | --- |
| `step2_validation.validate_memory_bank` | bank dict, 선정 CSV 행, config, retained_only → report | 정확한 ID·class·role, 128 유한 특징, 연구 1000+500/삭제 후1000 |
| `validate_prediction_records` | 예측 dict list, bank, 선택 context/ID/query_features → report | 확률·결합식·이웃·단일 모델 문맥·완전한 ID |
| `compare_state_dicts` | checkpoint 경로 또는 tensor mapping 2개 → 지문 report | dense tensor 키·shape·dtype·값 일치, 안전한 loader |
| `validate_m1` | 전후 bank·선정·예측·CNN → report | 새 bank ID, Episode0, Base 특징·CNN·model_probs 유지 |
| `step2_metrics.read_prediction_file` | JSON/JSONL/Parquet 경로 → dict list | 올바른 실제 파일, Parquet는 pyarrow 필요 |
| `calculate_metric_rows` | 검증된 records, `(eval_set,sample_id)->label`, config → 지표행 | 이미 검증된 입력을 ID로 결합; 공개 evaluate 권장 |
| `evaluate` | config, inputs, output_dir, on_progress → RunResult | A 준비 파일 해시, 전체 평가 명단, bank·예측 검증 후 지표 저장 |
| `step2.py` | 위 함수 재수출 | C worker의 안정적인 import 경로 |

```python
from data_pipeline.step2_data import prepare_data
from evaluation.step2 import evaluate

# config는 schema_version/run_mode/dataset/version/seed/scenario를 가진 dict다.
result = prepare_data(config, {"data_dir": data_root}, prepared_dir, on_progress)
metrics = evaluate(config, {
    "preparation_dir": prepared_dir,
    "predictions": predictions_path,
    "memory_bank": bank_path,
}, metrics_dir, on_progress)
```

`config.operation`을 제공하면 각 함수에 맞춰 prepare_data/evaluate여야 한다. `memory_state="retain_only"`는 삭제 후 bank 평가다. 모든 artifact 경로는 output_dir 상대 경로다. 기존 artifact는 덮어쓰지 않고 `ProjectError(code,message,details)`로 실패한다. 출력 여러 개를 하나의 DB/파일 트랜잭션으로 묶는 기능은 없으므로 실패한 작업 폴더는 보존하고 새 작업 폴더에서 재실행한다.

## 지표와 원자료

`evaluate`는 선택된 각 eval_set의 전체 예측과 정답 ID가 같아야 통과한다. 연구용 크기는 forget500/retain9500/validation2000/public_test2000이다. Holdout을 넣으면 거부한다. config에서 고른 eval_set만 평가할 수 있지만 그 집합 안에서 일부 샘플만 생략할 수 없다. 단일 파일의 experiment/model/checkpoint/phase/step/bank/feature 문맥을 섞지 않는다. 준비 메타데이터의 필수 SHA-256도 직접 worker 진입점에서 검사한다.

출력 `metrics/metrics.csv`는 세 prediction_type(model/knn/combined)에 대해 지표별 한 행이다. 열은 정확히 다음 순서다:

```text
schema_version,run_mode,experiment_id,comparison_group_id,model_id,reference_model_id,reference_policy,eval_set,prediction_type,metric_name,class_id,value,n_samples,unit,status
```

- 전체 Accuracy: `metric_name=accuracy`, class_id 빈 값, unit=ratio.
- 클래스별 Accuracy: 같은 metric_name에 class_id 0~9. 해당 클래스가 없으면 value 빈 값, n_samples=0, status=not_applicable.
- Cross-Entropy: `-mean(log(max(P_true,1e-12)))`, 자연로그, unit=nat. 동률 argmax는 가장 작은 클래스 인덱스.
- Reference와 MIA 표본이 없는 prediction_gap/gap_reduction/mia_auc: value 빈 값/null, n_samples=0, status=pending. 0점으로 가장하지 않는다.

이유·입력 해시·모델/체크포인트 문맥·loss floor·coverage는 `metrics/evaluation_report.json`에 보존한다. 위 Step2 evaluate는 Reference/MIA를 pending으로 남긴다. 아래 Step3 evaluate는 고정 Reference와 MIA 명단을 받아 해당 지표를 실제로 계산한다.

## 검증 범위

벡터 크기와 값만으로 실제 고정 Base CNN에서 추출됐음을 인증할 수 없다. report는 `scope=artifact_contract_validation`, `features_source_provenance_verified=false`를 명시한다. 쿼리 특징이 없으면 가장 가까운 이웃을 다시 계산하지 않으므로 `nearest_neighbors_recomputed=false`다. 연구 모델의 출처, C의 자원 등록, UUID 발급/등록 일치 여부, 실제 웹 표시 비교는 별도 역할의 증거가 필요하다.

작은 예제는 `run_mode=mock`과 명시적 memory_base_per_class/memory_episode_count를 사용한다. 연구는 해당 override 자체를 거부한다. JSONL fixture의 성공을 정식 Parquet 보존·실파일 검증이나 실제 연구 Step 2 전체 완료로 기록하지 않는다.

## 다른 브랜치의 NPZ·체크포인트 연결

`evaluation.step2.evaluate_backend`는 저장된 NPZ를 확률 전용 범위로 읽는다. 정확한 A 메모리 선정·라벨·coverage·전후 확률을 검사하지만, 기록되지 않은 이웃은 생성하지 않는다. 보고서는 S2-06/07 BLOCKED와 최근접 미검증을 명시한다.

`evaluation.step2.export_backend_predictions`는 외부 팀의 SpecCNN과 tensor-only checkpoint를 CPU로 읽어 canonical bank, 전체 평가 JSONL, query features를 생성한다. 모델을 학습하거나 메모리를 삭제하지 않는다. 출력은 기존 evaluate/validate-predictions/verify-m1에 사용할 수 있다.

두 경로는 config와 준비 metadata에 `memory_selection_policy="backend_numpy_v1"`을 명시해야 한다. bank의 `neighbor_policy="backend_numpy_v1"`은 float32·bank 행 순서 동률 규칙을 뜻하며, 기본 A의 거리/ID 순서는 그대로다. 새 API의 반올림된 JSON은 확률 평가 입력으로 사용하지 않는다. [전체 연결 절차](../docs/A_STEP2_BRANCH_COMPATIBILITY.md)에 함수 입력·명령·출력·검증 범위를 정리했다.

## Step3의 세 평가 경로

다음은 서로 다른 입력·평가 범위다. 같은 출력 폴더를 재사용하지 않으며, 부분 결과를 정식 전체 결과로 표시하지 않는다.

| 공개 함수 / CLI | 입력과 원리 | 결과 범위 |
|---|---|---|
| `evaluation.step3.evaluate` / `scripts/a_step3.py evaluate` | canonical 전후·Reference JSON/JSONL/Parquet, 정확한 context, A 준비, 고정 MIA 명단 | 연구에서 전체 Forget500/Retain9500/Public Test2000. 선택적 Validation2000 |
| `import_backend_experiment` / `import-backend` | 팀 실험의 predictions.npz/history.json/metrics.json, 선택적 API metadata·재실행 폴더 | full precision canonical 확률 변환. 현재 backend의 Retain은1000개라는 제한을 보존 |
| `evaluate_backend_subset` / `evaluate-backend` | 위 원자료와 사전 고정 MIA 명단 | 저장된 Forget/Retain-bank/Public Test만 평가. 지표의 eval_set을 **retain_bank**로 분리 |
| `export_backend_step3` / `export-backend` | 실제 각 모델의 체크포인트, Base 체크포인트·bank, 원본 이미지, 외부 cnn.py | 전체 코호트를 추론해 엄격한 evaluate에 전달할 A 자료 생성 |

변환·부분 평가는 `scope=backend_saved_subset`이다. 현재 팀 파일의 Retain1000은 메모리 Base 선정 명단과 정확히 대조한다. 이름을 Retain9500으로 바꾸거나 누락 예측을 채워 넣지 않는다. 전체 연구 evaluate의 coverage 조건은 그대로이며1000개를 넣으면 실패한다.

### 저장된 팀 실험을 먼저 확인하기

```powershell
$pythonExe = '.\.venv\Scripts\python.exe'
$cfg = 'configs/a_step3_backend/saved_experiment.json'
$prepared = 'artifacts/my_backend_preparation'
$experiment = 'C:\team_project\artifacts\experiments\exp_actual'
& $pythonExe scripts/a_step3.py import-backend --config $cfg `
  --preparation-dir $prepared --experiment-dir $experiment `
  --output-dir artifacts/step3_import
& $pythonExe scripts/a_step3.py evaluate-backend --config $cfg `
  --preparation-dir $prepared --experiment-dir $experiment `
  --mia-samples artifacts/my_mia/mia/mia_samples.json `
  --output-dir artifacts/step3_saved_subset
```

예제 config의 source_experiment_id/source_base_model_id는 실제 팀 실험·Base 모델 ID로 바꾼다. history/method/reference_policy/model_variant/comparison_group_id도 명시한다. `--experiment-metadata`에 완료된 실험의 API 응답 JSON을 제공하면 source ID·mode·seed·분할/삭제 요청을 추가 대조한다. `--rerun-unlearning-dir`은 row.json과 재실행 predictions.npz를 함께 읽는다. 추가 Reference 정책은 각각 별도 config·출력 폴더로 변환한다.

부분 평가의 `metrics/metrics.csv`는 after, before_metrics.csv/reference_metrics.csv는 전후·Reference를 분리한다. 샘플별 TV Gap/Reduction, 손실, MIA 점수·ROC도 저장한다. backend의 반올림된 metrics.json 수치를 재사용하지 않고 NPZ 확률과 A의 ID별 정답으로 계산한다. 모델·체크포인트·bank ID는 변환 파일 해시에서 만든 문맥 식별자이며 C의 실제 등록 자원 ID나 학습 출처 증명이 아니다.

### 전체 코호트 내보내기와 안전한 체크포인트 읽기

전체 내보내기는 **분류 CNN**과 **검색 특징 CNN**을 구분한다. 각 상태의 분류 확률은 그 상태의 모델로 계산하지만, 모든 kNN query 특징은 같은 고정 Base CNN으로 추출한다. after·Reference에는 평가용 retain-only bank를 사용한다. 실제 삭제 작업을 대신 실행했다는 의미는 아니다.

`step3_checkpoint.load_tensor_state`는 항상 `weights_only=True`로 읽는다. tensor_only가 기본이고, 팀의 `{model,optimizer,torch_rng,numpy_rng,condition,step,batch_sets}` 파일은 checkpoint_profile=backend_history_v1을 명시한다. 그때만 기존 NumPy RNG 배열에 필요한 제한된 타입을 허용하고, 알 수 없는 global은 거부한다. weights_only=False로 재시도하지 않으며 Optimizer/RNG 상태를 복원하지 않는다. 외부 cnn.py는 별도로 선택한 로컬 모델 정의 코드로 실행된다.

현재 팀 backend는 M2/M3 실행 뒤 최종 가중치와 M2 FT Reference 가중치를 저장하지 않는다. 저장 NPZ의 부분 평가는 가능하지만, 그 파일들만으로 전체 코호트 재추론은 불가능하다. 정확한 모델 상태를 B가 제공해야 하며 A는 Reference·Original을 대용으로 넣거나 재학습하지 않는다. M1은 CNN이 동일하므로 before 체크포인트를 after에도 사용할 수 있다.

필수 옵션 전체와 단계별 명령, 출력 파일, 서로 다른 MIA/Reference 정책을 구별하는 방법은 [A Step3 브랜치 호환 안내](../docs/A_STEP3_BRANCH_COMPATIBILITY.md)에 있다.

### B 독립 모듈의 공통 JSON/Parquet 경로

검토 중 추가된 B-STEP2는 full_bank.json과 canonical Parquet, model_state_dict 체크포인트를 사용한다. Parquet는 기존 read_prediction_file/evaluate가 직접 읽는다. 새 전체 추론은 bank_profile=canonical_v1, model_profile=b_step2_base_cnn_v1을 명시해 base_cnn.py의BaseCNN을 불러올 수 있다. bank에 있는 checkpoint/preparation 해시는 원본 파일과 대조한다. 검색은 공통 거리/sample_id 규격이며 main의 float32·bank행 순서와 구분한다. 기본 main 경로의 결과를 바꾸지 않는다.

B의 Step2 Base/M1만으로 Step3 이력이 생기지 않는다. 실제 추가 학습한 상태를 전달받은 뒤 전체 Step3 비교를 수행한다. 저장된8조건 Colab 결과는 이 브랜치 Git에 없으며 전달 기록을 재검증 완료로 표시하지 않는다. [B 모듈 단계별 사용법](../docs/branches/b-step2/README.md)을 따른다.
