# A Step 2 평가·검증 인터페이스

이 패키지는 모델을 학습하거나 M1을 수행하지 않는다. B가 전달한 실제 결과를 검증·집계한다. 실행 순서는 [A Step 2 안내](../docs/A_STEP2_GUIDE.md), 데이터/필드 명세는 [공통 계약](../contracts/README.md)을 따른다. Flask·DB를 import하지 않으며 torch는 state_dict 비교 때만 사용한다.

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

이유·입력 해시·실제 모델/체크포인트 문맥·loss floor·coverage는 `metrics/evaluation_report.json`에 보존한다. 이 단계에서 Reference/MIA 실제 계산은 구현하지 않았다.

## 검증 범위

벡터 크기와 값만으로 실제 고정 Base CNN에서 추출됐음을 인증할 수 없다. report는 `scope=artifact_contract_validation`, `features_source_provenance_verified=false`를 명시한다. 쿼리 특징이 없으면 가장 가까운 이웃을 다시 계산하지 않으므로 `nearest_neighbors_recomputed=false`다. 연구 모델의 출처, C의 자원 등록, UUID 발급/등록 일치 여부, 실제 웹 표시 비교는 별도 역할의 증거가 필요하다.

작은 예제는 `run_mode=mock`과 명시적 memory_base_per_class/memory_episode_count를 사용한다. 연구는 해당 override 자체를 거부한다. JSONL fixture의 성공을 정식 Parquet 보존·실파일 검증이나 실제 연구 Step 2 전체 완료로 기록하지 않는다.

## 다른 브랜치의 NPZ·체크포인트 연결

`evaluation.step2.evaluate_backend`는 저장된 NPZ를 확률 전용 범위로 읽는다. 정확한 A 메모리 선정·라벨·coverage·전후 확률을 검사하지만, 기록되지 않은 이웃은 생성하지 않는다. 보고서는 S2-06/07 BLOCKED와 최근접 미검증을 명시한다.

`evaluation.step2.export_backend_predictions`는 외부 팀의 SpecCNN과 tensor-only checkpoint를 CPU로 읽어 canonical bank, 전체 평가 JSONL, query features를 생성한다. 모델을 학습하거나 메모리를 삭제하지 않는다. 출력은 기존 evaluate/validate-predictions/verify-m1에 사용할 수 있다.

두 경로는 config와 준비 metadata에 `memory_selection_policy="backend_numpy_v1"`을 명시해야 한다. bank의 `neighbor_policy="backend_numpy_v1"`은 float32·bank 행 순서 동률 규칙을 뜻하며, 기본 A의 거리/ID 순서는 그대로다. 새 API의 반올림된 JSON은 확률 평가 입력으로 사용하지 않는다. [전체 연결 절차](../docs/A_STEP2_BRANCH_COMPATIBILITY.md)에 함수 입력·명령·출력·검증 범위를 정리했다.
