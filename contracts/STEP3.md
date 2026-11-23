# Step3 추가 계약과 변경 이력

2026-11-14: Step2의 기존 함수·CSV·예측 계약은 그대로 두고 아래 공개 경로를 추가했다. 스키마는 팀 규격 v1.1을 유지한다. 팀 API나 DB migration은 추가하지 않았다. C가 파일을 내부 경로로 해석하고 결과를 자원 ID로 등록한다.

## 공개 호출

```python
from data_pipeline.step3 import build_schedule, import_backend_schedule, load_schedule, iter_plan_rows, validate_exposure
from evaluation.step3 import prepare_mia_samples, evaluate, validate_rollback_predictions
```

생성·검증 worker는 config, inputs, output_dir, on_progress=None을 받는다. read helper는 파일/객체만 반환한다. config.operation은 build_schedule/prepare_data/evaluate 중 해당 작업을 사용한다. 성공은 상대 artifact 경로와 실측 비용, 실패는 ProjectError(code,message,details)다.

| 작업 | 필수 inputs |
|---|---|
| build_schedule | preparation_dir |
| import_backend_schedule | preparation_dir, batches |
| prepare_mia_samples | preparation_dir |
| validate_exposure | preparation_dir, schedule, exposure_log; config.schedule_name |
| evaluate | preparation_dir, before_predictions, after_predictions, reference_predictions, mia_samples |
| validate_rollback_predictions | preparation_dir, after_predictions, reference_predictions |

기본 config는 기존 dataset/version/seed/scenario/mode와 출처·메모리 프로필을 사용한다. evaluate와 Rollback에는 history/method/model_variant/comparison_group_id/reference_policy 및 모델/context 바인딩이 추가된다. nested evaluation.reference_policy/prediction_types/mia_prediction_types/extra_reference_policies를 지원하고 flat 값과 충돌하면 거부한다.

## 일정 JSON

`schedules/batch_schedule.json`의 groups는 B_core/B_fill/E/FT별 배치 ID 배열이다. plans는 early/late/reference_early/reference_late/replay_early/replay_late/finetune별 `{step,batch_group,batch_index}` 목록이다. group_sha256/plan_sha256/schedule_sha256와 원본 준비 해시를 보존한다. 알고리즘·반복·checkpoint 정책·RNG는 [실행 안내](../docs/A_STEP3_GUIDE.md)에 정의했다. B는 이 파일을 직접 소비하여 순서를 보존한다.

실노출 CSV의 정확한 열은 step,batch_position,sample_id,role이다. 위치는0부터이며 role은base/episode다. 일정을 소비하는 load_schedule은 자기 해시 외에 연구 수량·역할·계획·seed 재생성·저장 시점도 검사한다. 그래도 해시가 학습 출처 서명은 아니므로 validate_exposure에서 준비 자료에 다시 바인딩한다.

## MIA JSON

mia/mia_samples.json은 조건·선정 정책·seed/purpose·준비 해시·`samples`·counts·의미 해시를 담는다. samples 원소는 sample_id,eval_set,member,label이다. member는 정수0/1, eval_set은forget/public_test다. 함께 있는 CSV와 sampling_report의 물리 해시·내용·행 순서도 검사한다. JSON만 전달해도 정확한 정책으로 재추출해 검증한다.

mock 전용 축소 키는 schedule_sizes, mia_samples_per_class(S1), mia_samples_per_group(S2)다. research에서는 이 키 자체를 거부한다. 모델·방법·이력이 바뀌어도 같은 준비·seed·시나리오의 MIA ID는 유지한다.

## 평가 문맥과 정책별 결과

before_context/after_context/reference_context 각각에는 experiment_id,model_id,checkpoint_id,phase,step,memory_bank_id,feature_pipeline_id가 필요하다. 원본 파일의 각 행과 정확히 대조한다. before는 original_model_id, after는 model_id, reference는 reference_model_id와 바인딩된다. 선택적 문맥 필드를 추가하면 그것도 대조한다.

extra_reference_policies를 지정하면 inputs.extra_reference_predictions={policy:path}, config.extra_reference_contexts={policy:context}가 정확히 대응해야 한다. 추가 Reference 비용은 extra_reference_costs에 별도로 줄 수 있다. 출력은 references/{policy}/이며 기본 정책과 섞지 않는다. reference_comparisons.json이 각 지표·보고서·Reference 문맥을 연결한다.

metrics/metrics.csv는 after, before_metrics.csv와 reference_metrics.csv는 각각 별도다. 모두 기존16열을 유지한다. MIA의 eval_set은 두 집합 비교임을 나타내는 forget_vs_public_test다. 샘플별 비교/score/ROC는 별도 CSV에 모든 문맥을 보존한다. 정식 비교에서도 데이터/확률 산출물 검증과 실제 학습·상태 복원·웹 동작 증명을 구분한다.

## 다른 파트가 제공할 항목

- B: 같은 Base에서 시작한 Original/Reference, 계획을 실제로 소비한 노출 로그, 체크포인트·Optimizer·난수 상태, FT/Replay 예측, 실측 비용.
- C: 실행 자원·조건·해시·시점 보존, 안전한 내부 경로 해석, 작업 상태·실패 처리, 이 worker 호출과 결과 등록.
- D: metrics.csv/비교 샘플/score·ROC를 context와 reference_policy 기준으로 구분해서 표시. null과 미검증을0으로 바꾸지 않음.

대상 기능의 구현·범위·재현 예제는 [A Step3 안내](../docs/A_STEP3_GUIDE.md)와 테스트를 함께 따른다. 모델/Reference가 없는 상태에서 정식 연구 PASS를 반환하는 API를 제공하지 않는다.

## 2026-11-15: 최신 backend 일정 프로필

기존 A 일정은 schedule_profile을 생략하거나 a_python_v1으로 선택한다. 새 backend_history_numpy_v1은 현재 main의 history.make_batches와 같은 **단일 NumPy default_rng(seed)** 소비 순서다. 기존 A의 목적별 SHA seed/Python Random 방식과 구분한다. 두 방식이 요구 수량을 만족해도 같은 배치를 생성한다는 뜻은 아니다.

backend 프로필은 정렬 Base를 섞고 core를 선택한 뒤, 남은 Base와 core 중 추가 표본으로 fill을 구성해 다시 섞는다. 같은 RNG로 Episode의 네 순회, FT용 retain 표본을 이어서 선택한다. 저장할 때 backend의 retain 그룹을 A의 FT에 대응시킨다. 정식200Step의 규칙과 Episode500개의4회 노출, Reference 미노출 검사는 유지한다. backend가 기본 크기 mock을 실행하는 경우에도 저장 시점0/40/100/160/200을 보존한다.

### 저장된 batches.npz 가져오기

`import_backend_schedule(config, inputs, output_dir, on_progress=None)`의 config.operation은 build_schedule, schedule_profile은 backend_history_numpy_v1이어야 한다. 입력 batches는 `.npz` 파일 경로다. 허용 키는 B_core/B_fill/E/retain 네 개이고 배열은 정확한 크기의2차원 문자열이다. pickle/object 배열, 다른 키·shape·모르는 ID·재정렬된 배치를 거부한다. source ID와 canonical ID는 준비 파일의 명시적 별칭으로만 해석한다.

모든 ID·위치를 같은 seed/준비 자료에서 독립 재생성한 backend 일정과 비교한다. 단순 형식 변환이 아니다. 출력은 기존 schedules/batch_schedule.json, schedules/schedule_report.json과 schedules/backend_import_report.json이다. 일정 자체는 build-schedule 결과와 같고 가져오기 출처·원본 SHA·별칭 수는 별도 보고서에 남긴다.

### backend 다중 조건 노출 CSV

exposure_profile=backend_history_v1은 다음 열 순서를 요구한다.

```text
condition,step,batch_set,position,sample_id
```

파일은 early → late → r_early → r_late의 네 블록을 포함한다. A에서는 r_early/r_late를 reference_early/reference_late에 대응시킨다. position은0부터이며 E는 Episode, B_core/B_fill은 Base다. 한 조건을 선택해 보고하더라도 다른 세 조건의 누락·오염·순서 변경을 무시하지 않는다. 기본 A의 네 열짜리 단일 조건 로그는 exposure_profile=a_v1이며 기존 동작을 유지한다.

backend의 현재 파일에는 finetune이나 replay 실행 로그가 없으므로 그 파일을 해당 작업의 실행 증거로 받지 않는다. 현재 backend의 write_exposure_log는 계획에서 행을 생성한다. 내용이 계획과 같아도 실제 학습 실행을 인증하지 않으며 보고서는 training_execution_provenance_verified=false를 기록한다.

### 확인한 범위

main `133094c`의 실제 make_batches와 write_exposure_log를 호출하여 CIFAR-10/SVHN × seed21/42 × S1/S2의8조건을 검사했다. NPZ 네 그룹의 모든 ID와 배열 내부 순서, 네 조건의 전체 로그가 A 변환·검증을 통과했다. 기존 A Python 일정 파일도 같은8조건에서 이전 바이트가 유지됐다. 이 검사는 계획·저장 로그 계약이며 모델 학습·checkpoint 복원 검증은 아니다. 작성자 로컬 기록은 a_step3_compat_20261115/evidence/schedule/results.json이고 원본 데이터·큰 결과 파일은 저장소에 포함하지 않는다.
