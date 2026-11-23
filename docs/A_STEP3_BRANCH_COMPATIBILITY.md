# A Step3와 팀 브랜치의 연결 원리·실행 순서

이 문서는 2026-11-15의 로컬 A Step3를 기준으로 한다. 최신 main의 팀 Step3는 NumPy 배치·다중 조건 노출 CSV·실험 NPZ를 저장한다. A는 이 파일을 명시적인 프로필로 읽는다. 원본 파일이나 기존 A 기본 정책을 수정해서 다른 실행처럼 만들지 않는다.

## 1. 어떤 경로를 사용할지 선택

| 사용하려는 자료 | A의 경로 | 검증 가능한 범위 |
|---|---|---|
| 기존 원격 KIMJUNHYUK의 Step2 준비·bank·예측 | 기존 scripts/a_step2.py와 Step3 기본 경로 | 기존 형식을 유지. 새 팀 실험과 같다고 자동 가정하지 않음 |
| main의 backend/history.py 배치·노출 로그 | backend_history_numpy_v1 일정, backend_history_v1 노출 | 원본 seed·ID·배치·조건별 전체 행과 대조 |
| main의 Step3 저장 probabilities NPZ | import-backend / evaluate-backend | 저장된 부분 코호트. Retain은 메모리 Base1000개 |
| 실제 Base/Original/Reference·방법별 체크포인트 | export-backend → evaluate | 원본 이미지로 전체 Retain9500과 나머지 코호트를 새로 추론 |
| LSY의 Step1 export | source_profile=lsy_step1로 A 준비 후 동일 공개 함수 | 원본 ID·Episode를 보존. LSY 서버 자체의 DB 문제를 고치는 기능은 아님 |

브랜치 전체 설명은 [프로젝트 README](../README.md)를, A의 일반 Step3 규격은 [기본 안내](A_STEP3_GUIDE.md)와 [공통 계약](../contracts/STEP3.md)을 함께 읽는다. 과거 백업 브랜치의 테스트 성공을 새 API의 전체 구동 증거로 사용하지 않는다.

## 2. 네 가지 프로필은 서로 다른 조건이다

| 설정 | 기본 A | 팀 backend 연결 |
|---|---|---|
| source_profile | pipeline_v1 | pipeline_v1, 또는 명시적인 LSY 입력인 lsy_step1 |
| memory_selection_policy | a_python_v1 | backend_numpy_v1: 원본 Train 행 순서로 NumPy 표집 |
| schedule_profile | a_python_v1 | backend_history_numpy_v1: history.make_batches와 같은 단일 NumPy RNG |
| exposure_profile | a_v1 | backend_history_v1: condition/step/batch_set/position/sample_id CSV |
| checkpoint_profile | tensor_only | backend_history_v1: model 키와 NumPy RNG를 포함한 팀 파일 |

메모리 선정과 추가 학습 일정의 RNG는 별개다. backend 메모리와 연결했다고 일정까지 자동으로 NumPy 방식으로 바뀌지 않는다. 준비 파일과 config의 dataset/version/seed/scenario/mode·출처·메모리 프로필은 일치해야 한다. 기존 기본 A 정책은 유지하며 설정을 바꾸어 이전 산출물을 덮어쓰지 않는다.

## 3. 준비 폴더와 출처 설정

모든 명령은 로컬 저장소 루트의 PowerShell 기준이다. 실제 Python·원본·팀 프로젝트 경로를 지정한다. `configs/a_step3_backend`의 JSON은 형식 예제이며 replace/예제 ID를 실제 ID로 바꿔야 한다.

```powershell
$pythonExe = '.\.venv\Scripts\python.exe'
$dataCfg = 'configs/a_step3_backend/data_backend.json'
$savedCfg = 'configs/a_step3_backend/saved_experiment.json'
$prepared = 'artifacts/a_step3/cifar10_seed21_S1_backend'
$experiment = 'C:\team_project\artifacts\experiments\exp_actual'
& $pythonExe scripts/a_step2.py prepare --config $dataCfg `
  --data-dir data --output-dir $prepared
```

이미 일치하는 A 준비 폴더가 있으면 그 폴더를 재사용한다. 원본 data를 덮어쓰지 않는다. Step3의 saved config에는 source_experiment_id, source_base_model_id, comparison_group_id, history, method, model_variant, reference_policy가 필요하다. 실제 실험은 GET /api/experiments/{id}에서 원래 Base 모델·mode·seed·source split/삭제 요청을 확인한다.

## 4. 팀 배치를 가져오고 전체 노출 로그를 대조

```powershell
& $pythonExe scripts/a_step3.py import-backend-schedule --config $dataCfg `
  --schedule-profile backend_history_numpy_v1 `
  --preparation-dir $prepared --batches "$experiment/batches.npz" `
  --output-dir artifacts/a_step3/imported_plan
& $pythonExe scripts/a_step3.py validate-exposure --config $dataCfg `
  --schedule-profile backend_history_numpy_v1 --exposure-profile backend_history_v1 `
  --preparation-dir $prepared `
  --schedule artifacts/a_step3/imported_plan/schedules/batch_schedule.json `
  --schedule-name early --exposure-log "$experiment/exposure_log.csv" `
  --output-dir artifacts/a_step3/exposure_check
```

batches.npz는 B_core/B_fill/E/retain의 정확한 2차원 문자열 배열이어야 한다. retain 그룹은 A의 FT로 대응시킨다. 원본 ID를 준비 map으로 해석하고 같은 seed의 NumPy 알고리즘으로 다시 만든 결과와 행 순서까지 같아야 한다. 학습 전에 새 일정을 만들려면 build-schedule에 같은 schedule-profile을 지정한다.

팀 exposure CSV는 early/late/r_early/r_late 네 조건을 함께 저장한다. r_early/r_late는 A의 reference_early/reference_late에 대응한다. A는 선택한 한 조건만 보고 나머지 오류를 무시하지 않고 네 조건의 전체 Step·배치 그룹·위치·ID를 검사한다. 기본 A의4열 CSV는 a_v1로 계속 읽는다.

현재 팀 backend의 write_exposure_log는 학습 전에 계획을 파일로 기록한다. 따라서 이 로그 대조 통과는 내용이 일정과 일치한다는 뜻이다. 실제 모델 Update가 수행됐다는 증거나 Optimizer/RNG 복원 증명으로 승격하지 않는다.

## 5. MIA 표본을 별도로 고정

```powershell
& $pythonExe scripts/a_step3.py prepare-mia --config $dataCfg `
  --preparation-dir $prepared --output-dir artifacts/a_step3/mia
```

S1은 Episode500 대 클래스 대응 Public Test500, S2는 클래스3의200 대200이다. 예측을 읽지 않고 A의 고정 RNG로 선정한다. JSON·CSV·선정 보고서와 해시를 보존한다. 실제 생성 시점이 예측보다 앞섰는지는 C의 시점 기록으로 확인한다. 다른 history/method에도 같은 준비·seed·시나리오의 표본을 사용한다.

## 6. 기존 실험 NPZ를 변환

```powershell
& $pythonExe scripts/a_step3.py import-backend --config $savedCfg `
  --preparation-dir $prepared --experiment-dir $experiment `
  --output-dir artifacts/a_step3/saved_import
```

선택 옵션 `--experiment-metadata C:\results\experiment_metadata.json`은 완료된 GET 실험 응답을 BOM 없는 UTF-8 JSON으로 전달한다. 제공하면 원본 실험/Base 모델 ID·mode·seed와 준비 자료의 source split/삭제 요청을 대조한다. 미제공 시 source ID는 호출자의 선언이며 등록 사실을 인증하지 않는다.

원자료는 predictions.npz, history.json, metrics.json이다. NPZ90개 키의 모든 조건·체크포인트·방법 확률, 클래스 순서·합·라벨·코호트 ID를 검사한다. `test`는 public_test로 대응한다. 모든 ID는 source 또는 canonical 중 한 표기 방식으로 저장되어야 한다. 서로 다른 데이터셋·별칭 중복·Holdout·알 수 없는 키는 거부한다. 반올림된 metrics.json 값 대신 full precision 확률을 사용한다.

출력은 before_predictions.jsonl, after_predictions.jsonl, reference_predictions.jsonl, comparison_config.json, backend_import_report.json이다. M1은 Original의 같은 CNN 확률, M2/M3는 해당 저장 배열, paired_finetuned는 M2의 ref_ft 배열을 사용한다. M2 Step은 저장된 cost.gradient_updates에서 읽고 batches.npz가 있으면 FT 배치 수와 대조한다. 임의로50이라고 지정하지 않는다.

POST /api/unlearning로 재실행한 결과는 `--rerun-unlearning-dir C:\team_project\artifacts\unlearning\unl_actual`을 추가한다. row.json의 history/method/reference/run_id/Base 모델/seed와 재실행 NPZ를 대조한다. config에 source_run_id가 있으면 해당 값도 같아야 한다.

## 7. 저장된 부분 결과를 바로 평가

```powershell
& $pythonExe scripts/a_step3.py evaluate-backend --config $savedCfg `
  --preparation-dir $prepared --experiment-dir $experiment `
  --mia-samples artifacts/a_step3/mia/mia/mia_samples.json `
  --output-dir artifacts/a_step3/saved_metrics
```

필요하면 위의 experiment-metadata/rerun-unlearning-dir 옵션도 같이 사용한다. 이 함수는 검증된 변환 결과를 evidence/backend_conversion에 보존하고 Accuracy·CE·TV Gap·Gap Reduction·MIA를 다시 계산한다. Reference를 한 비교 안에서 고정하고 Gap Reduction이 음수인 악화도 남긴다.

| 저장 자료의 코호트 | 현재 정식 개수 | A의 표시 |
|---|---:|---|
| forget | 500 | forget |
| retain | 메모리 선정 Base1000 | **retain_bank** |
| test | 2000 | public_test |
| validation | 미저장 | 누락 코호트로 보고 |

Retain1000은 A의 메모리 Base 선정 명단과 정확히 일치해야 한다. 전체 Retain9500과 혼용하지 않도록 지표 CSV와 샘플 비교 CSV의 집합 이름을 retain_bank로 저장한다. 보고서는 scope=backend_saved_subset, retain_scope=bank_subset, strict_step3_evaluation_compatible=false다. 엄격한 전체 연구 evaluate는1000개 입력을 계속 거부한다.

출력의 metrics/metrics.csv는 after, before_metrics.csv/reference_metrics.csv는 각 단계다. per_sample_comparison.csv와 단계별 MIA scores/ROC도 제공한다. 반올림·확률 재정규화·누락 샘플 대체는 하지 않는다. 모델·checkpoint·bank ID는 변환 자료를 구별하는 SHA 기반 문맥이며, 실제 C 등록 자원 ID나 checkpoint 내용 인증이 아니다.

M2의 paired_original과 paired_finetuned를 둘 다 확인하려면 reference_policy를 명시한 별도 saved config와 출력 폴더로 실행한다. 한 변환에서 extra_reference_policies를 자동 생략하지 않는다. 전체 evaluate의 여러 정책 기능과 저장 부분 변환의 단일 정책 기능을 구분한다.

## 8. 모델 상태가 있으면 전체 코호트를 추론

아래는 M1의 예다. `configs/a_step3_backend/export_m1.json`은 기존 비교 context가 없는 내보내기 전용 설정이어야 한다. source_experiment_id/source_base_model_id/history/model_variant를 실제 값으로 맞춘다.

```powershell
$exportCfg = 'configs/a_step3_backend/export_m1.json'
$modelDir = 'C:\team_project\artifacts\models\model_actual'
$teamBackend = 'C:\team_project\backend'
& $pythonExe scripts/a_step3.py export-backend --config $exportCfg `
  --preparation-dir $prepared --backend-dir $teamBackend --raw-dir data/raw `
  --base-checkpoint "$modelDir/base.pt" --full-bank "$modelDir/bank.npz" `
  --before-checkpoint "$experiment/checkpoints/early_step200.pt" `
  --reference-checkpoint "$experiment/checkpoints/r_early_step200.pt" `
  --checkpoint-profile backend_history_v1 `
  --output-dir artifacts/a_step3/full_m1
```

M1은 CNN이 바뀌지 않으므로 after-checkpoint를 생략하면 before를 사용한다. 명시한다면 tensor가 같아야 한다. `--retained-bank`를 제공하면 원래 Base ID·특징이 유지됐는지 검사한다. 없으면 full bank에서 Base 항목만 남긴 **평가용** JSON 스냅샷을 만든다. 생산용 삭제 실행을 인증하거나 원래 bank 파일을 변경하지 않는다.

모델 확률은 각 상태의 분류 CNN으로 계산한다. 검색 query 특징은 항상 별도 Base checkpoint의 features로 추출한다. 추가 학습 중 바뀐 분류 CNN의 특징을 kNN에 사용하는 오류를 피한다. A 로더가 한 번 정규화한 float32 NCHW를 CPU 모델에 전달하고 전체 명단과 최근접·투표를 재검산한다.

기본 내보내기 범위는 Forget500/Retain9500/Validation2000/Public Test2000이다. before/after/reference JSONL, before_bank.json, retained_bank.json, query_features.json, comparison_config.json, evaluation_inputs.json, export_report.json이 생성된다. 이 실제 전체 자료를 기존 엄격한 evaluate에 전달한다.

```powershell
& $pythonExe scripts/a_step3.py evaluate `
  --config artifacts/a_step3/full_m1/comparison_config.json --preparation-dir $prepared `
  --before-predictions artifacts/a_step3/full_m1/before_predictions.jsonl `
  --after-predictions artifacts/a_step3/full_m1/after_predictions.jsonl `
  --reference-predictions artifacts/a_step3/full_m1/reference_predictions.jsonl `
  --mia-samples artifacts/a_step3/mia/mia/mia_samples.json `
  --output-dir artifacts/a_step3/full_m1_metrics
```

## 9. M2/M3의 전체 내보내기에는 추가 파일이 필요

현재 backend는 Original/Reference의 Step0/40/100/160/200 checkpoint는 저장하지만 M2/M3 실행 뒤 최종 가중치와 M2의 FT Reference 가중치를 저장하지 않는다. NPZ에 확률은 있어도 그것만으로8500개 추가 Retain·Validation을 추론할 수 없다.

- M2에는 정확한 after checkpoint와 해당 FT Reference checkpoint가 필요하다.
- M3에는 실제 Replay가 끝난 after checkpoint가 필요하다. 결과가 같아야 한다는 이유로 Reference checkpoint를 대신 넣지 않는다.
- 누락 파일이면 NOT_FOUND로 실패한다. A가 재학습하거나 Original/Reference를 after 대용으로 자동 선택하지 않는다.
- 사용 가능한 정확한 상태가 있으면 export-backend에 `--after-checkpoint`를 추가한다. tensor-only 파일에 Step metadata가 없으면 before_step/after_step/reference_step을 config에 명시한다. 파일의 Step이 있으면 그 값과 대조한다.

M2에 추가 paired_original도 내보낼 때는 config.extra_reference_policies와 `--extra-reference-checkpoint paired_original=정확한_Original_Reference_파일`을 대응시킨다. 출력 references/<policy>_predictions.jsonl과 comparison_config의 문맥을 이후 evaluate에 전달한다. 두 정책의 Reference는 각 비교 안에서 고정하며 서로 다른 Reference의 Gap을 직접 빼지 않는다.

## 10. 체크포인트·ID·수치의 해석

모델 state는 weights_only=True로만 읽는다. 일반 tensor/state_dict/model_state_dict는 tensor_only를 사용한다. 기존 팀 history checkpoint는 backend_history_v1을 명시할 때 model 키와 NumPy MT19937 RNG 배열에 필요한 제한된 타입을 허용한다. 알 수 없는 global은 거부하고 weights_only=False로 재시도하지 않는다. 학습 재개를 위한 Optimizer/RNG 복원 기능은 아니다. 외부 cnn.py는 별도로 지정한 로컬 Python 모듈로 실행된다.

저장된 실험 metadata의 조건과 파일 해시는 일관성을 검사하기 위한 정보다. SHA 기반 파생 ID를 C가 등록한 UUID로 오인하지 않는다. 실제 학습 출처·registry 등록·생산용 M1 실행·복원 이력은 추가 증거가 필요하다.

backend 화면은 기본 결합 예측·rounded 값·자체 NumPy MIA 표본을 사용한다. A는 기본 model MIA와 별도 고정 표본, 선택한 Reference 정책을 사용한다. 수치를 대조할 때는 prediction_type·reference_policy·평가 ID 전체·MIA 표본을 먼저 같게 해야 한다. 특히 M2의 main 화면 Gap은 paired_original이고 gap_vs_reference_ft는 별도 값이다. 이름이 같은 표만 보고 동일 조건이라고 가정하지 않는다.

모든 출력은 새 폴더에 배타 생성한다. 입력 원본을 수정하지 않고 실패 폴더를 자동 삭제하지 않는다. 일부 하위 결과가 남은 실패는 새 output_dir로 다시 실행한다. Holdout 정답과 최종 Holdout 평가는 이 Step3 연결 경로에 포함하지 않는다.

## 11. 검토 중 추가된 B-STEP2 브랜치

`B-STEP2@dac2b0b`는 루트 웹과 독립 모듈 `B_Step2/`를 함께 담는다. [브랜치 원리·실행법](branches/b-step2/README.md)을 먼저 읽는다. **B 모듈의 Base/M1은 Step2 결과이며 Early/Late/Reference를 학습한 Step3 결과가 아니다.** 같은 아키텍처나 ID 형식만으로 그 이력을 채워 넣지 않는다.

| 입력 | 현재 main 웹 | B 독립 모듈 |
|---|---|---|
| 모델 정의 | backend/cnn.py의SpecCNN | B_Step2/ml/base_cnn.py의BaseCNN |
| Base 모델 | tensor state_dict의base.pt | model_state_dict 전체base.pt 또는base_weights.pt |
| bank | bank.npz, backend_numpy_v1 선정 | full_bank.json, 기본a_python_v1 선정 |
| 검색 | float32·bank행 동률 | float64·sample_id 동률, 공통 A 거리 규격 |
| 예측 | Step3의90키NPZ·부분Retain | canonical Parquet·전체코호트 |

B가 전달한 같은 preparation과 bank를 보존한다. JSON bank를 NPZ importer로 읽거나, memory_selection_policy를 main용으로 바꾸지 않는다. 기존 A `evaluate`는 Parquet를 직접 지원하며 `pyarrow`가 필요하다. Parquet writer/reader의 실제 손실 없는 연결은 별도 검토 폴더에서 작은 mock 자료로 확인했다. Git에 없는8조건의 실제 결과 ZIP은 이 검사에 포함되지 않았다.

후속 B Step3가 **실제 Early/Late/after/대응 Reference 상태를 제공했을 때** 아래 프로필을 쓸 수 있다. `export_m1.json`을 복사해 B 준비 폴더의 memory_selection_policy/source_profile, 실제 조건과 source ID를 맞춘다. `before_context` 등은 넣지 않는다. 이 예제의 Step3 체크포인트 경로는 B가 추가 개발해 제공해야 할 파일이며 현재 B Step2에 존재하지 않는다.

```powershell
$bConfig = 'configs/my_b_step3_export.json'
$bRoot = 'C:\team_B\B_Step2'
& $pythonExe scripts/a_step3.py export-backend --config $bConfig `
  --preparation-dir "$bRoot/artifacts/prepared/cifar10_seed21_S1" `
  --backend-dir "$bRoot/ml" --raw-dir "$bRoot/data/raw" `
  --base-checkpoint "$bRoot/artifacts/runs/cifar10_seed21_S1/train/checkpoints/base.pt" `
  --full-bank "$bRoot/artifacts/runs/cifar10_seed21_S1/train/memory_bank/full_bank.json" `
  --before-checkpoint C:\team_B\step3\early_step200.pt `
  --reference-checkpoint C:\team_B\step3\r_early_step200.pt `
  --model-profile b_step2_base_cnn_v1 --bank-profile canonical_v1 `
  --checkpoint-profile tensor_only --output-dir artifacts/a_step3/b_full_m1
```

`--backend-dir`는 이 프로필에서 base_cnn.py를 담는 ml 폴더다. canonical bank에 checkpoint_sha256/preparation_sha256이 있으면 실제 Base 파일·준비 metadata의 바이트 해시와 대조한다. 같은 모델의 다른 직렬화 파일은 해시가 다르므로 bank가 가리키는 원본 파일을 사용한다. JSON bank의 거리 규격은 공통 A 검산을 사용하며 float32 웹 검색으로 자동 변경하지 않는다. 이 경로는 최근접성을 독립 검산하므로 큰 bank 전체 추론에서 시간이 더 걸릴 수 있다.

모델 정의의 선택과 bank 형식의 선택은 독립 옵션이다. 기존 main 예제는 기본 backend_spec_cnn_v1/backend_npz_v1을 유지한다. 순수 tensor 파일은 이력 metadata가 없으므로 config에 적은 Step·history가 실제 학습 사실이라고 인증하지 않는다. history 파일의 metadata가 있다면 before/after는 history, 기본·추가 Reference는 r_history와 일치해야 하며 FT Reference도 이 검사를 통과해야 한다.
