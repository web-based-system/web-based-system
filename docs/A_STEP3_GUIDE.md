# A파트 Step3 개발·실행 안내

Step3에서 A는 공통 배치 계획, 실제 노출 로그 대조, 고정 Reference에 대한 비교 평가와 MIA를 담당한다. 학습·FT·Rollback·체크포인트 복원은 B, 실행·자원 등록·API는 C, 화면은 D가 연결한다. A는 다른 파트의 모델을 다시 구현하거나 학습을 대신 실행하지 않는다.

## 1. 구현된 파일과 공개 함수

| 파일 | 기능 |
|---|---|
| contracts/step3.py | 기존 준비 파일의 해시·ID·프로필·연구 수량, 중첩 평가 설정 검사 |
| data_pipeline/step3_schedule.py | 재현 가능한 배치 묶음·일정, 일정 자체의 의미 검사, 실제 노출 로그 대조 |
| data_pipeline/step3.py | B/C가 import하는 build_schedule/load_schedule/iter_plan_rows/validate_exposure |
| evaluation/step3_mia.py | 예측과 독립적인 MIA 명단 고정, 점수·ROC·AUC 계산 |
| evaluation/step3_metrics.py | 단일 Reference 정책의 전체 ID 비교, Accuracy/CE/Gap/Reduction/MIA |
| evaluation/step3_rollback.py | M3 예측과 Reference의 고정 허용 오차 비교 |
| evaluation/step3.py | 공개 evaluate/prepare_mia_samples/validate_rollback_predictions, 추가 Reference 정책 분리 |
| scripts/a_step3.py | 기존 Step2 명령과 별도인 Step3 CLI |
| scripts/make_step3_mock_fixture.py | 모델·이미지 없이 CLI를 확인하는 명시적 mock 자료 생성 |
| configs/a_step3 | 기존 A 프로필의8개 데이터 조건과 모델 비교 설정 예제 |

공개 worker는 `(config, inputs, output_dir, on_progress=None) -> RunResult`를 유지한다. RunResult의 artifact 경로는 output_dir 상대 경로이고, A의 gradient_updates는0이다. 실패는 ProjectError로 전달한다. 기존 Step2 API와 파일 형식은 변경하지 않았다.

## 2. 먼저 실행할 작은 예제

아래는 저장소 루트의 PowerShell 명령이다. Python 경로는 설치한 가상환경을 지정한다. 원본 이미지·모델·GPU가 필요 없다.

```powershell
$pythonExe = '.\.venv\Scripts\python.exe'
& $pythonExe scripts/make_step3_mock_fixture.py --output-dir artifacts/step3_mock
$cfg = 'artifacts/step3_mock/config.json'
$prepared = 'artifacts/step3_mock/preparation'
& $pythonExe scripts/a_step3.py build-schedule --config $cfg `
  --preparation-dir $prepared --output-dir artifacts/step3_plan
& $pythonExe scripts/a_step3.py prepare-mia --config $cfg `
  --preparation-dir $prepared --output-dir artifacts/step3_mia
& $pythonExe scripts/a_step3.py evaluate --config $cfg `
  --preparation-dir $prepared `
  --before-predictions artifacts/step3_mock/before_predictions.jsonl `
  --after-predictions artifacts/step3_mock/after_predictions.jsonl `
  --reference-predictions artifacts/step3_mock/reference_predictions.jsonl `
  --extra-reference-predictions paired_original=artifacts/step3_mock/reference_original_predictions.jsonl `
  --mia-samples artifacts/step3_mia/mia/mia_samples.json `
  --output-dir artifacts/step3_comparison
```

main 지표는 artifacts/step3_comparison/metrics/metrics.csv, 추가 Reference 지표는 references/paired_original/metrics/metrics.csv다. 원본 확률은 시뮬레이션 값이며 실제 학습 결과가 아니다. 실행 예제는 exposure_log를 생성하지 않는다. 같은 출력 폴더로 재실행하면 실패하므로 새 이름을 사용한다.

## 3. 실제 A 준비 자료를 연결하는 순서

1. Step2 prepare로 만든 폴더를 선택한다. dataset/version/seed/scenario/run_mode와 source_profile/memory_selection_policy가 config와 같아야 한다.
2. build-schedule로 학습 전에 공유 일정을 생성한다. B는 같은 파일의 Early/Late/Reference 계획을 소비한다.
3. prepare-mia로 예측과 독립적인 표본 명단을 고정하고 C가 파일과 해시·생성 시점을 보관한다.
4. B가 실제 학습·FT·Replay를 실행하고 노출 로그·체크포인트·예측을 저장한다. 학습 실행은 이 A 코드에 포함되지 않는다.
5. validate-exposure로 각 모델의 실제 전체 로그를 대조한다. evaluate로 전후·대응 Reference를 비교한다.
6. M3는 validate-rollback으로 Reference와 예측 일치를 확인한다. Optimizer·난수·모델 상태 복원 증거는 B/C가 별도로 제공한다.

예를 들어 기존 A 방식의 실제 CIFAR-10 seed21/S1 준비 폴더를 사용한다면:

```powershell
$dataCfg = 'configs/a_step3/cifar10_seed21_S1.json'
& $pythonExe scripts/a_step3.py build-schedule --config $dataCfg `
  --preparation-dir artifacts/my_step2_preparation --output-dir artifacts/my_step3_plan
& $pythonExe scripts/a_step3.py prepare-mia --config $dataCfg `
  --preparation-dir artifacts/my_step2_preparation --output-dir artifacts/my_step3_mia
```

새 API 방식으로 준비했다면 config의 memory_selection_policy를 backend_numpy_v1으로 맞춘 복사본을 사용한다. LSY 자료는 source_profile=lsy_step1을 유지한다. 프로필을 생략해 다른 방식으로 오인시키면 거부한다. 같은 Base/Episode와 같은 schedule_profile이면 메모리 선정 정책만 달라도 학습 배치·MIA 표본 ID는 같지만, 출처 해시는 각 준비 파일에 바인딩된다. **현재 main의 기존 실험 순서를 읽을 때는 별도로 schedule_profile=backend_history_numpy_v1이 필요하다.** 아래 기본 알고리즘과 팀 단일 NumPy RNG 순서는 다르다. [팀 파일 연결 절차](A_STEP3_BRANCH_COMPATIBILITY.md)를 따른다.

## 4. 일정의 정확한 규칙

정식 연구에서는 batch_size50, B_core160배치, B_fill40배치, E40배치다. Episode500개는 E에서 각각 정확히4회 사용된다. FT는 Base50배치다.

| 계획 이름 | 순서 | Step |
|---|---|---|
| early | E → B_core | 1~200 |
| late | B_core → E | 1~200 |
| reference_early | B_fill → B_core | 1~200 |
| reference_late | B_core → B_fill | 1~200 |
| replay_early | B_fill → B_core | 1~200 |
| replay_late | B_fill | 복원 이후161~200 |
| finetune | FT | FT 단계1~50 |

묶음과 내부 순서는 공유한다. 정식 저장 시점은0/40/100/160/200이다. 일정 파일을 읽는 것만으로 체크포인트를 생성하지 않는다.

Base9500개로 core8000+fill2000 노출을 구성하려면 중복500회가 필요하다. `base_cover_then_overlap_v1`은 구현에서 정한 정책이다. 정렬한 Base를 목적별 고정 RNG로 섞어 앞8000개를 core로, 나머지1500개와 core에서 뽑은500개를 fill로 만든다. fill을 다시 섞는다. 각 묶음 안에서는 ID가 고유하고 전체 Base를 덮는다. E는 독립 RNG로500개를4번 섞고 이어 붙인다. FT는 독립 RNG로 Base2500개를 뽑는다. 목적별 seed는 seed/purpose/policy 객체의 canonical JSON SHA-256을 정수로 변환한다. 모든 묶음·계획·파일 의미 해시를 보존한다. 이 중복/RNG 정책을 과제 원문의 지정 알고리즘이라고 설명하지 않는다.

B는 `schedule['plans'][name]`의 step/batch_group/batch_index로 `schedule['groups']`에서 ID 목록을 읽고 기존 A ImageBatchLoader에 전달한다. CSV 로그는 **실제 배치 학습이 성공한 뒤** 기록한다. iter_plan_rows는 계획 확인용이며 계획에서 만든 로그가 학습 증거가 되는 것은 아니다.

## 5. 실제 노출 로그 검증

CSV 헤더와 순서는 `step,batch_position,sample_id,role`이다. batch_position은0부터, 추가 학습 Step은1부터 시작한다. role은 base/episode다. source ID도 준비 파일의 명시적 별칭에 있을 때만 허용하며, 사용한 별칭 수를 보고한다.

```powershell
& $pythonExe scripts/a_step3.py validate-exposure --config $dataCfg `
  --preparation-dir artifacts/my_step2_preparation `
  --schedule artifacts/my_step3_plan/schedules/batch_schedule.json `
  --schedule-name early --exposure-log B_results/early_exposure_log.csv `
  --output-dir artifacts/my_step3_exposure_check
```

모든 Step·배치 위치·ID·역할·행 순서를 검사한다. 부분 로그, 재정렬, 누락, Reference에 Episode를 끼운 일정은 실패한다. 계획은 A 준비에서 독립 재생성한다. 해시만 다시 계산한 잘못된 일정도 거부한다. 보고서는 로그 내용의 일치만 확인하며 실제 Gradient Update 실행의 진위를 인증하지 않는다.

## 6. 모델 비교 입력과 다른 파트의 계약

`configs/a_step3/comparison_example.json`은 새 API 메모리 정책을 쓰는 M2 Early 연구 비교의 형식 예제다. replace가 들어간 ID를 실제 자원 ID로 바꾼다. 단일 비교에는 before/after/reference_context가 필요하고 각각 experiment_id/model_id/checkpoint_id/phase/step/memory_bank_id/feature_pipeline_id를 명시한다. 실제 파일의 값과 정확히 대조한다. original_model_id/model_id/reference_model_id와 각 context의 모델 ID도 같아야 한다.

예측 파일은 기존 canonical JSON 배열·JSONL·NDJSON·Parquet를 읽는다. Parquet는 pyarrow가 있을 때만 가능하다. Step2의 base/M1 NPZ는 기존 Step2 어댑터를 사용한다. Step3의90키 실험 NPZ는 새 `scripts/a_step3.py import-backend`/`evaluate-backend`, 실제 history 체크포인트 전체 추론은 Step3 `export-backend`를 사용한다. `evaluate`에 NPZ를 직접 넣지 않는다. main NPZ의 Retain은 bank Base1000개로 전체9500개가 아니므로 부분 평가 파일을 그대로 전체 Step3 완료로 처리할 수 없다.

연구 비교는 Forget/Retain/Public Test 전체를 포함하고 Validation을 추가할 수 있다. 기존 export-backend가 네 코호트를 내보내므로 예제 config도 네 개를 선택한다. 모든 확률은10개·유한·0~1·합1이며 결합식은0.8/0.2, 허용 오차는1e-6이다. 이웃 정보가 없는 파일도 Gap/MIA는 계산할 수 있지만 이웃·최근접성 검증 성공으로 표시하지 않는다.

before bank와 after bank가 달라도 된다. Reference는 한 정책 안에서 동일 파일·체크포인트·메모리를 고정한다. 같은 특징 파이프라인을 바인딩한다. Early/Late·방법·모델 변형은 명시적 config와 예측에 포함된 선택적 metadata를 검사한다. 파일에 없는 학습 이력·DB 등록 사실을 추정해 인증하지 않는다.

M2의 paired_finetuned와 공통 비교용 paired_original은 별도 파일로 평가한다. nested evaluation 설정과 평평한 설정을 모두 지원하되 값이 충돌하면 실패한다. extra_reference_policies를 요청하면 정책별 예측 파일과 extra_reference_contexts가 반드시 필요하다. before/after 파일은 그대로 재사용하고 Reference만 바꾼다. 추가 정책을 자동 생략하거나 서로 다른 Reference의 Gap을 빼지 않는다.

## 7. 지표·MIA·비용

- Accuracy와 클래스별 Accuracy, 자연로그 Cross-Entropy는 기존 Step2와 같다. 정답은 행 위치가 아니라 ID로 결합한다.
- Gap은0.5×확률 차이 절댓값의 합, Reduction은같은 Reference에 대한 before Gap−after Gap이다. 음수는 악화로 보존한다. 확률의 허용 오차 때문에 Gap이1을1e-6 이내로 초과할 때만 지표를1로 제한하며 입력 확률은 바꾸지 않는다. 정책은 보고서에 기록한다.
- S1 MIA는 Member Episode500과 클래스당50개의 Public Test500, S2는 클래스3 Episode200과 Public Test200이다. 정렬 ID에 고정 RNG로 선정한다. 표본 선택은 예측을 읽지 않으며 이력·방법과 독립적이다. 실제 생성 시점이 예측보다 빨랐는지는 C의 보존 기록이 필요하다.
- MIA 기본은 model 확률, score=−CE, Member=1이다. 동률 점수를 한 번에 처리한 ROC 사다리꼴 면적을 사용한다. 결과가0.5 미만이어도 부호를 바꾸지 않는다. 다른 예측 종류는 별도 레코드로 저장한다.
- 비용 단위는 초/바이트/Gradient Update 횟수다. 호출자가 전달한 모델·Reference 비용과 A의 실측 평가 시간을 구분하며 미측정 값은 null이다.

metrics.csv의16열은 유지한다. 기본 파일은 after 지표다. before_metrics.csv와 reference_metrics.csv를 분리하여 같은 CNN ID여도 단계를 혼동하지 않는다. per_sample_comparison.csv는 손실 내림차순, gap_increase 내림차순 정렬에 필요한 값을 제공한다. scores/ROC 파일에는 모델·체크포인트·정책·표본 ID가 있다.

## 8. Rollback 예측 일치 검사

M3와 paired_original 설정을 사용하고 동일 retain-only bank를 지정한다. 확률별로 `abs(after-reference) <= 1e-6 + 1e-5*abs(reference)`를 적용한다. 비교 예측 전체 ID와 context도 검사한다.

```powershell
& $pythonExe scripts/a_step3.py validate-rollback --config B_results/m3_comparison_config.json `
  --preparation-dir artifacts/my_step2_preparation `
  --after-predictions B_results/rollback_predictions.jsonl `
  --reference-predictions B_results/reference_predictions.jsonl `
  --output-dir artifacts/my_rollback_prediction_check
```

이 검사는 예측 동등성만 확인한다. B/C가 모델·Optimizer·난수·Step·일정을 실제로 저장·복원했는지 확인하는 기능을 대신하지 않는다.

## 9. 검증과 완료 판정

```powershell
& $pythonExe -B -X utf8 -m unittest discover -s tests -v
```

구현·검사 기록은 [검증 결과](A_STEP3_VALIDATION.md)에 있다. 실제 모델 학습·노출·복원·웹 연결이 없는 mock 성공으로 팀 Step3 전체 완료를 표시하지 않는다. Holdout 정답과 최종 평가는 Step5의 별도 경로이며 Step3에서 읽지 않는다. 기존 파일을 덮어쓰거나 실패 폴더를 자동 삭제하지 않으므로 재실행에는 새 output_dir를 사용한다.

2026-11-15 추가: [팀 파일별 실행 절차](A_STEP3_BRANCH_COMPATIBILITY.md), [원격15개 브랜치 사용법](branches/README.md), [최신 호환 검증](A_STEP3_COMPATIBILITY_VALIDATION_20261115.md)을 확인한다. 이전167개 결과는 당시 기록으로 보존하고 최신 수치는 새 검증 문서에 적는다.
