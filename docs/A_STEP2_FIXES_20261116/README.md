# A Step2 수정 내용과 단계별 사용법

2026-11-16의 Step2 검토 뒤 **A 소유의 평가·검증·입력 연결·CLI만** 수정했다. 기존 [Step2 안내](../A_STEP2_GUIDE.md), [평가 인터페이스](../../evaluation/README.md), [기존 브랜치 연결](../A_STEP2_BRANCH_COMPATIBILITY.md)을 기반으로 이번 범위를 보완한다. 기존 로컬 Step3와 B/C/D 소스는 보존했다. 이 작업은 commit·push 전의 로컬 수정이다.

## 1. 무엇을 수정했는가

| 파일 | 수정과 이유 |
|---|---|
| evaluation/step2_metrics.py | 평가 전 읽은6입력의 SHA를 보존하고 출력 전·마지막 callback 뒤 재대조. 평가 중 파일이 교체/삭제돼도 성공하고 새 파일 해시를 보고하던 실제 A 결함을 수정 |
| evaluation/step2_validation.py | NaN/Infinity 모델 tensor 거부. M1 전후 query 특징을 선택적으로 받아 정확한 ID 범위·고정 특징·최근접성 검산. 호환 검색과 팀 동률 규칙 준수를 별도 보고 |
| evaluation/step2_backend_export.py | 기존 main NPZ/SpecCNN 기본을 유지하면서 B의 canonical JSON bank/BaseCNN/model_state_dict checkpoint를 명시적 프로필로 연결. 원본 ID·해시·명시된 문맥을 대조 |
| scripts/a_step2.py | 새 exporter 프로필 옵션과 M1 두 query sidecar 옵션을 전달. 검증한 입력과 복사 evidence가 달라지면 실패 |
| configs/a_step2_b/ | B 공통 파일의 실제 조건·ID를 적을 before/after 예제 |
| tests/test_step2_*hardening.py, test_step2_metrics_integrity.py, test_step2_canonical_export.py | 파일 교체·잘못된 특징/모델·B 원본 문맥·정밀도·CLI 연결의 정상/실패 회귀 |

기존 공개 함수와 CLI 옵션은 유지한다. `validate_m1`의 추가 인자는 keyword-only 선택사항이며 생략하면 기존처럼 최근접성을 재계산하지 않은 범위로 보고한다. 결과에 `team_neighbor_policy_compatible`을 추가했지만 기존 backend 계산 결과를 팀 규칙으로 바꾸어 해석하지 않는다.

## 2. A만으로 해결되지 않은 원인

| 기존 전체 프로젝트 문제 | 이번 A 조치의 범위 | 여전히 필요한 담당 수정 |
|---|---|---|
| M1 실패 후 bank 공개·재시도409 | A 검증이 실제 전후 파일과 완전한 evidence를 요구 | C/B의 성공 자원 공개·실패 복구 |
| Prediction API의 experiment/checkpoint 무시 | A는 명시한 원본 context와 실제 파일을 대조 | C의 registry·정확한 원자료 조회 |
| 모델 전환 후 잘못된 화면 | A 산출물의 ID·문맥 유지 | D/C의 화면 초기화·비동기 응답 검증 |
| 0/음수epoch 학습 성공 처리 | A가 학습하지 않으며 전달 파일 검증을 전체학습 완료로 승격하지 않음 | B/C의 학습 입력/상태 검증 |
| 반올림 API와 누락 원자료 | A는 실제 모델/JSON bank로 fullprecision JSONL·이웃을 생성하거나 실제 Parquet를 읽음 | C/D의 원시 확률 보존·표시 분리 |
| main kNN 동률 bank행 순서 | A의 canonical 경로는 distance/sample_id, 기존 backend 호환 경로는 별도 표시 | B의 main 검색 규칙 수정 |
| main checkpoint 상태 정보 누락 | 안전한 모델 tensor 검사, B의 전체model_state_dict 읽기 | B/C의 Optimizer/RNG/일정·manifest 저장 |

이번 A 수정은 전체 Step2의7개 원인이 모두 해결됐다는 뜻이 아니다. 원본 입력의 SHA는 파일 변경 탐지이며 실제 학습·registry 등록·API/화면 완료의 인증이 아니다.

## 3. 먼저 작은 예제로 M1 query 검증

프로젝트 루트 PowerShell에서 실행한다. 결과 폴더는 새 이름이어야 한다.

```powershell
$pythonExe = '.\.venv\Scripts\python.exe'
& $pythonExe scripts/make_step2_mock_fixture.py --output-dir artifacts/a_step2_fix_mock
$fixture = 'artifacts/a_step2_fix_mock'
& $pythonExe scripts/a_step2.py verify-m1 --config "$fixture/config.json" `
  --preparation-dir "$fixture/preparation" `
  --before-bank "$fixture/before_bank.json" --after-bank "$fixture/after_bank.json" `
  --before-predictions "$fixture/before_predictions.jsonl" `
  --after-predictions "$fixture/after_predictions.jsonl" `
  --before-checkpoint "$fixture/before_checkpoint.pt" `
  --after-checkpoint "$fixture/after_checkpoint.pt" `
  --before-query-features "$fixture/query_features.json" `
  --after-query-features "$fixture/query_features.json" `
  --output-dir artifacts/a_step2_fix_m1
```

이 예제는 작은 합성 값이며 실제 연구 결과가 아니다.

`validation_report.json`의 nearest_neighbors_recomputed/query_features_unchanged가 true가 된다. query 특징은 양쪽 모두 필요하며 예측과 같은 ID 집합·유한128차원·같은 feature_pipeline_id여야 한다. 전후 특징이 절대오차1e-6 이내에서 같은지 확인한다. 값이 같다는 검사만으로 그 특징이 실제 Base CNN에서 추출됐다는 출처를 인증하지는 않는다.

## 4. B의 실제 파일 준비

같은 dataset/seed/scenario의 다음 자료를 별도로 준비한다. Git에 없는 결과 ZIP이 필요한 경우 B가 공유한 원본을 쓴다. A가 누락된 모델을 새로 학습하거나 추정하지 않는다.

```text
B_Step2/
  ml/base_cnn.py
  artifacts/prepared/<조건>/data_preparation.json 및5개 준비 파일
  artifacts/runs/<조건>/train/checkpoints/base.pt
  artifacts/runs/<조건>/train/memory_bank/full_bank.json
  artifacts/runs/<조건>/m1/checkpoints/after_m1.pt
  artifacts/runs/<조건>/m1/memory_bank/retain_bank.json
  artifacts/runs/<조건>/m1/predictions/before.parquet
  artifacts/runs/<조건>/m1/predictions/after.parquet
  artifacts/runs/<조건>/m1/query_features.json
```

같은 B의 preparation을 유지한다. bank가 기록한 preparation/checkpoint의 바이트 SHA를 검사하므로 준비 파일을 재생성하거나 같은 tensor를 다른 파일로 저장하면 일치하지 않을 수 있다. 원본을 보관하고 A 출력은 새 폴더에 저장한다.

## 5. 원시 Parquet가 있는 경우

기존 `evaluate`와 `validate-predictions`는 Parquet를 직접 읽는다. 실행 환경에 pyarrow가 필요하며 없으면 DEPENDENCY_MISSING으로 실패한다. API에서 반올림한 확률을 Parquet로 저장해 대신 사용하지 않는다.

```powershell
$bRoot = 'C:\team_B\B_Step2'
$condition = 'cifar10_seed21_S1'
$prepared = "$bRoot/artifacts/prepared/$condition"
$run = "$bRoot/artifacts/runs/$condition"
# configs/a_step2_b/after.json을 복사해 실제 조건과 식별자를 적는다.
$afterConfig = 'configs/my_b_after.json'
& $pythonExe scripts/a_step2.py verify-m1 --config $afterConfig `
  --preparation-dir $prepared `
  --before-bank "$run/train/memory_bank/full_bank.json" `
  --after-bank "$run/m1/memory_bank/retain_bank.json" `
  --before-predictions "$run/m1/predictions/before.parquet" `
  --after-predictions "$run/m1/predictions/after.parquet" `
  --before-checkpoint "$run/train/checkpoints/base.pt" `
  --after-checkpoint "$run/m1/checkpoints/after_m1.pt" `
  --before-query-features "$run/m1/query_features.json" `
  --after-query-features "$run/m1/query_features.json" `
  --output-dir artifacts/a_b_m1_verified
```

B의 M1은 같은 CNN으로 query를 생성하므로 공통 sidecar를 양쪽에 지정할 수 있다. 이는 전후에 별도로 추출한 기록을 복원하는 기능은 아니다. B의 M1은 새 experiment/bank를 쓰지만 model/checkpoint/phase=base/step=950은 유지할 수 있다. after라는 이유만으로 phase를 바꾸지 않는다. before/after_prediction_context에는 실제 값을 적는다.

## 6. 모델과 JSON bank에서 전체 정밀도의 자료를 생성하는 경우

`configs/a_step2_b/before.json`을 복사해 실제 ID를 적는다. `--backend-dir`는 B의 ml 폴더다.

```powershell
$beforeConfig = 'configs/my_b_before.json'
& $pythonExe scripts/a_step2.py export-backend --config $beforeConfig `
  --preparation-dir $prepared --backend-dir "$bRoot/ml" --raw-dir "$bRoot/data/raw" `
  --checkpoint "$run/train/checkpoints/base.pt" `
  --bank "$run/train/memory_bank/full_bank.json" `
  --model-profile b_step2_base_cnn_v1 --bank-profile canonical_v1 `
  --output-dir artifacts/a_b_before
& $pythonExe scripts/a_step2.py evaluate --config $beforeConfig `
  --preparation-dir $prepared --bank artifacts/a_b_before/bank.json `
  --predictions artifacts/a_b_before/predictions.jsonl `
  --output-dir artifacts/a_b_before_metrics
```

after도 같은 순서로 after 설정, retain_bank.json, 올바른 after_m1.pt, 별도의 output_dir를 지정한다. A는 외부 BaseCNN 정의를 CPU로 읽고 이미지를 한 번 정규화해 추론한다. checkpoint는 weights_only=True로 읽으며 tensor에는 유한한 값만 허용한다. bank/model/checkpoint/feature ID를 원본에 맞추고, 명시된 metadata·조건·SHA와 모순되면 실패한다.

출력은 bank.json, predictions.jsonl, query_features.json, export_report.json이다. Forget/Retain/Validation/Public Test 중 선택한 집합 전체를 내보내며 Holdout은 읽지 않는다. 새 canonical 경로는 거리→sample_id 순서로 최근접성을 독립 재계산하므로 14,000이미지×1,500bank의 전체 검사는 CPU에서 오래 걸릴 수 있다. 작은 fixture의 실행 시간을 실제 전체 처리 시간으로 해석하지 않는다.

기존 main의 NPZ/SpecCNN은 옵션을 생략한 기본 경로를 쓴다. backend_numpy_v1은 원래 float32·bank 행 순서를 보존하고 team_neighbor_policy_compatible은 false로 기록한다. 이를 팀의 sample_id 동률 규칙까지 만족한 결과로 보고하지 않는다.

## 7. 오류와 재실행

평가 중 입력이 변경·삭제되면 CONFLICT로 실패하고 성공 RunResult를 반환하지 않는다. 처음부터 입력을 읽을 수 없는 경우도 구조화된 ProjectError로 반환한다. SHA에는 실제로 읽은 시작 시점의 파일을 기록하며, 나중에 바뀐 다른 파일의 SHA로 대체하지 않는다.

기존 출력은 덮어쓰지 않는다. 마지막 progress callback에서 입력이 바뀌는 등의 실패에는 일부 출력이 남을 수 있다. 여러 파일을 원자적으로 공개하는 기능은 A에 추가하지 않았다. 내용을 확인하고 새 output_dir로 재실행하며 실패한 폴더를 성공 결과로 사용하지 않는다.

## 8. 검증과 커밋 전 확인

```powershell
& $pythonExe -B -X utf8 -m unittest discover -s tests -v
git diff --cached --stat
git diff --cached --check
```

이번 A Step2 변경만 스테이징하고, 기존 Step3·공통 README 변경은 unstaged로 유지한다. commit·push는 실행하지 않는다. 검증 수·스테이징 목록·실행 범위는 다음 최종 기록을 확인한다.

### 최종 검증 기록

- 기존 로컬 Step3를 포함한 전체233개 PASS. Step2는143개이며 이전114개와 신규29개를 포함한다.
- 스테이징 내용만 내보낸 별도 후보에서143개 PASS. 해당 후보에는 미커밋 Step3가 없어 이번 커밋이 그것에 의존하지 않음을 확인했다.
- 최신 검토 main의 B/C/D 코드를 유지하고 A Step2만 추가한 환경에서143개 PASS. 웹5경로HTTP200과 A Step2 import도 확인했다.
- 실제 B의 BaseCNN 소스를 사용한 작은 무학습 mock에서 JSON bank·전체checkpoint→16행 전체코호트 내보내기→기존A평가가 통과했다. B의8조건 학습 결과 재검증을 뜻하지 않는다.
- 이전 검토에서 실제5epoch 학습한 CIFAR 모델로 Forget500/Retain9500/Validation2000/Public Test2000, 총14,000개를 새 A 코드로 내보내고 평가했다. 원본checkpoint SHA와 fullprecision 출력·최근접 검산을 확인했다. main 호환 검색은 팀 동률 규칙과 달라 team_neighbor_policy_compatible=false를 그대로 기록했다.
- 입력 교체·삭제, NaN/Infinity, query 누락/초과/변경, 잘못된 모델·조건·해시·Step, 검산 직후 입력 변경을 거부하는 회귀를 포함했다. 위 테스트 수는 중복 실행을 합산한 수가 아니다.

커밋 후보는 A 소스4개, 회귀 테스트4개, B 설정/설명3개, 이 README1개로 총12개다. 기존5개 공통 README와 Step3 파일은 이번 후보에 넣지 않는다. 권장 커밋 제목은 `A Step2 평가 무결성과 B 공통 자료 검증 보완`이다.

작성자 PC의 상세 증거는 `a_step2_fixes_20261116` 검토 폴더의 full_tests_final.log, staged_candidate_tests.log, main_candidate_tests.log, main_candidate_web_result.json, export_integration_result.json, validation/real_cifar/result.json에 있다. 모델·실제 출력·가상환경은 Git에 넣지 않는다.
