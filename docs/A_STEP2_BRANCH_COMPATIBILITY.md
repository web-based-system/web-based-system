# A Step2 브랜치 호환 안내

A의 기존 JSON/JSONL 계약과 기본 데이터 선택은 유지한다. 다른 팀원의 코드·파일을 읽을 때만 명시적인 호환 프로필을 사용한다. 이 계층은 데이터 준비, 모델 산출물 변환, 추론 자료 내보내기와 평가를 맡는다. CNN 학습·Memory Bank 생성/삭제·Flask API 구현은 팀 모델/백엔드 코드의 책임이다.

## 1. 브랜치별 연결 범위

| 상대 구현 | A에서 사용하는 경로 | 남아 있는 상대 구현의 제약 |
|---|---|---|
| main / jinu829 / aran의 공통 data_pipeline CSV | 기존 prepare, 기본 pipeline_v1 | aran 앱의 누락 import와 main의 옛 verifier 오류는 상대 브랜치 문제로 남음 |
| claude/step2-api-restx의 CNN·NPZ Bank·M1 NPZ | backend_numpy_v1 준비 → evaluate-backend 또는 export-backend → 기존 A 검증/평가 | 상대 API의 M1 실패 복구, UI 연결, 실제 학습 성능은 별도 |
| LSY Step1 export | source_profile=lsy_step1로 개별 split 폴더 읽기 | 예전 DB 정수 ID·분할 seed는 CSV에 없으므로 인증/복원하지 않음 |
| PC의 과거 A/B 백업 | 기존 증거 보관 용도 | 옛 bridge 전체를 현재 A에 다시 합치지는 않음 |

상대 브랜치의 서버 자체를 모두 고친 것이 아니다. A의 파일 인터페이스가 연결되며, 입력 오류·불일치를 검증 실패로 드러낸다. 다른 브랜치에 push하거나 모델 소스를 A에 복사하지 않았다.

## 2. 프로필과 변경하지 않은 기본 동작

config의 `source_profile`은 `pipeline_v1`(생략 시 기본) 또는 `lsy_step1`이다. `memory_selection_policy`는 `a_python_v1`(생략 시 기본) 또는 `backend_numpy_v1`이다. 알 수 없는 값·다른 준비 프로필의 재사용은 거부한다. 프로필을 바꾸려면 새 폴더에서 prepare를 실행한다. 예전에 만든 memory_selection.csv를 수정하지 않는다.

`a_python_v1`은 클래스별 정렬 ID에 같은 Python Random(seed)의 sample을 적용한다. `backend_numpy_v1`은 원본 train_labels.csv 행 순서에서 Episode를 제거한 뒤 NumPy default_rng(seed)로 클래스별100개를 선택하고 선택된 입력 위치를 정렬한다. Episode는 source ID 순서로 붙인다. 이 규칙은 현재 팀 memory_bank.build의 실제 선택·행 순서와 같다. 원래 데이터 분할이나 Episode를 다시 선정하는 옵션이 아니다.

미지정 기본 설정으로 생성하는 기존 여섯 파일은 과거 8조건 결과와 바이트가 같다. 연구 수량(Base9500/Episode500, 메모리Base1000+Episode500), 확률 허용 오차1e-6, Holdout 분리와 입력 해시 검사를 낮추지 않았다.

## 3. 새 모델 API와 같은 데이터 준비

PowerShell에서 현재 저장소 루트를 작업 폴더로 선택한다. Python 경로는 각자의 환경에 맞춘다.

```powershell
$pythonExe = '.\.venv\Scripts\python.exe'
$cfg = 'configs/a_step2_backend/cifar10_seed21_S1.json'
$prepared = 'artifacts/a_backend/cifar10_seed21_S1'
& $pythonExe scripts/a_step2.py prepare --config $cfg `
  --data-dir data --output-dir $prepared
```

기존 `configs/a_step2`는 원래 A 선택 정책이다. 새 `configs/a_step2_backend` 예제는 새 API와 같은 메모리 선정이다. 예제의 experiment_id/model_id/checkpoint_id는 사용자가 실제 실험 기록에 맞게 바꿀 선언값이다. 도구가 이 문자열을 DB에 등록하거나 진위를 인증하지 않는다. SVHN·다른 seed/scenario에서는 해당 값과 실제 데이터 루트를 함께 바꾼다. seed42는 기존 별도 `seed-data` 절차로 만든 seed42 폴더를 지정한다.

준비 metadata의 source_split_id/source_request_id는 기존 pipeline API에서 사용하는 ID다. canonical split_id/deletion_request_id와 서로 바꾸어 호출하지 않는다. sample_id_map.csv에는 canonical ID와 실제 source_sample_id가 함께 있다.

## 4. 이미 저장된 M1 NPZ 평가

새 API의 파일을 그대로 사용한다. 예를 들어 아래 파일은 상대 프로젝트의 artifacts 아래에 있다.

```text
models/<model_id>/base.pt
models/<model_id>/bank.npz
models/<model_id>/bank_after_m1.npz
unlearning/<unlearning_id>/predictions.npz
```

실제 폴더를 지정한다. bank.npz를 평가할 때는 before, bank_after_m1.npz에는 after를 사용한다.

```powershell
$savedCfg = 'configs/a_step2_backend/cifar10_seed21_S1_saved_npz.json'
$modelDir = 'C:\team_results\models\model_actual'
$predictions = 'C:\team_results\unlearning\unl_actual\predictions.npz'
& $pythonExe scripts/a_step2.py evaluate-backend --config $savedCfg `
  --backend-phase before --preparation-dir $prepared `
  --bank "$modelDir/bank.npz" --checkpoint "$modelDir/base.pt" `
  --predictions $predictions --output-dir artifacts/a_backend/saved_before
& $pythonExe scripts/a_step2.py evaluate-backend --config $savedCfg `
  --backend-phase after --preparation-dir $prepared `
  --bank "$modelDir/bank_after_m1.npz" --checkpoint "$modelDir/base.pt" `
  --predictions $predictions --output-dir artifacts/a_backend/saved_after
```

출력은 bank.json, probability_records.jsonl, metrics/metrics.csv, backend_evaluation_report.json이다.

`episode`를 `forget`에 명시적으로 대응시키고, ID로 A 정답과 결합한다. 양 단계의 확률·결합식·CNN 확률의 불변, 각 코호트의 완전한 ID 집합을 검사한다. NPZ에 다른 코호트를 추가한다면 config.eval_sets도 일치시킨다. ID/labels/before/after 배열이 빠진 입력이나 Holdout을 거부한다.

**저장된 확률만으로 최근접성·자기 제외·이웃 투표를 증명할 수 없다.** 이 경로는 `scope=probability_artifact_validation`, `nearest_neighbors_recomputed=false`이며 S2-06/S2-07은 BLOCKED다. 기록되지 않은 이웃을 생성하거나, 반올림된 API 확률을 재정규화해 통과시키지 않는다. 확률 전용 기록은 probability_records.jsonl에 저장한다. 기존의 엄격한 예측 검증기에 입력하면 이웃 부족으로 실패한다.

## 5. 정식 A 형식의 전체 평가 자료를 추론으로 생성

저장된 NPZ에 없는 Retain/Validation이나 이웃 정보가 필요하면 같은 Base checkpoint와 bank에서 전체 코호트를 추론한다. 모델을 학습하지 않는다.

```powershell
$teamBackend = 'C:\team_project_step2\backend'
& $pythonExe scripts/a_step2.py export-backend --config $cfg `
  --preparation-dir $prepared --bank "$modelDir/bank.npz" `
  --checkpoint "$modelDir/base.pt" --backend-dir $teamBackend `
  --raw-dir data/raw --output-dir artifacts/a_backend/export_before
& $pythonExe scripts/a_step2.py evaluate --config $cfg `
  --preparation-dir $prepared --bank artifacts/a_backend/export_before/bank.json `
  --predictions artifacts/a_backend/export_before/predictions.jsonl `
  --output-dir artifacts/a_backend/metrics_before
& $pythonExe scripts/a_step2.py validate-predictions --config $cfg `
  --preparation-dir $prepared --bank artifacts/a_backend/export_before/bank.json `
  --predictions artifacts/a_backend/export_before/predictions.jsonl `
  --query-features artifacts/a_backend/export_before/query_features.json `
  --output-dir artifacts/a_backend/neighbors_before
```

`--backend-dir`은 SpecCNN과 그 features/classifier가 정의된 외부 cnn.py 폴더다. KIMJUNHYUK 단독의 backend에는 이 모델 파일이 없으므로 별도로 체크아웃한 팀 Step2 코드 또는 이후 통합된 팀 코드를 지정한다. Flask 앱은 import하지 않는다. 선택한 외부 cnn.py는 로컬 Python 코드로 실행된다.

A ImageBatchLoader가 정규화한 CPU float32 NCHW를 모델에 한 번만 전달한다. checkpoint는 weights_only=True로 읽고 외부 모델에 strict load한다. 출력은 bank.json, predictions.jsonl, query_features.json, export_report.json이다. 모델·입력 파일의 불변, 전체 코호트의 coverage, 최근접성과 투표를 확인한 뒤 출력한다.

모델 구현은 외부 파일의 SpecCNN을 사용하고 A에서 다시 작성하지 않는다. bank_id는 NPZ 파일 SHA 앞16자리에서, feature_pipeline_id는 checkpoint SHA 앞16자리에서 유도한다. 원본 SHA 전체도 보존한다. 파일 내용이 다른 체크포인트는 feature ID도 달라지므로 M1 전후에는 같은 Base 파일을 사용한다. ID와 해시는 학습 출처 서명이 아니다. bank 특징이 실제로 그 모델의 학습 결과라는 인증은 별도이며 보고서는 false로 남긴다.

최근접 프로필 `backend_numpy_v1`은 bank 행 순서와 float32 계산으로 동률을 처리한다. 원본 API의 소수4자리 반올림은 적용하지 않는다. 자기 제외 후 후보5개가 필요하고, float32 norm overflow는 검증 오류다. 기본 A의 거리 다음 sample_id 정렬은 그대로 유지한다.

삭제 후는 `configs/a_step2_backend/cifar10_seed21_S1_after.json`과after bank로 export한다. 전후 예측·bank JSON이 생긴 뒤 기존verify-m1에 전달한다.

```powershell
$afterCfg = 'configs/a_step2_backend/cifar10_seed21_S1_after.json'
& $pythonExe scripts/a_step2.py export-backend --config $afterCfg `
  --preparation-dir $prepared --bank "$modelDir/bank_after_m1.npz" `
  --checkpoint "$modelDir/base.pt" --backend-dir $teamBackend `
  --raw-dir data/raw --output-dir artifacts/a_backend/export_after
& $pythonExe scripts/a_step2.py verify-m1 --config $afterCfg `
  --preparation-dir $prepared `
  --before-bank artifacts/a_backend/export_before/bank.json `
  --after-bank artifacts/a_backend/export_after/bank.json `
  --before-predictions artifacts/a_backend/export_before/predictions.jsonl `
  --after-predictions artifacts/a_backend/export_after/predictions.jsonl `
  --before-checkpoint "$modelDir/base.pt" --after-checkpoint "$modelDir/base.pt" `
  --output-dir artifacts/a_backend/m1_contract
```

같은 Base checkpoint를 지정하는 것은 이 연결 계층의 전제다. 과거 M1 작업이 실제로 CNN을 변경하지 않았다는 증거를 복원하는 기능은 아니다. 정식 프로젝트 완료에는 팀의 실제 학습 기록·원본 체크포인트·작업 증거가 필요하다.

## 6. LSY Step1 export 읽기

`configs/a_step2_backend/lsy_cifar10_seed21_S1.json`을 사용하고, 단일 dataset/seed의 split 폴더를 지정한다.

```powershell
& $pythonExe scripts/a_step2.py prepare `
  --config configs/a_step2_backend/lsy_cifar10_seed21_S1.json `
  --data-dir 'C:\legacy_project\backend_api\data\splits\cifar10_seed21' `
  --output-dir artifacts/a_backend/lsy_cifar10_seed21_S1
```

필요한 파일은 manifests/split_manifest.csv, labeled의 train_labels.csv/validation_labels.csv/public_test_labels.csv, 선택 시나리오의 deletion/S1_seed21/{base,episode}.csv다. S2는 deletion/S2_seed21_class3을 사용한다. 실제 원본 ID를 source_sample_id로 기록하고 canonical ID에 대응시킨다. 같은 seed라도 현 main과 같은 분할이라고 주장하지 않는다. ID·개수·정답·교집합과 LSY Episode 난수 규칙을 검사하며 Holdout 정답 파일은 읽지 않는다.

LSY CSV에는 원래 DB의 정수 ID와 split seed가 없다. source_split_id를 lsy_split_ 접두어로 구분하고 source_split_seed_verified=false를 남긴다. source_request_id는 CSV의 상대 삭제 폴더를 표시한다. 이 export만으로 DB 실험 출처를 확정하지 않는다. `seed-data`는 pipeline_v1 생성기이므로 LSY 프로필을 거부한다.

이미지 로더의 raw_dir에도 실제 공식 파일 위치를 지정한다. LSY SVHN은 보통 backend_api/data/raw/svhn에 train_32x32.mat와 test_32x32.mat가 있어 main의 공용 data/raw와 위치가 다르다. 다운로드하거나 디렉터리를 추측해 대체하지 않는다.

## 7. 작업 함수와 오류·출력 계약

| 함수 | 동작 |
|---|---|
| data_pipeline.step2_data.prepare_data | 출처 프로필과 메모리 정책에 따라 기존 여섯 준비 파일 생성 |
| evaluation.step2_backend.read_backend_bank | 안전한 NPZ를 canonical JSON 객체로 변환하고 A 선정 명단 검증 |
| evaluation.step2.evaluate_backend | 저장된 전후 NPZ의 선택 단계를 확률 전용으로 평가 |
| evaluation.step2.export_backend_predictions | 외부 팀 CNN으로 지원 코호트 전체의 정식 A 예측·이웃 내보내기 |
| evaluation.step2_neighbors.BackendNeighborIndex | bank를 한 번 배열화하여 backend 검색 규칙 재계산 |

worker 함수는 기존처럼 (config, inputs, output_dir, on_progress=None)와 RunResult(dict)를 사용한다. read_backend_bank는 파일을 쓰지 않는 변환 함수다. 기본 코호트 순서는 forget/retain/validation/public_test이며 서로 겹치지 않는다. output_dir는 새 폴더를 사용하고 기존 파일은 덮어쓰지 않는다. 자동 삭제·모델 학습·Git·네트워크 호출을 수행하지 않는다. CLI는 성공 code0, 입력·검증 실패 code1과 ProjectError JSON을 사용한다.

## 8. 검증과 남은 제약

```powershell
& $pythonExe -B -m unittest discover -s tests -v
```

검사에는 기본 계약 회귀, 출처·정책 누락과 불일치 차단, LSY 원본 ID·라벨·선정 보존, NPZ shape/dtype/중복/전후 확률/라벨/coverage 검사가 포함된다. 실제 모델 forward와 기존 A 평가기 연결, 기본 동률 규칙 유지, backend 동률·float32 규칙도 검사한다. 상세 기록은 [A 호환 검증 결과](A_STEP2_COMPATIBILITY_VALIDATION.md)를 읽는다.

이 계층은 상대 브랜치의 M1 실패 후409·DB 초기화·누락 import·UI 상태 문제를 수정하지 않는다. Step1 백엔드 설명은 [별도 문서](STEP1_BACKEND_REFERENCE.md)로 옮겨 다른 팀의 backend/README.md와 함께 둘 수 있게 했다. 기존 제약은 [KNOWN_LIMITATIONS](KNOWN_LIMITATIONS.md)에 남아 있다.
