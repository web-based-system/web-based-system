# A파트 Step 2: 구현 순서와 로컬 실행 안내

> 2026-11-14에 다른 브랜치의 NPZ·CNN·LSY CSV 연결 경로를 추가했다. 해당 파일을 사용할 때는 [브랜치 호환 안내](A_STEP2_BRANCH_COMPATIBILITY.md)의 프로필과 단계별 명령을 따른다. 아래 기존 형식의 기본 동작은 유지한다.

> 이 문서의 PC 경로와 “이미 생성된 8조건 자료”는 2026-11-13 작성자 로컬 개발 기록이다. 새 clone에는 `data/`, `artifacts/`, `.venv/`가 포함되지 않는다. 다른 PC의 설치·처음 실행은 [루트 README](../README.md)를 따르고, 실제 산출물은 재생성하거나 별도로 전달받는다. 아래의 네트워크 미사용 설명은 당시 로컬 구현·검증 작업의 범위다.

## 1. 이번 단계의 목표와 역할

과제의 Step 2 전체 목표는 실제 CNN·Memory Bank 예측과 삭제 전후 결과를 웹에서 확인하는 것이다. A는 그중 **데이터 공급과 결과 검증**을 담당한다. 근거는 `Project 6.pdf` 6·8·10~11·19쪽, `팀 공통개발 규격_v1.1.pdf` 1·3·7~9·16쪽이다. 두 문서는 요구사항의 근거로 읽었으며, 작업 중 외부 저장소·네트워크를 사용하지 않았다.

| 순서 | A가 해야 할 일 | 이번 구현 | 정식 검증에 추가로 필요한 것 |
| --- | --- | --- | --- |
| 1 | 기존 분할과 Base/Episode 확인 | 엄격한 CSV/ID/시드/수량/분포 검사 | 기존 Step 1의 원본 라벨 검증 |
| 2 | B에게 일관된 이미지 배치 공급 | canonical ID 어댑터, float32 NCHW, int64 라벨 | B가 이 입력을 중복 전처리하지 않고 사용 |
| 3 | 메모리 항목 선정: S2-03 | Base 클래스당 100 + Episode 전체 500 선정·기록 | B의 고정 Base CNN 128차원 특징 |
| 4 | 세 예측 검증: S2-06 | 스키마·확률·결합식·이웃·평가 ID 검사 | B의 실제 모델/메모리 예측 |
| 5 | 메모리 삭제 검증: S2-07 | Episode 0, Base 1,000, 특징·CNN 동일성 확인 | B의 삭제 전후 bank·예측·체크포인트 |
| 6 | 평가와 증거 저장 | Accuracy/클래스별 Accuracy/CE, long-form CSV, 검증 보고서 | 실제 예측을 받은 뒤 연구 결과 계산 |

CNN 학습·특징 추출·kNN 검색·M1 실행은 B의 `ml/`, API/작업/DB는 C, 화면은 D가 연결한다. 기존 `backend/app.py`와 HTML은 변경하지 않았다. 이번 A 모듈의 완성이 팀 전체 Step 2 완료를 뜻하지 않는다. Early/Late 일정, Reference, Gap/MIA 실험은 Step 3 범위다.

## 2. 현재 PC에서 확인할 파일

기존 프로젝트 두 복사본에 새 소스를 동일하게 반영한다. 실제 작업 기준 폴더는 `C:\Users\User\Documents\GitHub\web-based-system`, 기존 데이터·가상환경은 `C:\Users\User\Desktop\web-based-system-main`에 있다. 폴더 이름과 관계없이 이번 작업은 파일 읽기·쓰기만 사용한다.

```text
contracts/step2.py                     공통 설정·오류·파일 해시·출력 보호
data_pipeline/step2_data.py            prepare_data / ID 매핑 / 메모리 선정
data_pipeline/step2_loaders.py         ImageBatchLoader
data_pipeline/step2_seed.py            다른 시드 별도 생성·독립 비교
evaluation/step2_validation.py         bank / 예측 / M1 / state_dict 검증
evaluation/step2_metrics.py            예측 파일 읽기 / ID 결합 / 지표
evaluation/step2.py                    worker용 함수 모음
scripts/a_step2.py                    로컬 명령 진입점
scripts/make_step2_mock_fixture.py     합성 계약 예제 생성기
configs/a_step2/                       8개 연구 조건 JSON
fixtures/step2/                        명시적인 mock bank·예측·작은 tensor 예제
tests/                                단위·통합·CLI 검증
artifacts/a_step2_20261113/             이번 실제 데이터 준비와 검증 증거
```

[공통 계약](../contracts/README.md), [평가 모듈](../evaluation/README.md), [검증 결과](A_STEP2_VALIDATION.md)를 함께 읽는다.

생성 결과 `artifacts/`는 소스와 분리해 ignore한다. B에게 전달하는 ZIP에는 A 준비 명단·정답·설정과 검증 요약을 담고, Holdout 정답·원본 이미지·seed42 원본 형식 자료는 넣지 않는다.

## 3. 과정 1: 설정과 기존 데이터 확인

PowerShell에서 다음과 같이 기존 가상환경을 사용한다. 새 패키지 설치는 필요하지 않다. 현재 Parquet 엔진은 없으므로 Parquet 읽기는 별도 의존성 확인이 필요하다.

```powershell
$projectRoot = 'C:\Users\User\Documents\GitHub\web-based-system'
$pythonExe = 'C:\Users\User\Desktop\web-based-system-main\.venv\Scripts\python.exe'
$dataRoot = 'C:\Users\User\Desktop\web-based-system-main\data'
Set-Location -LiteralPath $projectRoot
& $pythonExe -B -m unittest discover -s tests
```

설정 예:

```json
{
  "schema_version": "1.1",
  "run_mode": "research",
  "dataset_id": "cifar10",
  "dataset_version": "v1",
  "seed": 21,
  "scenario": "S1"
}
```

`dataset_version=v1`은 팀 내부 버전이다. `seed`는 정수 21/42이며 bool·실수·문자열을 허용하지 않는다. CLI가 명령에 따라 `operation`을 확정하고 `a_step2_config.json`으로 보존한다. `run_mode=mock`은 연구 결과와 분리한다. 연구 수량을 줄이는 설정은 거부한다.

기존 seed 21 검증 명령은 Desktop 프로젝트에서 실행한다. GitHub 폴더에는 대용량 원본을 복사하지 않았다.

```powershell
& $pythonExe 'C:\Users\User\Desktop\web-based-system-main\data_pipeline\verify_reproducibility.py'
```

## 4. 과정 2: 시드 42를 기존 결과와 분리

이번 작업에서 시드 42 자료는 이미 `artifacts/a_step2_20261113/seed42_data`에 생성했다. 기존 seed 21은 그대로 둔다. 나중에 새 폴더에 재생성하려면:

```powershell
& $pythonExe scripts/a_step2.py seed-data `
  --config configs/a_step2/cifar10_seed42_S1.json `
  --data-dir $dataRoot `
  --output-dir artifacts/my_new_seed42_data
```

이 명령은 config의 seed로 **CIFAR-10과 SVHN, S1/S2를 함께** 생성한다. 원본은 `$dataRoot/raw`에서 재사용한다. 다운로드하지 않으며 출력 폴더가 비어 있지 않으면 실패한다. 네 Step 1 모듈에 경로와 seed를 명시하여 자식 프로세스로 실행하고, 별도 임시 폴더에서 다시 생성한 CSV 7개·PNG 1,000개와 비교한다.

기존 `verify_reproducibility.py`는 재생성 seed가 21로 고정되어 있다. 이 파일을 수정하지 않고 새 진입점에서 seed를 명시했다. 새 기록은 `step2_seed_record.json`이며 기존 `dataset_manifest.json`인 것처럼 저장하지 않는다. 새 기록의 검증 범위와 원본 Manifest 참조를 그대로 보존한다.

## 5. 과정 3: B에게 전달할 명단 생성

이번에는 8개 조건이 이미 `artifacts/a_step2_20261113/preparations/`에 있다. 다시 실행할 때는 새로운 출력 폴더를 지정한다:

```powershell
& $pythonExe scripts/a_step2.py prepare `
  --config configs/a_step2/cifar10_seed21_S1.json `
  --data-dir $dataRoot `
  --output-dir artifacts/my_new_cifar10_seed21_S1
```

시드 42에는 `--data-dir artifacts/a_step2_20261113/seed42_data`를 사용한다. 같은 seed의 모든 데이터셋·시나리오는 같은 원본 분할을 사용한다.

| 산출물 | 내용 |
| --- | --- |
| `sample_id_map.csv` | 해당 데이터셋 14,500개의 canonical ID ↔ 기존 ID ↔ 원본 인덱스 |
| `deletion_manifest.csv` | Train 10,000개 각각의 base/episode 소속 |
| `memory_selection.csv` | Base 1,000개 + Episode 500개, `sample_id,class_id,role` |
| `evaluation_labels.csv` | forget/retain/validation/public_test의 ID·정답, Holdout 없음 |
| `eval_sets.json` | 네 평가 집합과 정답 없는 Holdout의 ID 목록 |
| `data_preparation.json` | 설정·전체 해시·선정 정책·수량·클래스 순서·source ID 별칭 |
| `a_step2_config.json`, `run_result.json` | CLI가 확정한 설정과 상대 artifact 경로 |

**Base CNN 학습에는 `deletion_manifest.csv`의 Base 9,500개를 사용한다. `memory_selection.csv`의 Base 1,000개로 학습하는 것이 아니다.** 1,000개는 메모리 대표 표본이다.

Base 메모리 표본 선택의 난수 세부 방식은 과제가 지정하지 않아 이번 A 구현 정책으로 기록했다. 클래스 0~9 순서로, canonical ID가 정렬된 Base 후보에서 동일 `random.Random(seed)`의 `sample(...,100)`을 사용한다. Base는 클래스·ID순, Episode는 전체 ID순으로 저장한다. Episode는 요청의 500개를 전부 사용한다.

### ID 호환 규칙

Step 1은 `cifar10_train_000123`, 새 Step 2 계약은 `cifar10_v1_train_000123`이다. 기존 파일을 바꾸지 않고 매핑으로 연결한다. 새로운 split/del 해시 ID와 기존 API의 `source_split_id`/`source_request_id`도 함께 기록한다. 기존 API는 canonical ID나 새 del ID를 자동 인식하지 않는다. C/D는 매핑을 사용하거나 새 자원을 등록해야 한다. 관련 변경을 이미 API에 적용했다고 해석하지 않는다.

## 6. 과정 4: B가 이미지를 읽는 방법

```python
import csv
from data_pipeline.step2_loaders import ImageBatchLoader

prepared = "artifacts/a_step2_20261113/preparations/cifar10_seed21_S1"
raw = r"C:\Users\User\Desktop\web-based-system-main\data\raw"
loader = ImageBatchLoader(prepared, raw)
with open(prepared + "/deletion_manifest.csv", encoding="utf-8", newline="") as f:
    base_ids = [row["sample_id"] for row in csv.DictReader(f) if row["role"] == "base"]
batch = loader.load(base_ids[:50])
# batch: sample_ids / inputs float32 [N,3,32,32] / labels int64 [N]
```

입력은 CPU tensor이고 `(uint8/255 - 0.5)/0.5`가 이미 한 번 적용되어 있다. B가 같은 정규화를 다시 하지 않는다. 로더는 canonical/source ID를 명시적 매핑으로만 해석하고, 공식 원본의 라벨과 A 정답을 대조한다. 원본을 다운로드하지 않는다.

`loader.load_holdout(ids)`는 `sample_ids,inputs`만 반환한다. 일반 `load()`에 Holdout을 넣으면 거부하며 Holdout 정답 파일을 읽지 않는다. 이번 Step 2 평가기는 Holdout 평가를 제공하지 않는다.

## 7. 과정 5: B의 메모리·예측 받기

B에게 다음을 요청한다. 자세한 열/필드는 [계약 문서](../contracts/README.md)에 있다.

1. `memory_selection.csv`의 **정확한 1,500개 ID**에 고정 Base CNN의 128차원 특징을 붙인 bank.
2. 클래스 순서·`bank_id`·`feature_pipeline_id`가 기록된 메모리 메타데이터.
3. 같은 모델·체크포인트의 `model_probs`, `knn_probs`, `combined_probs`와 이웃 ID·거리.
4. M1 후 새 bank ID를 가진 Base 전용 bank, 삭제 전후 예측, CNN state_dict.
5. 실제 Base 학습 ID·설정·출처와 특징 파이프라인 provenance. 형식 검사만으로 실제 학습 출처를 증명하지 않는다.

bank는 `entries`에 `sample_id,class_id,role,feature_vector`를 담은 JSON 어댑터로 읽는다. 순수 검증 함수는 dict/list를 받으므로 B가 NPZ 등으로 저장했다면 읽은 배열을 이 구조에 맞춰 전달할 수도 있다. 별도 저장 형식을 지원한다고 가장하지 않는다.

Prediction 파일은 JSON 배열/JSONL/진짜 Parquet를 읽는다. 팀의 정식 보존 형식은 `model_predictions.parquet`다. 이 PC에는 Parquet 엔진이 없어 Parquet를 전달하면 `DEPENDENCY_MISSING`으로 실패한다. 자동 설치·인터넷 다운로드·확장자만 바꾼 가짜 Parquet는 하지 않는다. 현재 JSONL fixture는 로컬 계약 테스트 전용이며 Parquet 실파일 검증 증거가 아니다.

## 8. 과정 6: 검증·평가 명령

다음 경로는 B가 실제로 제공한 파일로 바꾼다. 아직 없는 파일의 성공 결과를 만들어 두지 않는다.

```powershell
$prepared = 'artifacts/a_step2_20261113/preparations/cifar10_seed21_S1'
$config = 'configs/a_step2/cifar10_seed21_S1.json'
& $pythonExe scripts/a_step2.py validate-bank --config $config `
  --preparation-dir $prepared --bank 'B_results/full_bank.json' `
  --output-dir artifacts/my_bank_check
& $pythonExe scripts/a_step2.py validate-predictions --config $config `
  --preparation-dir $prepared --bank 'B_results/full_bank.json' `
  --predictions 'B_results/model_predictions.parquet' `
  --output-dir artifacts/my_prediction_check
& $pythonExe scripts/a_step2.py evaluate --config $config `
  --preparation-dir $prepared --bank 'B_results/full_bank.json' `
  --predictions 'B_results/model_predictions.parquet' `
  --output-dir artifacts/my_metrics
```

평가는 선택된 eval_set 전체 ID를 요구한다. 성공한 일부 샘플만 골라 평가할 수 없다. 정답은 행 순서가 아닌 ID로 결합한다. 결과는 `metrics/metrics.csv`, `metrics/evaluation_report.json`이다. 삭제 후 Base 전용 bank에는 `--retain-only`를 추가한다.

확률 합·범위·배열 길이·클래스 순서·결합식의 절대 허용 오차는 `1e-6`이다. 이웃 자신의 ID 제외, 중복 없음, bank 소속, 거리순/동률 ID순, 균등 투표를 검사한다. `--query-features queries.json`을 추가하면 전체 bank에서 실제 cosine 최근접성도 재계산한다. JSON은 `{"feature_pipeline_id":"feat_...","features":{"sample_id":[128개 실수]}}` 구조다. 쿼리 특징이 없으면 보고서의 `nearest_neighbors_recomputed=false`이며 S2-05 전체 증명으로 사용하지 않는다. 0벡터 cosine 거리는 이번 어댑터 정책상 1이다.

설정에 `experiment_id/model_id/checkpoint_id/memory_bank_id/feature_pipeline_id`가 있으면 실제 입력과 대조한다. 단일 예측 파일에 여러 모델·체크포인트가 섞이면 실패한다. C가 발급한 실제 ID를 사용한다.

## 9. 과정 7: M1 결과 검증

```powershell
& $pythonExe scripts/a_step2.py verify-m1 --config $config `
  --preparation-dir $prepared `
  --before-bank 'B_results/full_bank.json' --after-bank 'B_results/retained_bank.json' `
  --before-predictions 'B_results/before.parquet' --after-predictions 'B_results/after.parquet' `
  --before-checkpoint 'B_results/cnn_before.pt' --after-checkpoint 'B_results/cnn_after.pt' `
  --output-dir artifacts/my_m1_check
```

삭제 후 Episode 0·Base 1,000, 새 bank ID, 유지된 Base ID/라벨/특징·고정 특징 파이프라인을 확인한다. CNN은 파일 전체 해시가 아니라 tensor의 키·shape·dtype·값을 비교한다. metadata/Optimizer 차이만으로 CNN 변경이라 판단하지 않는다. 동일 평가 ID의 모델 단독 확률도 같아야 한다. 모든 쿼리의 kNN 결과가 반드시 달라져야 한다는 조건은 두지 않는다.

체크포인트는 안전한 `torch.load(weights_only=True)`로 읽는다. NumPy RNG 같은 객체 때문에 전체 체크포인트를 읽을 수 없으면 B가 별도의 tensor-only `state_dict`를 제공하고 원본 체크포인트와의 해시 연결을 기록해야 한다. 안전하지 않은 pickle 로딩으로 자동 재시도하지 않는다.

검증 작업은 삭제 전후 bank·예측을 `evidence/`에 복사해 보존한다. full checkpoint 자체의 보존은 B/C의 원래 산출물 관리와 연결한다. 설정의 전역 `memory_bank_id`는 M1 입력(full) bank를 뜻한다. `before_memory_bank_id`/`after_memory_bank_id`로 각각 지정할 수 있다. 필요하면 `before_prediction_context`/`after_prediction_context` 객체로 서로 다른 체크포인트·실험 ID를 명시한다. 전역 `experiment_id`는 결과(after)에 바인딩한다.

## 10. mock 예제로 지금 확인하기

```powershell
$mock = 'fixtures/step2'
& $pythonExe scripts/a_step2.py validate-predictions --config "$mock/config.json" `
  --preparation-dir "$mock/preparation" --bank "$mock/before_bank.json" `
  --predictions "$mock/before_predictions.jsonl" --query-features "$mock/query_features.json" `
  --output-dir artifacts/my_mock_prediction_check
```

제공된 예제는 합성 bank 12개·예측 2개·작은 tensor 파일이며 실제 CNN이 아니다. 연구 수량 검사를 통과시키려고 mock을 research로 바꾸면 안 된다. 전체 테스트는 이 예제의 CLI 왕복, 잘못된 확률·ID·해시·메모리·CNN 변경 거부까지 포함한다.

## 11. 다음 팀원 연결과 완료 판단

A가 이미 한 일은 실제 8조건 데이터/메모리 선정과 검증기 구현이다. `verification_results.csv`에서 `A2-DATA=PASS`이고, 실제 B 산출물이 없는 `S2-03/S2-06/S2-07`은 `BLOCKED`다. `features_source_provenance_verified=false`는 이 도구가 실제 Base 학습 출처를 인증하지 않는다는 뜻이다.

B에게는 해당 조건의 준비 폴더, 이 문서, [계약](../contracts/README.md), [평가 인터페이스](../evaluation/README.md)를 전달한다. B는 Base 9,500 학습·고정 특징·메모리·예측·M1 결과를 만든다. A는 실제 파일로 위 검증을 다시 실행한다. 그 후 C/D가 자원 등록·API·화면 수치를 연결하고 팀 전체 Step 2 완료 기준을 확인한다.
