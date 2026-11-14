# Project 6 — 데이터 관리 웹 프로그램과 A파트 Step 2

CIFAR-10/SVHN의 데이터 분할·삭제 요청을 관리하는 기존 Flask 웹 프로그램에, A파트의 Step 2 데이터 준비·이미지 로더·모델 결과 검증·기본 평가를 추가한 저장소다.

현재 A 코드는 **B에게 정확한 입력을 제공하고, B가 만든 Memory Bank·예측·M1 결과를 검증**한다. CNN 학습과 메모리 생성·삭제는 B, 작업/API/DB 연결은 C, 화면 연결은 D의 담당이다. A의 호환 계층은 기존 팀 CNN과 산출물을 읽어 평가용 추론 자료를 내보낸다. 기존 화면은 Step 1 기능이며 새 A 작업을 실행하는 Step 2 화면/API는 아직 연결하지 않았다.

다른 브랜치의 파일을 연결할 때는 [브랜치 호환 안내](docs/A_STEP2_BRANCH_COMPATIBILITY.md)를 먼저 읽는다. 새 API의 NPZ를 그대로 평가하거나, 외부 팀 체크포인트로 전체 평가 명단과 이웃을 A JSONL 형식으로 내보낼 수 있다. LSY의 예전 CSV도 별도 출처 프로필로 읽는다.

## 1. 현재 구현·검증 상태

| 항목 | 상태와 범위 |
| --- | --- |
| Step 1 | 원본 다운로드, 분할, Episode 생성, 정답·파일 기록, 기존 웹 API/화면 |
| A Step 2 코드 | 입력/ID 어댑터, 메모리 표본 선정, 이미지 배치, bank·예측·M1 검사, Accuracy/CE 평가, 로컬 CLI |
| 로컬 테스트 | 기존76개와 호환·오류 경로 검사를 포함. 최신 개수·범위는 [호환 검증 결과](docs/A_STEP2_COMPATIBILITY_VALIDATION.md) 참고 |
| 실제 데이터 준비 | CIFAR-10/SVHN × seed21/42 × S1/S2, 8조건의 선정·재현성·공식 이미지 로더 확인 |
| S2-03·S2-06·S2-07 정식 연구 검사 | 실제 B의 특징·예측·삭제 전후 체크포인트가 없어 BLOCKED |
| Parquet 실파일 | 현재 검증 환경에 pyarrow가 없어 미검증. 없으면 DEPENDENCY_MISSING |
| Step 3 | Early/Late 일정, Reference, Gap/MIA 계산은 이번 A Step 2 구현 범위 밖 |

검증 기록은 [A Step 2 결과](docs/A_STEP2_VALIDATION.md)와 [기존 문서화 검증](docs/REVIEW_AND_VALIDATION.md)에 있다. 과거 로컬 검증 통과를 다른 PC의 새 실행 결과로 해석하지 않는다. mock 성공을 연구 결과로 사용하지 않는다.

**새로 받은 저장소에는 원본 데이터·실제 실험 산출물·가상환경이 없다.** `data/`, `artifacts/`, `.venv/`, DB는 ignore 대상이다. 저장소에 포함된 `fixtures/step2`만 작은 합성 예제다. 문서에 나오는 작성자 PC의 8조건 결과는 원격 저장소에 포함되지 않으므로 아래 명령으로 직접 생성하거나 별도로 전달받아야 한다.

## 2. 전체 실행 흐름

```mermaid
flowchart TD
    RAW[공식 원본] --> S1[Step 1 CSV 생성·검증]
    S1 --> PREP[prepare_data: ID 매핑·Base/Episode·메모리 선정]
    PREP --> LOADER[ImageBatchLoader: 이미지 tensor·정답]
    LOADER --> B[B의 모델·특징·메모리·예측·M1]
    PREP --> CHECK[A의 bank·예측·M1 검증]
    B --> CHECK
    CHECK --> EVAL[Accuracy·Cross-Entropy·검증 보고서]
    CFG[config JSON] --> CLI[scripts/a_step2.py]
    CLI --> PREP
    CLI --> CHECK
    CLI --> EVAL
```

데이터 준비는 이미지를 모델로 실행하지 않는다. `validate_*`는 결과를 검사하며 실제 삭제를 수행하지 않는다. `evaluate()`는 저장된 예측으로 수치를 계산한다.

## 3. 파일별 기능과 주요 함수

| 파일 | 기능·주요 코드 |
| --- | --- |
| `contracts/step2.py` | `ProjectError`, 설정·클래스 순서 검사, 파일/JSON SHA-256, 필수 해시 검사, 출력 보호, progress/RunResult |
| `data_pipeline/step2_data.py` | `load_step1_inputs`, `canonical_sample_id`, `select_memory_samples`, `prepare_data` |
| `data_pipeline/step2_loaders.py` | `ImageBatchLoader`, `resolve_sample_id`, `load`, `load_holdout` |
| `data_pipeline/step2_seed.py` | `prepare_seed_data`: 기존 원본으로 새 seed 생성·별도 프로세스 재현 비교 |
| `data_pipeline/step2_legacy.py` | LSY CSV의 원본 ID·분할·Episode를 보존하는 명시적 입력 어댑터 |
| `evaluation/step2_validation.py` | `validate_memory_bank`, `validate_prediction_records`, `compare_state_dicts`, `validate_m1` |
| `evaluation/step2_metrics.py` | `read_prediction_file`, `calculate_metric_rows`, `evaluate` |
| `evaluation/step2_backend.py` | 안전한 NPZ bank 변환, 저장된 M1 확률의 제한 범위 평가 |
| `evaluation/step2_backend_export.py` | 외부 팀 CNN·체크포인트로 전체 평가용 예측·이웃 내보내기 |
| `evaluation/step2_neighbors.py` | 선언된 backend float32·행 순서 검색 규칙의 독립 재계산 |
| `evaluation/step2.py` | C worker가 사용할 공개 함수 import 경로 |
| `scripts/a_step2.py` | 명령/옵션 해석, 설정 확정, 작업 호출, 오류·검증 기록 저장 |
| `scripts/make_step2_mock_fixture.py` | 모델 학습 없이 작은 합성 bank·예측·tensor 예제 생성 |
| `configs/a_step2/*.json` | 데이터셋×seed×시나리오의 연구 조건 8개 |
| `configs/a_step2_backend/*.json` | 새 API와 같은 메모리 선정, 전후 평가, LSY 입력 예제 |
| `fixtures/step2/` | 명시적 mock 설정·bank·예측·질의 특징·작은 체크포인트 |
| `tests/test_step2_data.py` | CSV/ID/선정 재현성, 이미지 변환, Holdout 분리 검사 |
| `tests/test_step2_validation.py` | bank·확률·이웃·삭제 전후 CNN 검사 |
| `tests/test_step2_metrics.py` | ID 정답 결합, 지표 손계산 비교, 파일·해시·coverage 검사 |
| `tests/test_step2_cli.py` | 실제 CLI 연결, 설정 대조, 출력 보호, seed 출력 경로 검사 |
| `tests/test_step2_*compat.py`, `test_step2_backend_*.py` | 프로필 바인딩, NPZ 변환, 외부 모델 추론·평가, 오류 경로 회귀 |

기존 Step 1 및 웹 파일은 다음과 같다. 이 Python 코드의 실행 로직은 이번 A Step 2에서 변경하지 않았다.

| 파일 | 역할 |
| --- | --- |
| `data_pipeline/load_dataset.py` | CIFAR-10/SVHN 공식 train/test 다운로드·로딩 |
| `data_pipeline/split_dataset.py` | 네 집합의 명단·라벨 CSV와 Holdout PNG 생성 |
| `data_pipeline/create_episode.py` | Train에서 S1/S2의 Episode를 선정하여 요청 CSV 저장 |
| `data_pipeline/validate_labels.py` | CSV ID·출처·수량·공식 라벨·Holdout 경로 검사 |
| `data_pipeline/validate_requests.py` | Base/Episode 구성·요청 수량·재선택 일치 검사 |
| `data_pipeline/record_dataset.py` | 원본·CSV·PNG·환경·소스 파일 해시 기록 |
| `data_pipeline/verify_reproducibility.py` | 별도 프로세스 재생성 후 CSV·PNG 비교; 일반 CLI는 seed21 기준 |
| `backend/app.py` | 기존 Flask Dataset/분할/삭제 요청 API, SQLite 요약, 원본 이미지 조회 |
| `frontend/templates/index.html` | 기존 Step 1 HTML·CSS·JavaScript 단일 화면 |

`__init__.py`는 패키지 또는 공개 이름을 정리한다. 자세한 설명은 [데이터](data_pipeline/README.md), [평가](evaluation/README.md), [공통 계약](contracts/README.md), [Backend](docs/STEP1_BACKEND_REFERENCE.md), [Frontend](frontend/README.md)에 있다.

## 4. 환경 준비

모든 명령은 **저장소 최상위 폴더의 Windows PowerShell** 기준이다. 가상환경 Python을 직접 호출하므로 Activate.ps1 실행은 필수가 아니다.

```powershell
python -m venv .venv
$pythonExe = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $pythonExe -m pip install --upgrade pip
```

A의 실제 데이터 검증 환경은 Python3.14.6, numpy2.5.4, torch2.15.0+cpu, torchvision0.29.2+cpu, scipy1.18.1, Pillow13.0.0이었다. 데이터 준비·로더·tensor 검사에 필요한 패키지는 다음과 같다. 아래 버전은 기존 저장소/검증 환경의 기록이며 모든 OS·Python·장비에서의 설치 보장을 뜻하지 않는다.

```powershell
& $pythonExe -m pip install numpy==2.5.4 torch==2.15.0 torchvision==0.29.2 scipy==1.18.1 pillow==13.0.0
& $pythonExe -m pip check
```

이미 해당 패키지가 있는 기존 가상환경이면 설치를 반복할 필요 없다. torch의 CPU/CUDA 배포 선택은 사용 장비에 맞춰야 한다. 생성 데이터의 `dataset_manifest.json`에 실제 설치 버전을 기록한다.

`requirements.txt`는 기존 환경 전체의 고정 버전 기록이다. torchaudio·pandas·scikit-learn처럼 현재 코드가 직접 사용하지 않는 패키지도 포함하며, 전체 목록의 새 환경 설치는 검증하지 않았다. 전체 환경을 복원하려면 목록과 설치 결과를 확인하여 사용한다. 실행 중 `pip freeze > requirements.txt`로 팀 파일을 무조건 덮어쓰지 않는다.

| 선택 기능 | 추가 환경 |
| --- | --- |
| 기존 웹 서버 | Flask, flask-restx, Flask-SQLAlchemy 및 전이 의존성; 저장소의 버전 기록 참고 |
| Parquet 읽기 | `pyarrow`; 모듈이 자동 설치하지 않음 |
| 단위 테스트 | Python unittest와 위 A 패키지; pytest는 필요 없음 |

작성자 PC의 기존 환경을 그대로 쓸 경우에만 아래 경로로 `$pythonExe`를 바꿀 수 있다. 다른 PC에는 이 경로가 없다.

```powershell
$pythonExe = 'C:\Users\User\Desktop\web-based-system-main\.venv\Scripts\python.exe'
```

## 5. 원본 없이 먼저 실행하는 mock 예제

아래는 저장소에 포함된 **Base10/Episode2, 합성 예측2개**로 CLI 연결을 확인한다. 공식 이미지·학습된 CNN을 사용한 연구 결과가 아니다. 출력 폴더는 새 경로를 사용하며, 재실행할 때는 폴더 이름을 바꾼다.

```powershell
$mock = 'fixtures/step2'
& $pythonExe -B -m unittest discover -s tests

& $pythonExe scripts/a_step2.py validate-bank `
  --config "$mock/config.json" --preparation-dir "$mock/preparation" `
  --bank "$mock/before_bank.json" --output-dir artifacts/quickstart_bank

& $pythonExe scripts/a_step2.py validate-predictions `
  --config "$mock/config.json" --preparation-dir "$mock/preparation" `
  --bank "$mock/before_bank.json" --predictions "$mock/before_predictions.jsonl" `
  --query-features "$mock/query_features.json" --output-dir artifacts/quickstart_predictions

& $pythonExe scripts/a_step2.py evaluate `
  --config "$mock/config.json" --preparation-dir "$mock/preparation" `
  --bank "$mock/before_bank.json" --predictions "$mock/before_predictions.jsonl" `
  --output-dir artifacts/quickstart_metrics

& $pythonExe scripts/a_step2.py verify-m1 `
  --config "$mock/config.json" --preparation-dir "$mock/preparation" `
  --before-bank "$mock/before_bank.json" --after-bank "$mock/after_bank.json" `
  --before-predictions "$mock/before_predictions.jsonl" --after-predictions "$mock/after_predictions.jsonl" `
  --before-checkpoint "$mock/before_checkpoint.pt" --after-checkpoint "$mock/after_checkpoint.pt" `
  --output-dir artifacts/quickstart_m1
```

실행 결과는 `run_result.json`, 확정 설정은 `a_step2_config.json`에서 확인한다. 검증 결과는 `validation_report.json`/`verification_results.csv`, 평가 결과는 `metrics/metrics.csv`/`metrics/evaluation_report.json`에 저장된다.

새 fixture가 필요하면 아래 생성기를 **새 폴더**에 실행한다. 저장소의 예제를 덮어쓰지 않는다. `.pt` 두 개는 각각 약2KB인 합성 tensor 예제이며 학습된 CNN 파일이 아니다.

fixture의 준비 기록에는 파일 바이트의 SHA-256이 들어 있다. `.gitattributes`는 `fixtures/step2/`의 자동 줄바꿈 변환을 막아 JSON의 LF와 CSV의 CRLF를 그대로 보존한다. 예제를 편집했다면 변경된 파일과 준비 기록의 해시를 함께 검토해야 한다.

```powershell
& $pythonExe scripts/make_step2_mock_fixture.py --output-dir artifacts/new_mock_fixture
```

## 6. 실제 데이터 준비: Step 1 → Step 2

### 6.1 처음 준비하는 seed21 데이터

다음 순서로 한 명령씩 성공을 확인한다. 다운로드는 `load_dataset.py`에서만 한다. 이후 단계는 내려받은 원본을 사용한다.

```powershell
& $pythonExe data_pipeline/load_dataset.py
& $pythonExe data_pipeline/split_dataset.py
& $pythonExe data_pipeline/create_episode.py
& $pythonExe data_pipeline/validate_labels.py
& $pythonExe data_pipeline/validate_requests.py
& $pythonExe data_pipeline/record_dataset.py
& $pythonExe data_pipeline/verify_reproducibility.py
```

이미 산출물이 있는 폴더에서는 생성 단계부터 반복하지 않는다. 생성기는 기존 CSV/기록을 보호하기 위해 실패한다. 코드 주석·개행·requirements도 소스 해시를 바꾸므로 기록 갱신이 필요하면 [Manifest 갱신 절차](data_pipeline/README.md)를 따른다.

### 6.2 다른 seed를 별도 생성

```powershell
& $pythonExe scripts/a_step2.py seed-data `
  --config configs/a_step2/cifar10_seed42_S1.json --data-dir data `
  --output-dir artifacts/seed42_data
```

config의 seed를 적용해 **두 데이터셋·S1/S2를 함께** 생성한다. `data/raw`를 읽고 기존 data는 수정하지 않는다. 별도 프로세스에서 두 번 생성한 CSV7개·Holdout PNG1,000개를 비교하여 `step2_seed_record.json`을 남긴다. 기존 verifier의 seed21 고정 동작을 바꾸지 않는 새 진입점이며, 새 기록을 기존 `dataset_manifest.json`으로 위장하지 않는다.

### 6.3 요청 하나의 A 입력 생성

```powershell
& $pythonExe scripts/a_step2.py prepare `
  --config configs/a_step2/cifar10_seed21_S1.json --data-dir data `
  --output-dir artifacts/prepared/cifar10_seed21_S1

& $pythonExe scripts/a_step2.py prepare `
  --config configs/a_step2/svhn_seed42_S2.json --data-dir artifacts/seed42_data `
  --output-dir artifacts/prepared/svhn_seed42_S2
```

같은 방식으로 configs/a_step2의 8조건을 실행할 수 있다. seed21 CSV에 seed42 설정을 적용하면 시드 불일치로 실패한다.

| 준비 파일 | 데이터셋 하나 기준 내용 |
| --- | --- |
| `sample_id_map.csv` | 전체 14,500개의 canonical ID·기존 ID·원본 위치 |
| `deletion_manifest.csv` | Train 10,000개의 base/episode 소속 |
| `memory_selection.csv` | Base 1,000개와 Episode 500개의 sample_id,class_id,role |
| `evaluation_labels.csv` | forget500/retain9500/validation2000/public_test2000의 ID·정답 |
| `eval_sets.json` | 평가 집합별 ID 목록, Holdout은 정답 없는 ID만 포함 |
| `data_preparation.json` | 설정·수량·클래스 순서·선정 정책·전체 해시·입출력 해시 |

**CNN의 Base 학습에는 9,500개를 사용한다. Memory Bank의 Base 대표 표본 1,000개와는 용도가 다르다.** S1의 Episode는 클래스마다 50개, S2는 클래스3에서 500개다. Base 메모리는 클래스마다 100개를 선정한다.

Base 선정 정책은 정렬된 canonical ID 후보에 `random.Random(seed)`를 사용해 클래스0~9 순서로100개씩 sample하는 것이다. Episode는 전부 포함한다. 이 세부 난수 정책은 과제가 정한 수량과 구분하여 metadata에 기록한다.

## 7. 이미지 로더와 ID 호환

기존 ID `cifar10_train_000123`은 그대로 보존한다. Step 2 ID는 `cifar10_v1_train_000123`이고 매핑 파일에 둘을 함께 기록한다. 새 split/del ID와 기존 API ID는 다르며 `source_split_id`/`source_request_id`가 연결 별칭이다. 기존 HTTP API는 canonical ID를 자동 인식하지 않으므로 C/D가 매핑 또는 자원 등록을 연결해야 한다.

```python
import csv
from data_pipeline.step2_loaders import ImageBatchLoader

prepared = "artifacts/prepared/cifar10_seed21_S1"
loader = ImageBatchLoader(prepared, "data/raw")
with open(prepared + "/deletion_manifest.csv", encoding="utf-8", newline="") as file:
    base_ids = [row["sample_id"] for row in csv.DictReader(file) if row["role"] == "base"]
batch = loader.load(base_ids[:50])
# sample_ids: canonical ID list
# inputs: CPU float32 [50,3,32,32]
# labels: int64 [50]
```

정규화 `(uint8/255 - 0.5)/0.5`는 A 로더에서 한 번 적용한다. B가 중복 적용하지 않는다. 일반 load는 공식 원본 라벨과 준비 정답을 대조하고 Holdout ID를 거부한다. `load_holdout(ids)`는 sample_ids/inputs만 반환하며 holdout_labels.csv를 읽지 않는다. 이번 Step 2 평가도 Holdout을 거부한다.

## 8. B 결과의 형식과 검사

bank JSON은 schema_version/run_mode/bank_id/feature_pipeline_id/class_names와 entries를 가진다. 각 entry는 sample_id,class_id,role,feature_vector(유한 실수128개)다. A의 선정 명단과 정확히 일치해야 한다. B가 다른 파일 형식을 쓰면 읽은 배열을 같은 dict 구조로 전달할 수 있다. 실제 예시는 [mock bank](fixtures/step2/before_bank.json), 상세 계약은 [contracts](contracts/README.md)에 있다.

예측 한 행의 필수 키는 다음과 같다. 배열/필드 값이 포함된 실제 합성 예제는 [JSONL fixture](fixtures/step2/before_predictions.jsonl)를 참고한다.

```text
schema_version,run_mode,experiment_id,model_id,checkpoint_id,phase,step,
sample_id,eval_set,modality,class_names,memory_bank_id,feature_pipeline_id,
model_probs,knn_probs,combined_probs,neighbor_ids,neighbor_distances
```

각 확률 배열은 클래스 순서대로10개, 유한한0~1, 합1이어야 하며 `combined=0.8*model+0.2*knn`, 절대 오차1e-6을 적용한다. 선택 필드 cnn_probs가 있으면 model_probs와 같아야 한다. 이웃은 자기 ID를 제외하고 중복 없이 k=min(5,후보 수), 거리순/동률 ID순이며 knn_probs는 균등 투표다.

### 8.1 실제 bank·예측·평가

`B_results`는 B가 제공한 실제 경로로 바꾼다. 아래 파일은 저장소에 포함되어 있지 않다.

```powershell
$config = 'configs/a_step2/cifar10_seed21_S1.json'
$prepared = 'artifacts/prepared/cifar10_seed21_S1'
& $pythonExe scripts/a_step2.py validate-bank --config $config `
  --preparation-dir $prepared --bank B_results/full_bank.json --output-dir artifacts/bank_check
& $pythonExe scripts/a_step2.py validate-predictions --config $config `
  --preparation-dir $prepared --bank B_results/full_bank.json `
  --predictions B_results/model_predictions.parquet --output-dir artifacts/prediction_check
& $pythonExe scripts/a_step2.py evaluate --config $config `
  --preparation-dir $prepared --bank B_results/full_bank.json `
  --predictions B_results/model_predictions.parquet --output-dir artifacts/metrics
```

JSON 배열·JSONL·Parquet를 지원하지만 Parquet를 읽으려면 pyarrow가 필요하다. 정식 저장 형식인 model_predictions.parquet 대신 확장자만 바꾼 JSON을 사용하지 않는다. 실제 Parquet 파일의 검증은 해당 의존성을 갖춘 환경에서 별도로 수행한다.

선택한 eval_set의 전체 ID에 대한 예측이 필요하다. 성공한 일부 샘플의 예측만 골라 평가할 수 없다. 삭제 후 Base 전용 bank에는 `--retain-only`를 지정하고, 설정의 memory_bank_id도 실제 새 bank를 가리키도록 한다.

`--query-features queries.json`을 전달하면 실제 cosine 최근접성을 다시 계산한다. 파일에는 feature_pipeline_id와 features(ID→128vector)를 담는다. 쿼리 특징이 없으면 `nearest_neighbors_recomputed=false`이며 S2-05 전체를 입증한 결과로 사용하지 않는다. 이 어댑터의 정책상 0vector의 cosine 거리는 1이다.

### 8.2 M1 삭제 전후

```powershell
& $pythonExe scripts/a_step2.py verify-m1 --config $config --preparation-dir $prepared `
  --before-bank B_results/full_bank.json --after-bank B_results/retained_bank.json `
  --before-predictions B_results/before.parquet --after-predictions B_results/after.parquet `
  --before-checkpoint B_results/cnn_before.pt --after-checkpoint B_results/cnn_after.pt `
  --output-dir artifacts/m1_check
```

M1 이후 새 bank_id, Episode0·Base1000, 고정된 feature_pipeline_id, 남은 Base의 ID·라벨·특징이 유지되는지 확인한다. CNN은 checkpoint 전체의 filehash가 아닌 state_dict의 키·shape·dtype·값을 비교하고, 동일 평가 ID의 model_probs도 확인한다. 모든 이미지의 kNN 예측이 바뀌어야 한다는 조건은 없다. 삭제 전후 bank와 예측은 검증 출력의 evidence/에 보존한다.

checkpoint는 `torch.load(weights_only=True)`로 읽는다. 복잡한 checkpoint를 읽을 수 없으면 B가 tensor-only state_dict와 원래 checkpoint의 대응 정보·hash를 제공해야 한다. 안전하지 않은 pickle 로딩으로 자동 전환하지 않는다.

## 9. 평가 값·설정·결과 계약

Accuracy, 클래스별 Accuracy, 자연로그 Cross-Entropy를 model/knn/combined 각각에 대해 계산한다. 정답은 행 순서가 아닌 sample_id로 결합한다. CE는 0 확률에 명시적인 1e-12 하한을 적용하고, argmax 동률이면 가장 작은 클래스 ID를 선택한다. 평가 대상이 없는 class는 not_applicable/null, 아직 계산하지 않은 Reference/MIA 지표는 pending/null로 기록하며 0점으로 대체하지 않는다.

metrics.csv의 열 순서:

```text
schema_version,run_mode,experiment_id,comparison_group_id,model_id,
reference_model_id,reference_policy,eval_set,prediction_type,metric_name,
class_id,value,n_samples,unit,status
```

config의 필수 항목은 schema_version="1.1", run_mode=mock/research, dataset_id=cifar10/svhn, dataset_version=v1, seed=정수21/42, scenario=S1/S2다. CLI가 operation을 확정한다. 연구 수량 override는 거부하며, 축소 mock은 memory_base_per_class/memory_episode_count를 명시하여 구분한다.

config에 experiment_id/model_id/checkpoint_id/memory_bank_id/feature_pipeline_id가 있으면 실제 파일의 context와 대조한다. M1에서 전역 memory_bank_id는 before(full)를 뜻하며, before_memory_bank_id/after_memory_bank_id로 각각 지정할 수 있다. before_prediction_context/after_prediction_context는 서로 다른 삭제 전후 checkpoint·실험을 명시할 때 사용한다. 전역 experiment_id는 after에 바인딩한다. UUID 발급·DB 등록 검증은 C의 담당이며, 이 A 코드가 등록된 자원의 진위를 인증하지는 않는다.

worker에서는 다음 공통 함수를 호출한다. Flask·DB는 필요하지 않다.

```python
from data_pipeline.step2_data import prepare_data
from evaluation.step2 import evaluate

prepared_result = prepare_data(config, {"data_dir": data_root}, output_dir, on_progress)
metric_result = evaluate(config, {
    "preparation_dir": prepared_dir,
    "predictions": predictions_path,
    "memory_bank": bank_path,
}, metrics_dir, on_progress)
```

config에 operation을 지정하면 호출 함수에 맞는 prepare_data/evaluate를 사용한다. RunResult는 artifacts의 kind·상대 경로 path와 cost(실측 elapsed_seconds,gradient_updates=0)를 반환한다. progress는 stage/current/total/unit 형식이다. 실패는 ProjectError(code,message,details)로 전달하며 CLI 종료 code는 1이다. 성공하면 JSON과 code0을 반환한다. 주요 오류는 INVALID_CONFIG/CONFLICT/VALIDATION_FAILED/DEPENDENCY_MISSING/RUN_FAILED다.

기존 출력은 덮어쓰지 않는다. 중간에 실패한 폴더는 자동 삭제하지 않으며, 원인을 확인한 뒤 새 output_dir에서 다시 실행한다. 여러 파일을 하나의 transaction으로 묶는 기능은 없다. hash는 파일 변경을 탐지하기 위한 값이며 서명이나 학습된 모델의 출처 증명이 아니다. `features_source_provenance_verified=false`가 나타내는 검증 범위도 유지한다.

## 10. 기존 웹 실행

Flask 계열 의존성과 data/raw를 준비한 환경에서 실행한다.

```powershell
& $pythonExe backend/app.py
```

화면은 `http://127.0.0.1:5000/`, API 문서는 `/api/docs`, 스키마는 `/api/swagger.json`이다. 기본 SQLite는 Flask instance_path 기준 `backend/instance/pipeline_api.db`에 생성되며 `DATABASE_URL`로 바꿀 수 있다. import 자체가 `db.create_all()`을 호출하고 개발 서버는 debug=True다.

기존 API는 datasets 목록/summary, splits 생성/조회, deletion-requests 생성/조회, sample PNG 조회를 제공한다. 모델 학습·Step 2 예측·작업 API가 새 A 모듈과 자동 연결된 것은 아니다. 알려진 기존 문제는 [현재 제약](docs/KNOWN_LIMITATIONS.md)에 기록했다.

## 11. 팀원·AI 에이전트가 읽을 순서

1. 이 README에서 실행 범위·mock·새 데이터 생성 순서를 확인한다.
2. [A 과정별 안내](docs/A_STEP2_GUIDE.md)와 [공통 계약](contracts/README.md)을 읽는다. 작성자 PC의 경로·이미 생성된 파일 안내는 로컬 기록으로 구분한다.
3. `scripts/a_step2.py` → `step2_data.py` → `step2_loaders.py` → `step2_validation.py` → `step2_metrics.py` 순으로 구현을 읽는다.
4. [평가 설명](evaluation/README.md), [Step 1 알고리즘](data_pipeline/README.md), [기존 재구현 안내](docs/AI_IMPLEMENTATION_GUIDE.md), 테스트의 정상/실패 사례를 함께 확인한다.
5. B의 실제 학습 출처·특징·예측·삭제 전후 파일을 받아 연구 검증을 다시 수행하고 C/D가 자원·API·화면을 연결한다.

`data/`, `artifacts/`, `.venv/`, `instance/`, Python 캐시는 Git에서 제외한다. 원본·정답·모델·실제 산출물은 별도 관리하고 hash를 보존한다. 소스와 문서, 작은 mock fixture만 이 저장소에서 공유한다.

## 12. 다른 브랜치의 모델·파일과 연결

새 Step2 API의 메모리와 연결할 때 config에 `memory_selection_policy="backend_numpy_v1"`을 지정하고 새 폴더에서 prepare한다. 기본 `a_python_v1` 결과를 수정해 재사용하지 않는다. 원본 train CSV 행 순서까지 보존하여 backend의 실제 선정과 일치시킨다.

- `evaluate-backend`: `bank.npz`, `base.pt`, `predictions.npz`를 읽어 저장된 코호트의 Accuracy/CE를 계산한다. 이웃이 없는 확률 파일은 정식 예측·M1 완료 증거가 아니다.
- `export-backend`: 외부 팀의 `backend/cnn.py`와 같은 Base checkpoint를 CPU로 읽어 전체 평가 명단의 bank JSON·예측 JSONL·query features를 내보낸다. 기존 evaluate/validate-predictions/verify-m1에 연결한다.
- LSY export는 `source_profile="lsy_step1"`과 개별 split 폴더를 사용한다. 옛 ID·분할·Episode를 보존하고 현재 main과 같은 분할이라고 가정하지 않는다.

입력 파일 해시, 정확한 선정 명단, 클래스 순서, 확률 허용 오차1e-6, 전체 코호트 coverage와 Holdout 분리를 검사한다. [단계별 명령·설정·남은 제약](docs/A_STEP2_BRANCH_COMPATIBILITY.md)과 [검증 기록](docs/A_STEP2_COMPATIBILITY_VALIDATION.md)을 함께 읽는다. 다른 브랜치의 서버·DB·M1 복구 결함은 별도 수정 대상이다.
