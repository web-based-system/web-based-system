# 데이터 파이프라인: 실행 안내와 재구현 계약

> 아래 표와 CLI 설명은 기존 Step 1의 7개 스크립트 대상이다. 새 A Step 2는 `step2_data.py`, `step2_loaders.py`, `step2_seed.py`에 분리했다. 메모리 선정·ID 어댑터·로더·새 시드 실행은 [A Step 2 과정별 안내](../docs/A_STEP2_GUIDE.md)를 따른다. 기존 해시 대상 소스는 수정하지 않았다.

이 문서는 현재 코드가 실제로 하는 일을 설명한다. 범위는 CIFAR-10/SVHN 원본 확보, 데이터 분할, 삭제 요청 명단, 검증, 파일 기록이다. 모델 학습·예측·Unlearning·실제 데이터 삭제는 구현하지 않는다. 삭제 요청은 후속 실험에 사용할 Episode ID 명단이다. [전체 안내](../README.md), [백엔드 연결](../docs/STEP1_BACKEND_REFERENCE.md), [화면 연결](../frontend/README.md)도 함께 읽는다.

## 1. 파일별 책임과 호출 관계

| 파일 | 함수/진입점 | 입력 | 출력·부작용 |
| --- | --- | --- | --- |
| `load_dataset.py` | `load_datasets` | 공식 다운로드 서버 또는 기존 원본 | `data/raw/` 확보, Dataset 중첩 dict 반환, 로딩 확인 출력 |
| `split_dataset.py` | `save_csv`, `select_indices`, `make_rows`, `validate_rows`, `main` | 공식 이미지/라벨, `SEED` | 분할·정답 CSV 6개, Holdout PNG 1,000개 |
| `create_episode.py` | `read_csv`, `validate_train`, `select_episode`, `validate_partition`, `main` | Train 정답, split manifest | `forget_requests.csv` 1개 |
| `validate_labels.py` | `read_csv`, `index_by_id`, `load_original_labels`, `main` | CSV 6개, 원본 라벨, PNG 경로 | 읽기 전용 정합성 검사와 콘솔 출력 |
| `validate_requests.py` | `read_csv`, `main` | Train/manifest/삭제 요청 | `create_episode.select_episode`로 다시 선택하여 저장 ID와 비교 |
| `record_dataset.py` | `read_csv`, `calculate_sha256`, `describe_file`, `main` | 원본, CSV 7개, PNG 1,000개, 코드, 환경 | `dataset_manifest.json` |
| `verify_reproducibility.py` | `calculate_sha256`, `check_recorded_files`, `run_script`, `compare_files`, `main` | 기존 기록·원본·결과·코드 | 임시 폴더/별도 프로세스로 재생성한 후 바이트 비교 |

모든 파일은 `if __name__ == "__main__"` 아래에서만 직접 실행 진입점을 호출한다. import만 하면 생성이 시작되지 않는다. 의존 패키지 import는 필요하다. `load_dataset.py`의 진입점 함수는 `load_datasets`, 나머지는 `main`이다.

```text
load_dataset → 공식 원본(data/raw)
     ↓
split_dataset → split_manifest + labels + Holdout PNG/입력
     ↓ Train/manifest
create_episode → forget_requests
     ↓
validate_labels + validate_requests
     ↓
record_dataset → dataset_manifest.json
     ↓
verify_reproducibility
  ├─ 기록된 파일들의 현재 해시 확인
  ├─ 임시 폴더에서 split → episode → labels 검증 → requests 검증
  └─ CSV 7개 + PNG 1,000개를 기존 결과와 비교
```

## 2. 설치와 기본 실행: seed 21

프로젝트 최상위 폴더에서 실행한다. `.venv`와 필요한 패키지가 이미 있다면 환경 생성·설치를 반복할 필요는 없다. 아래 명령은 새 환경용이다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

실제 환경은 기록기가 Python과 torch/torchvision/scipy/Pillow 버전으로 저장한다. `requirements.txt`는 저장소의 고정 버전 목록이며 모든 Python 버전에서 설치가 검증되었다는 의미는 아니다. 설치 실패를 무시하지 않는다. `torchvision`은 데이터셋 로더에, `scipy`는 SVHN `.mat` 읽기에 필요하다. Python 실행 파일과 패키지를 설치한 가상환경이 같아야 한다.

```powershell
.\.venv\Scripts\python.exe data_pipeline/load_dataset.py
.\.venv\Scripts\python.exe data_pipeline/split_dataset.py
.\.venv\Scripts\python.exe data_pipeline/create_episode.py
.\.venv\Scripts\python.exe data_pipeline/validate_labels.py
.\.venv\Scripts\python.exe data_pipeline/validate_requests.py
.\.venv\Scripts\python.exe data_pipeline/record_dataset.py
.\.venv\Scripts\python.exe data_pipeline/verify_reproducibility.py
```

각 명령의 성공을 확인한 뒤 다음 명령을 실행한다. 예외를 잡아 숨기지 않으므로 실패 시 traceback과 비정상 종료가 발생한다. 성공 경로는 정상 종료한다. `CalledProcessError`는 자식 실행 실패를 감싼 예외이므로 그 앞에 출력된 자식 traceback을 확인한다.

다운로드 단계만 네트워크를 사용한다. 분할 생성·원본 라벨 검증·실험 기록·독립 재생성에는 기존 원본 파일이 필요하다. `create_episode.py`와 `validate_requests.py`는 CSV만 읽으므로 필요한 CSV가 있으면 원본 없이도 실행할 수 있다. 원본 로더를 사용하는 단계는 대용량 데이터를 메모리에 읽으므로 디스크 외에 실행 메모리도 필요하다.

`pip freeze > requirements.txt`는 실행 필수 단계가 아니다. 현재 환경의 모든 패키지로 팀 파일을 덮어쓰고 기록된 해시를 바꾼다. 의존성 변경은 별도로 검토하고, 실제 설치 환경은 기록기의 `environment`로 확인한다.

## 3. 경로·시드·덮어쓰기

기본 루트는 각 파일의 `Path(__file__).resolve().parent.parent`다. 터미널 CWD에 따라 `data/`가 이동하지 않는다. 경로/시드용 CLI 파서는 없다. 예를 들어 `python split_dataset.py --seed 42`는 시드를 바꾸지 않는다.

| 항목 | 현재 동작 |
| --- | --- |
| `PROJECT_DIR` | 프로젝트 루트 |
| `DATA_DIR` | 기본값 `PROJECT_DIR / "data"` |
| `RAW_DIR` | 기본값 `DATA_DIR / "raw"`, import 시 계산한 별도 변수 |
| 분할 시드 | `split_dataset.SEED = 21` |
| 요청·검증·기록 시드 | manifest CSV 전체에서 단일 정수값을 도출, 21 또는 42만 허용 |
| 분할 덮어쓰기 | 출력 CSV 6개 중 하나라도 존재하면 생성 전 `FileExistsError` |
| 요청 덮어쓰기 | `forget_requests.csv`가 존재하면 `FileExistsError` |
| 기록 덮어쓰기 | 출력 JSON이 존재하면 `FileExistsError` |

`save_csv` 자체는 `w` 모드이며 덮어쓰기 방지는 `main()`의 사전 검사다. 여러 결과 파일을 원자적으로 쓰는 트랜잭션은 아니다. 중간 실패 시 일부 CSV/PNG가 남을 수 있다. 결과를 보존한 뒤 새 출력 위치에서 다시 생성한다. PNG만 남은 경우는 CSV 존재 검사로 차단되지 않으며 추가 PNG를 자동 청소하지 않는다.

API는 모듈 전역 경로/시드를 일시적으로 바꾸어 생성기를 호출한다. `DATA_DIR` 변경만으로 import 때 만들어진 `RAW_DIR`, `TRAIN_PATH`, `MANIFEST_PATH`, `OUTPUT_PATH`가 자동 변경되지는 않는다. 호출자가 관련 변수를 모두 맞춰야 한다.

## 4. 데이터 규모와 ID

각 데이터셋(`cifar10`, `svhn`)에 독립적으로 아래 수량을 적용한다. 공식 train/test 전체를 다 쓰지 않고 클래스별로 일부를 선택한다. SVHN `extra`는 사용하지 않는다.

| 분할 | 데이터셋당 전체 | 클래스당 | 공식 원본 |
| --- | ---: | ---: | --- |
| `train` | 10,000 | 1,000 | train |
| `validation` | 2,000 | 200 | train |
| `public_test` | 2,000 | 200 | test |
| `holdout` | 500 | 50 | test |

두 데이터셋 합계로 manifest는 29,000행, Train은 20,000행, Validation/Public Test는 각각 4,000행, Holdout은 1,000행이다. 헤더는 행 수에서 제외한다.

```text
sample_id = "{dataset}_{source_split}_{source_index:06d}"
예: cifar10_train_000123, svhn_test_000007
request_id = "{dataset}_seed{seed}_{scenario}"
예: cifar10_seed21_S1
```

`source_index`는 선택 후 새로 붙인 번호가 아니라 torchvision 공식 원본 배열에서 **0부터 시작하는 위치**다. 클래스 ID는 두 데이터셋 모두 정수 0~9다. CIFAR-10은 `.targets`, SVHN은 `.labels`에서 읽으며, torchvision이 처리한 SVHN 숫자 0 라벨을 다시 변환하지 않는다.

Base/Episode는 요청별 Train 파생 집합이다. S1과 S2는 별도 선택이므로 서로의 Episode에는 같은 ID가 포함될 수 있다.

| 시나리오 | Episode(요청당 500) | Base(요청당 9,500) |
| --- | --- | --- |
| S1 | 클래스 0~9에서 각각 50 | 클래스마다 950 |
| S2 | 고정 클래스 **3**에서 500 | 클래스 3은 500, 나머지 클래스는 각각 1,000 |

CLI 생성기는 S2 대상 클래스나 Episode 크기를 받지 않는다. Base는 해당 Train에서 요청의 Episode ID를 뺀 집합이다. Train CSV에 Base/Episode 구분 열을 넣거나 별도 Base CSV를 저장하지 않는다.

## 5. CSV·PNG 형식과 행 순서

CSV는 UTF-8(BOM 없음), 쉼표 구분, 헤더 포함, Python `csv.DictWriter` 기본 excel dialect다. `newline=""`로 파일을 열고 writer가 CRLF 행 끝을 쓴다. 읽은 값은 문자열이며 필요한 곳에서 `int()`로 해석한다. 헤더의 **열 순서**도 계약이다.

| 파일(프로젝트 상대 경로) | 열: 아래 순서 그대로 | 데이터 행 수 |
| --- | --- | ---: |
| `data/manifests/split_manifest.csv` | `sample_id,dataset,source_split,source_index,split,seed` | 29,000 |
| `data/labeled/train_labels.csv` | `sample_id,dataset,source_split,source_index,label` | 20,000 |
| `data/labeled/validation_labels.csv` | 위와 동일 | 4,000 |
| `data/labeled/public_test_labels.csv` | 위와 동일 | 4,000 |
| `data/holdout/holdout_inputs.csv` | `sample_id,input_path` | 1,000 |
| `data/holdout/holdout_labels.csv` | `sample_id,label` | 1,000 |
| `data/forget_requests.csv` | `request_id,dataset,seed,scenario,sample_id` | 2,000 |

```csv
sample_id,dataset,source_split,source_index,split,seed
cifar10_train_000123,cifar10,train,123,train,21
```

```csv
request_id,dataset,seed,scenario,sample_id
cifar10_seed21_S1,cifar10,21,S1,cifar10_train_000123
```

위 행은 형식 예시이며 해당 ID가 실제 seed 21 선택 결과에 포함된다는 보장은 아니다.

`input_path`는 `DATA_DIR` 기준 `holdout/inputs/{sample_id}.png`다. 프로젝트 기준 `data/...` 경로가 아니다. 경로 구분자는 POSIX `/`를 쓴다. PNG는 원본 PIL 이미지를 `.save(image_path)`하여 생성하고 파일명에는 정답을 넣지 않는다. PNG 바이트 일치에는 Pillow 등 저장 구현도 영향을 준다.

행 순서도 재현성 조건이다. manifest는 `cifar10 → svhn`, 각 데이터셋 안에서는 `train → validation → public_test → holdout`, 각 분할 안에서는 원본 인덱스 오름차순이다. 라벨 CSV와 Holdout CSV는 이 목록을 안정적으로 필터한 순서를 유지한다. 요청 CSV는 `cifar10/S1 → cifar10/S2 → svhn/S1 → svhn/S2`, 각 요청 안에서는 `sample_id` 사전순이다.

Train/Validation/Public Test 이미지는 복사하지 않고 원본 위치로 읽는다. Holdout 입력과 split manifest에는 `label` 열이 없다. 정답 CSV 분리는 접근 제어·암호화를 구현한 것이 아니므로, 학습·설정 선택에서 읽지 않는 것은 이용 코드의 책임이다.

## 6. 분할 알고리즘 재구현

같은 seed 외에도 후보의 처음 순서, 난수 함수 호출 순서, 출력 정렬이 같아야 한다. 다른 언어의 동명 난수 함수는 같은 ID를 보장하지 않는다. 완전 일치가 필요하면 현재 Python `random.Random` 동작을 재현하고 기준 ID/CSV와 대조한다.

```text
make_rows(dataset_name, sources, labels, seed):
    rng = random.Random(seed)             # 데이터셋마다 새로 만든다
    rows = []
    아래 원본/규칙을 순서대로 처리한다:
        train -> [(train,1000), (validation,200)]
        test  -> [(public_test,200), (holdout,50)]
    각 원본에서:
        selected = {규칙의 각 split: []}
        class_id = 0..9 순서로:
            indices = 원본 인덱스 순으로 해당 클래스인 위치를 수집
            필요한 전체 수량보다 적으면 실패
            rng.shuffle(indices)          # train/test 사이에도 같은 RNG 유지
            첫 split에는 앞의 지정 수량, 다음 split에는 그 다음 구간을 추가
        규칙의 split 순서대로:
            sorted(selected[split]) 순서로 ID/원본 메타데이터/label/seed 행 추가
    return rows
```

`make_rows`의 `sources` 인자는 현재 내부에서 쓰지 않는다. `main()`은 같은 입력으로 2회 생성하여 행 목록 일치를 확인한 뒤 데이터셋별 `validate_rows`를 통과시킨다. 이 검사는 ID 중복, 수량, 클래스 균형, 공식 train/test 출처를 확인하며, 실제 원본 정답 비교나 seed 허용 범위 검사는 하지 않는다.

## 7. Episode 선택 재구현

```text
select_episode(train_rows, scenario, seed):
    rng = random.Random(seed)             # 데이터셋×시나리오 호출마다 초기화
    episode_ids = 빈 집합
    class_id = 0..9 순서로:
        candidates = 해당 클래스 Train sample_id를 사전순 정렬
        S1이면 count=50
        S2이면 class_id==3일 때 count=500, 그 밖에는 count=0
        그 밖의 시나리오는 실패
        episode_ids에 rng.sample(candidates, count)를 추가
    return episode_ids
```

S2도 모든 클래스에서 `sample(..., 0)`을 포함해 호출한다. 반환값은 순서 없는 set이고, CSV 저장 시 정렬한다. `main()`은 Train의 수량/중복/클래스 분포, Manifest와 ID·메타데이터 일치, 단일 시드, 데이터셋 구성을 확인한다. 선택을 2회 반복해 같은 집합인지 확인하고, `validate_partition`으로 Episode⊆Train, 500/9,500장, 교집합 없음, 합집합=Train, 시나리오 분포를 검사한 뒤 저장한다.

`validate_partition`은 내부 호출용으로 S1 이외를 S2 분포로 처리한다. 정상 생성 흐름에서는 앞선 `select_episode`가 시나리오명을 검사한다. Manifest의 Train을 dict로 만들 때 중복 키가 덮일 수 있으므로 저장 파일 검증도 함께 실행한다.

## 8. 저장 결과 검증 범위

### `validate_labels.py`

`read_csv`는 파일 존재, 열 이름/순서 완전 일치, 추가 셀, 누락/공백값을 검사한다. `index_by_id`는 중복 ID에서 실패한다. 전체 단계는 다음과 같다.

1. Manifest의 데이터셋/분할명, 공식 출처, 비음수 인덱스, ID와 인덱스 대응, 전역 ID 중복을 검사한다.
2. 전체 seed가 21 또는 42 중 하나로 통일되었는지 확인한다.
3. 세 라벨 CSV의 ID 집합·원본 메타데이터를 Manifest에 대응시킨다.
4. Holdout 입력/정답/Manifest의 ID 집합 일치, 입력 경로 중복 없음, 경로 규칙, PNG 존재를 검사한다.
5. 모든 정답이 0~9이고 인덱스가 원본 범위 안이며 공식 라벨과 같은지 확인한다.
6. 데이터셋×분할의 전체 수량과 클래스 균형을 확인한다.

PNG를 디코딩해 원본 픽셀과 비교하지는 않는다. 파일 내용 해시의 독립 재생성 비교는 재현성 검증기가 맡는다.

### `validate_requests.py`

엄격한 CSV 읽기 후 단일 허용 seed, Train/Manifest의 중복·ID 집합·메타데이터, 공식 train 출처, 두 데이터셋 구성을 검사한다. 요청 ID별 그룹이 기대하는 4개와 정확히 일치해야 한다. 각 요청은 설정 일치, 500행이면서 서로 다른 500ID, 해당 Train 안에 포함, Base 9,500, 교집합 없음/합집합 일치, 시나리오 분포를 만족해야 한다. 마지막으로 같은 `select_episode`와 seed로 생성한 집합과 비교한다.

이 검사는 원본 라벨이나 Holdout까지 확인하지 않으며 요청 CSV의 행 순서를 검사하지 않는다. 생성 함수를 재사용하므로 별도 알고리즘으로 생성 규칙 자체를 증명하는 검사는 아니다.

## 9. Manifest JSON

기록기는 기존 JSON 부재, 필수 파일, 단일 허용 seed, 데이터셋별 분할 수량, 4개 요청의 설정/각500행, 중복 없는1,000입력 이미지를 검사한다. 모든 정답·ID 선택을 재검증하지 않으므로 두 검증기를 먼저 실행한다.

| 키 | 내용 |
| --- | --- |
| `schema_version` | 정수 `1`. Web API의 문자열 `1.1`과 별도 규격 |
| `datasets` | 출처 URL, loader 완전명, 공식 train/test, SVHN 라벨 범위 |
| `configuration` | seed, 실측 분할 수량, 클래스당 수량, 원본 출처, Base/Episode 수, 시나리오 규칙, 요청별 설정/수량 |
| `environment` | 실제 Python 및 설치된 torch/torchvision/scipy/Pillow 버전 |
| `hash_algorithm` | `SHA-256` |
| `files.raw` | CIFAR data_batch 5개 + test_batch + batches.meta, SVHN mat 2개, 있으면 CIFAR tar.gz: 총9~10개 |
| `files.data` | CSV 7개 |
| `files.holdout_images` | PNG 1,000개 |
| `files.code_and_requirements` | load/split/create/validate_labels/validate_requests/record 소스6개, 있으면 루트 requirements.txt |

파일 record는 `{"path":"프로젝트 상대 POSIX 경로","size_bytes":정수,"sha256":"64자리 소문자16진수"}`다. 그룹 안에서 파일 경로순으로 기록하며, SHA-256은 바이너리를1MiB씩 읽어 계산한다. 코드 주석과 개행도 바이트이므로 변경 시 해시가 달라진다.

JSON은 UTF-8, `ensure_ascii=False, indent=2, sort_keys=True`, 마지막 LF로 저장한다. 시각과 절대 경로는 넣지 않는다. 출력 JSON 자체는 자기 참조 방지를 위해 해시하지 않지만 **기록기 Python 소스는 포함**한다. `verify_reproducibility.py`, README, backend/frontend는 현재 기록 범위 밖이다. 별도 서명은 없으므로 JSON의 해시값까지 바꾼 변경을 증명하는 보안 장치는 아니다.

### 주석·개행 변경 후 안전한 기록 갱신

이번 설명 주석도 해시 대상 소스6개의 바이트를 바꾸므로, 이전 manifest에 대한 `[1/3]` 검사는 실패한다. 이전 실행 증거를 덮어 새 소스로 실행했던 것처럼 처리하지 않는다. CSV/PNG/원본을 재생성할 필요는 없지만 변경 이유와 이전 기록을 보존해야 한다.

아래는 Windows PowerShell에서의 수동 절차다. 프로젝트 루트에서 실행하며, 이 예시는 코드·문서만 바뀌고 기존 데이터/환경은 그대로인 상황을 전제로 한다.

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
New-Item -ItemType Directory -Path data/backups -Force | Out-Null
$backup = "data/backups/dataset_manifest-before-comments-$stamp.json"
Copy-Item -LiteralPath data/manifests/dataset_manifest.json -Destination $backup

.\.venv\Scripts\python.exe data_pipeline/validate_labels.py
if ($LASTEXITCODE -ne 0) { throw '라벨 검증 실패' }
.\.venv\Scripts\python.exe data_pipeline/validate_requests.py
if ($LASTEXITCODE -ne 0) { throw '요청 검증 실패' }
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'data_pipeline'); import record_dataset as r; r.OUTPUT_PATH = r.OUTPUT_PATH.with_name('dataset_manifest.next.json'); r.main()"
if ($LASTEXITCODE -ne 0) { throw '새 기록 생성 실패' }
```

기존 `dataset_manifest.json`은 아직 유지된다. 새 파일이 이미 있으면 기록기가 덮어쓰기를 거부하므로 먼저 확인한다. 다음 코드는 새·구 기록에서 코드/의존성 해시 그룹을 제외한 **모든 내용**이 같은지 검사한다.

```powershell
@'
import json
import sys
from pathlib import Path
old = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
new = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
old_code = old["files"].pop("code_and_requirements")
new_code = new["files"].pop("code_and_requirements")
assert old == new, "코드 외 데이터/설정/환경 변경을 먼저 조사하세요"
assert [r["path"] for r in old_code] == [r["path"] for r in new_code]
print("코드/의존성 기록 외 모든 내용 일치")
'@ | .\.venv\Scripts\python.exe - $backup data/manifests/dataset_manifest.next.json
if ($LASTEXITCODE -ne 0) { throw '기존 데이터와 새 기록 비교 실패' }
```

코드 파일별 차이가 실제 주석/문서 변경인지 별도로 검토한다. 변경 이유를 백업과 함께 남긴 뒤 같은 디렉터리 안에서 새 기록을 원자적으로 교체한다. 이전 JSON은 위 백업에 남는다.

```powershell
.\.venv\Scripts\python.exe -c "import os; os.replace('data/manifests/dataset_manifest.next.json', 'data/manifests/dataset_manifest.json')"
if ($LASTEXITCODE -ne 0) { throw '기록 교체 실패' }
.\.venv\Scripts\python.exe data_pipeline/verify_reproducibility.py
```

기록을 갱신했다고 과거 검증 결과가 새 코드의 실행 증거가 되는 것은 아니다. 마지막 실제 재검증 결과를 함께 보관한다.

## 10. 독립 프로세스 재현 검증

`check_recorded_files`는 JSON `files`의 모든 그룹에서 파일 존재와 현재 SHA-256을 비교한다. `size_bytes`를 직접 대조하거나 기록 환경과 현재 패키지 버전의 일치를 검사하지는 않는다. JSON 자체의 진위나 기록 대상 밖 코드는 검증하지 않는다.

이후 `TemporaryDirectory(prefix="project6_reproduction_")`를 만들고 4개 모듈을 각각 현재 `sys.executable -c <runner>`로 실행한다. CWD는 임시 프로젝트이며 원래 프로젝트의 `data_pipeline`을 `sys.path` 맨 앞에 추가한다.

- 모든 자식 모듈: `PROJECT_DIR=임시 프로젝트`, `DATA_DIR=임시/data`.
- split/labels 검증: `RAW_DIR=원래 프로젝트/data/raw`로 설정.
- episode: Train/manifest/출력CSV 세 경로도 임시 위치로 설정.
- **`SEED`는 덮어쓰지 않는다.**

`check=True`이므로 첫 자식 실패 시 중단한다. 모두 성공하면 CSV7개 SHA-256을 비교하고, 양쪽 `holdout/inputs/*.png` 파일명 집합이 같으며 원래 쪽이1,000개인지 확인한 뒤 각 PNG의 SHA-256도 비교한다. 행 순서·인코딩·개행 차이도 실패다. JSON 기록 자체는 재생성·비교하지 않는다. 종료 시 임시 폴더를 정리하며 기존 결과는 변경하지 않는다.

## 11. seed 42 예제와 현재 한계

요청 생성·검증·기록은21/42를 허용하지만, 일반 CLI의 분할과 독립 재현 runner는21을 쓴다. **seed42를 기록한 것만으로 일반 `verify_reproducibility.py`가42를 재생성하지는 않는다.** 이 설명 작업에서는 해당 한계를 수정하지 않았다.

42 생성·검증·기록은21 결과를 보존한 별도 출력 위치에서 할 수 있다. 아래는 기존 원본을 재사용하는 예다. `data/seed42`에 결과가 있으면 보호에 의해 실패한다. 표준 재현 검증기의42 미지원은 그대로다.

```powershell
@'
import sys
from pathlib import Path
sys.path.insert(0, "data_pipeline")
import split_dataset as split
import create_episode as episode
import validate_labels as labels
import validate_requests as requests
import record_dataset as record

output = (Path.cwd() / "data" / "seed42").resolve()
split.DATA_DIR = output
split.SEED = 42
# split.RAW_DIR는 import 때의 프로젝트/data/raw를 재사용한다.
split.main()
episode.DATA_DIR = output
episode.TRAIN_PATH = output / "labeled/train_labels.csv"
episode.MANIFEST_PATH = output / "manifests/split_manifest.csv"
episode.OUTPUT_PATH = output / "forget_requests.csv"
episode.main()
labels.DATA_DIR = output
labels.main()
requests.DATA_DIR = output
requests.main()
record.DATA_DIR = output
record.OUTPUT_PATH = output / "manifests/dataset_manifest.json"
record.main()
'@ | .\.venv\Scripts\python.exe -
```

## 12. Git 관리와 동일 구현 확인

현재 `.gitignore`는 **`data/` 전체**를 제외한다. split manifest, 학습 라벨, 삭제 요청, JSON도 모두 포함된다. 이 파일들이 Git에 들어 있다는 전제로 다른 PC에서 실행하지 않는다. 이미 추적 중인 파일은 ignore만으로 추적 해제되지 않는다. `.venv/`, `venv/`, `__pycache__/`, `*.pyc`, `backend/data/`, `instance/`도 제외한다.

다른 AI가 재구현한 뒤 확인할 조건은 다음과 같다.

- 두 데이터셋×네 분할의 수량/분포, 공식 출처, 전역 ID 유일성이 일치한다.
- 후보 수집 순서, shuffle/sample 호출 순서, RNG 생성 단위, 결과 행 정렬이 같다.
- CSV 열 순서/문자코드/개행, 원본0기반 인덱스, ID0채움, 상대 경로의 기준이 같다.
- 요청4개, Episode500/Base9500, S2고정 클래스3, Base를 별도 저장하지 않는 동작이 같다.
- 기존 결과 덮어쓰기 거부와 부분 생성 후 복구 절차를 유지한다.
- 저장된 기준 CSV/PNG와 실제 파일을 대조한다. 생성기의 자기 재실행 일치만으로 다른 구현의 동일성을 선언하지 않는다.
- seed42 독립 재현 미지원, 비원자적 다중 파일 저장, 정답 접근 제어 미구현을 구현된 기능으로 설명하지 않는다.

원본 URL은 코드와 JSON에도 저장하는 출처 정보다: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [SVHN](http://ufldl.stanford.edu/housenumbers/).
