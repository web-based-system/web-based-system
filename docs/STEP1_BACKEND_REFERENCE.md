# Step 1 Backend 동작 계약과 재구현 설명

이 문서는 `app.py`의 현재 구현을 설명한다. 기준은 `8582a52`의 실행 로직이며, 함께 추가한 설명 주석은 그 로직을 변경하지 않는다. **수정되어야 할 점도 현재 동작과 구분해 기록**한다. 다른 구현체가 같은 결과를 내려면 URL뿐 아니라 CSV 선택, 정렬, 해시 입력, 캐시와 DB 저장 시점까지 맞춰야 한다.

- 전체 실행 안내: [프로젝트 README](../README.md)
- CSV 생성 알고리즘: [데이터 파이프라인 README](../data_pipeline/README.md)
- 브라우저의 상태와 요청 순서: [Frontend README](../frontend/README.md)
- 전체 프로그램의 현재 제약: [KNOWN_LIMITATIONS](../docs/KNOWN_LIMITATIONS.md)

## 1. 담당 범위와 파일

`backend/app.py` 하나에 Flask 설정, 원본 로더, CSV 어댑터, SQLAlchemy 모델, RESTX 스키마, HTTP 핸들러를 모두 둔다. 이 문서는 KIMJUNHYUK의 Step 1 구조를 설명한다. 다른 팀원의 Step 2 `backend/README.md`와 함께 보존할 수 있도록 docs에 둔다. 원본 이미지를 내려받거나 학습·Unlearning을 실행하는 서버가 아니다. 여기서 “삭제 요청 생성”은 삭제 대상 ID를 등록하고 조회하는 동작이다. 원본 이미지·Train CSV·모델 가중치를 지우지 않는다.

```text
브라우저 → Flask route / RESTX Resource
                ├─ DATASETS 상수: 목록
                ├─ torchvision: 원본 개수·라벨·PNG 조회
                ├─ data_pipeline CSV: 분할·Episode 실제 구성
                └─ SQLAlchemy: 생성 당시 요약·해시·경로 저장
```

DB와 CSV의 역할은 다르다. CSV에는 샘플 배정 목록이 있고 DB에는 그 내용을 집계한 스냅샷이 있다. GET 분할 응답은 저장 당시 DB 요약을 반환하며, GET 삭제 요청 상세는 그 요약에 **현재 CSV에서 읽은** Episode 목록을 추가한다.

## 2. 실행·경로·초기화

프로젝트 루트에서 의존성을 설치하고 원본을 준비한 다음 실행한다.

```powershell
.\.venv\Scripts\python.exe data_pipeline\load_dataset.py
.\.venv\Scripts\python.exe backend\app.py
```

이미 원본을 내려받았다면 첫 명령을 반복할 필요는 없다. 실제 가상환경 경로를 사용한다. 웹 화면은 `http://127.0.0.1:5000/`, Swagger UI는 `http://127.0.0.1:5000/api/docs`, Swagger 스키마는 `/api/swagger.json`이다. `python backend/app.py`는 `debug=True` 개발 서버를 실행한다. WSGI가 `app` 객체를 import하면 개발 서버 호출은 실행되지 않는다.

| 값 | 계산·기본값 | 의미 |
| --- | --- | --- |
| `PROJECT_ROOT` | `Path(__file__).resolve().parent.parent` | 실행 CWD가 아닌 소스 위치 기준 프로젝트 루트 |
| `sys.path[0]` | `<PROJECT_ROOT>/data_pipeline` 추가 | `split_dataset`, `create_episode`를 최상위 모듈명으로 import |
| `DATA_DIR` | `Path(split_dataset.DATA_DIR)` | 보통 `<PROJECT_ROOT>/data` |
| `RAW_DIR` | `Path(split_dataset.RAW_DIR)` | 보통 `<PROJECT_ROOT>/data/raw` |
| `API_RUNS_DIR` | `<DATA_DIR>/api_runs` | 기본 `data/`와 다른 시드의 API 산출물 |
| 템플릿 | `<PROJECT_ROOT>/frontend/templates` | `GET /`가 `index.html` 렌더링 |
| `DATABASE_URL` | 없으면 `sqlite:///pipeline_api.db` | `SQLALCHEMY_DATABASE_URI`에 그대로 전달 |
| SQLite 상대 경로 | Flask의 `app.instance_path` 기준 | 일반적인 직접 실행에서는 `backend/instance/pipeline_api.db`; 확정 경로는 `app.instance_path`로 확인 |
| `SCHEMA_VERSION` | 문자열 `"1.1"` | JSON 응답 계약 표기 |
| `DATASET_VERSION` | 문자열 `"v1"` | 데이터 버전 검사를 구현한 것이 아니라 고정 표기 |

`DATABASE_URL`만 실행 환경에서 읽는다. `DATA_DIR`, `RAW_DIR`, seed 목록을 바꾸는 환경변수나 CLI 옵션은 이 파일에 없다. 상대 SQLite 경로를 프로젝트 루트의 파일로 가정하지 않는다. `SQLALCHEMY_TRACK_MODIFICATIONS=False`, `ERROR_404_HELP=False`, `RESTX_JSON={"ensure_ascii": False}`를 설정한다.

**Import 자체의 부수 효과:** Flask/SQLAlchemy 객체를 만들고 모델을 선언한 뒤 `with app.app_context(): db.create_all()`을 실행한다. 따라서 `import app`도 DB와 테이블을 만들 수 있다. `create_all()`은 기존 테이블의 열 변경을 마이그레이션하지 않는다. 원본 다운로드나 파이프라인 생성은 import 시 실행하지 않는다.

## 3. 고정 데이터 규칙

`DATASETS`의 순서는 `cifar10`, `svhn`이다. 두 데이터셋 모두 `modality="image"`, `image_shape=[32,32,3]`, `num_classes=10`이다. CIFAR-10 라벨 순서는 `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`, SVHN 표시는 문자열 `"0"`부터 `"9"`까지다. SVHN은 torchvision이 제공한 0~9 라벨을 사용한다.

| 분할 | 클래스당 | 데이터셋당 | `source_split` |
| --- | ---: | ---: | --- |
| `train` | 1,000 | 10,000 | `train` |
| `validation` | 200 | 2,000 | `train` |
| `public_test` | 200 | 2,000 | `test` |
| `holdout` | 50 | 500 | `test` |

API가 지원하는 seed는 `21`, `42`이다. S1은 `Balanced Random`으로 Episode가 클래스별 50장, S2는 `Class-Concentrated`로 **클래스 3만 500장**이다. S2의 임의 클래스 선택은 구현되어 있지 않다. Base는 해당 Train에서 그 요청의 Episode를 뺀 집합이다.

## 4. 함수별 책임과 처리 순서

| 함수·객체 | 입력 → 결과 | 구현에서 유지할 동작 |
| --- | --- | --- |
| `utc_now()` | 없음 → UTC aware `datetime` | DB `created_at` 기본값 함수 |
| `rel_path(path)` | 경로 → POSIX 형태 상대 경로 문자열 | `os.path.relpath(path, PROJECT_ROOT)`; HTTP JSON에는 절대 경로 대신 저장 경로를 제공 |
| `sha256_file(path)` | 파일 → 64자리 16진수 | 1 MiB 블록으로 **바이트** 해시; CSV 줄바꿈도 영향 |
| `sha256_json(obj)` | JSON 직렬화 가능한 객체 → 64자리 해시 | 아래 5절의 JSON 규칙 사용 |
| `PipelineError(status,message)` | HTTP 상태·문구 → 예외 | `status` 속성 보유; `abort_pipeline`이 RESTX abort로 변환 |
| `load_source(dataset_id,source_split)` | 원본 식별자 → torchvision Dataset | CIFAR10 `train=(source_split=="train")`, SVHN `split=source_split`, 모두 `download=False` |
| `source_labels(...)` | 원본 식별자 → 라벨 배열 | CIFAR-10 `targets`, SVHN `labels` |
| `summarize_dataset(dataset_id)` | 데이터셋 → 공식 train/test 전체 집계 | 선택된 14,500장 분할의 개수가 아닌 **공식 원본 전체**의 개수 |
| `parse_sample_id(sample_id)` | 문자열 → `(dataset_id,source_split,int index)` 또는 `None` | `_`로 나눈 부분 정확히 3개, 데이터셋 허용 목록, train/test, 인덱스 정확히 6자리 숫자 |
| `sample_image_png(...)` | 원본 식별자·인덱스 → PNG `bytes` 또는 `None` | 범위 밖이면 `None`; PIL 이미지를 메모리에서 PNG 인코딩 |
| `_read_csv(path,mtime_ns,size)` | 경로·파일 상태 → 행 dict의 tuple | UTF-8, `newline=""`, `csv.DictReader`; 모든 CSV 셀은 문자열 |
| `read_csv(path)` | 경로 → 위 tuple | 파일 누락은 `PipelineError(500,...)`; stat의 nanosecond mtime·size를 캐시 키에 추가 |
| `manifest_seed(data_dir)` | 산출물 디렉터리 → seed 또는 `None` | manifest 없거나 행이 없으면 `None`; **첫 행만** `int()` 변환 |
| `run_data_dir(seed)` | seed → 기본 data 또는 `api_runs/seed{seed}` | 기본 manifest 첫 행 seed가 같으면 기존 `DATA_DIR` 선택 |
| `run_pipeline(data_dir,seed)` | 출력 경로·seed → 파일 생성 | 두 파이프라인 모듈 전역 경로를 잠시 교체하고 `split_dataset.main()` 다음 `create_episode.main()` 호출, `finally`에서 원상복구 |
| `ensure_run(seed)` | seed → 사용 가능한 산출물 경로 | 6절의 생성·재사용 규칙 |
| `label_rows(data_dir,dataset_id)` | 경로·데이터셋 → `{sample_id:int label}` | labeled CSV 3개는 `dataset` 열로, Holdout 라벨은 sample ID 접두사로 선택; 중복 ID는 뒤 행이 덮어씀 |
| `summarize_split(...)` | 경로·데이터셋·seed → `Split` 생성용 dict | manifest에서 해당 데이터셋 선택, 분포·중복·해시 계산; 실패한 checks 자체를 예외로 바꾸지 않음 |
| `train_rows(...)` | 경로·데이터셋 → Train 행 list | CSV 순서를 보존한 필터 결과 |
| `episode_ids(data_dir,request_id)` | 경로·요청 ID → ID list | 해당 요청 행을 **문자열 오름차순 정렬**, 중복 행은 보존 |
| `summarize_deletion(...)` | 경로·데이터셋·seed·시나리오·split ID → DB용 dict | CSV의 Episode 목록, Train 차집합 Base, 클래스 개수, 재선택 비교, 해시 계산 |
| `split_view(split)` | DB `Split` → JSON용 dict | DB 스냅샷과 경로 문자열만 사용; 파일 재확인 없음 |
| `deletion_view(req)` | DB 요청 → JSON용 dict | 연결된 Split에서 데이터셋·버전·파일 경로를 가져옴 |
| `get_split_or_abort(id)` | ID → DB `Split` 또는 404 | CSV 확인 없음 |
| `get_deletion_or_abort(id)` | ID → DB 요청 또는 404 | CSV 확인 없음 |
| `abort_pipeline(namespace,error)` | API namespace·예외 → HTTP 중단 | `namespace.abort(error.status, str(error))` |
| `index()` | GET `/` → HTML | 외부 빌드 단계 없이 Jinja로 정적 형태의 템플릿 렌더링 |

`load_source`의 `lru_cache(maxsize=None)`는 성공한 원본 객체를 `(dataset_id,source_split)`별로 프로세스 수명 동안 보관한다. 실행 중 원본을 교체해도 자동 무효화되지 않는다. CSV 캐시는 `lru_cache(maxsize=64)`이며 경로·mtime·size가 같으면 동일 tuple을 반환한다. tuple 안 dict는 읽기 전용 약속으로 사용한다. 반환 dict를 수정하면 캐시를 사용하는 다른 호출에도 영향을 줄 수 있다.

## 5. ID와 해시를 똑같이 만드는 방법

### JSON 공통 정규화

```python
canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
```

객체 키 순서만 자동 정렬한다. 배열 순서와 숫자의 JSON 표기는 바꾸지 않는다. 예를 들어 `21`과 `21.0`의 JSON 문자열은 다르다. 재구현체는 seed를 정수로 전달하고 문자열·숫자·배열 순서를 구분해야 한다.

### Split

1. 전체 `split_manifest.csv`에서 `row["dataset"] == dataset_id`인 행만 고른다.
2. `assignments = sorted((row["sample_id"], row["split"]) for row in rows)`를 만든다. Python tuple은 JSON에서 `[sample_id,split]` 배열이 된다. 중복 행도 포함한다.
3. `config = {"dataset_id":dataset_id,"seed":seed,"sizes_per_class":{"train":1000,"validation":200,"public_test":200,"holdout":50}}`.
4. `split_hash = sha256_json({"config":config,"assignments":assignments})`.
5. `split_id = "split_" + split_hash[:16]`.

`dataset_version`, `data_dir`, 생성 시각, 라벨값은 split ID 해시의 직접 입력이 아니다. 반면 `manifest_sha256`는 필터링 전의 **CIFAR-10·SVHN 공통 CSV 전체 바이트**를 해시한다. 실제 Split ID는 선택된 원본 ID 목록에 의존한다. Swagger에 있는 `split_20835ba5092846d1`은 형식 예시이며 매 실행의 보장된 정답 ID로 쓰지 않는다.

### 삭제 요청

CSV/HTTP/DB 요청 ID는 모두 `{dataset_id}_seed{seed}_{scenario}`이다. 예: `cifar10_seed21_S1`. 이 ID에는 해시와 split ID가 들어가지 않는다.

```python
config = {
    "dataset_id": dataset_id,
    "split_id": split_id,
    "scenario": scenario,
    "seed": seed,
    "target_class": 3 if scenario == "S2" else None,
}
request_hash = sha256_json({"config": config, "episode_ids": sorted_episode_list})
```

`sorted_episode_list`는 `episode_ids()` 결과로 중복 행까지 포함한다. `forget_requests_sha256`는 요청 하나가 아닌 모든 요청을 담은 CSV 전체 파일 바이트의 해시다.

### 준비된 seed 21 CSV에서 계산한 예시

다음은 이 문서 작성 시 준비되어 있던 데이터 CSV를 위 알고리즘으로 읽어 계산한 값이다. 서버를 실행해 등록한 결과라고 주장하는 기록은 아니다. 동일 CSV·정수 seed로 재구현한 해시 함수의 비교 기준으로 사용할 수 있다. 다른 분할 CSV를 사용하면 ID·해시도 바뀐다.

| 데이터셋 | 실제 `split_id` | 전체 `split_hash` |
| --- | --- | --- |
| cifar10 | `split_2db44c667447c271` | `2db44c667447c271fa4793e0b7f37cd0ea478825fa260872a5bc135cc3c12133` |
| svhn | `split_7d5c2014f20fa01a` | `7d5c2014f20fa01a5f0543794fa599bf030c011574306c5c4b6c8932ab708505` |

| 실제 `deletion_request_id` | 고유 Episode 수 | `request_hash` |
| --- | ---: | --- |
| `cifar10_seed21_S1` | 500 | `5f644cd0b4302a17523faa56d0f8a77f4dc966b301839f593a0cfa356e9a0b2b` |
| `cifar10_seed21_S2` | 500 | `c1426fa27127b4520242018f45900d00a33cf68730d4ba773d87f1f78679163d` |
| `svhn_seed21_S1` | 500 | `458b7e40edaeda452cdd2ef7e4762d7d71b9d86c5615589ba590ab6846d5bc40` |
| `svhn_seed21_S2` | 500 | `efdefb21ee398b8d5c7736ab25897164ec8c84a0fbc34c9899c71bbf06ffc6fc` |

## 6. 산출물 생성과 동시성

`POST /api/splits/generate`는 다음 순서다.

1. 입력 JSON 스키마를 검사한다. seed 생략은 `21`이다.
2. DB에 `(dataset_id,seed)`가 같은 Split이 있으면 그 첫 행을 200으로 반환한다. 이 경로에서는 디스크 상태를 다시 검사하지 않는다.
3. `ensure_run(seed)`가 seed `21`/`42`만 허용한다.
4. 기본 `data/manifests/split_manifest.csv` 첫 행 seed가 같으면 기존 `data/`를 사용한다. 이때 `data/forget_requests.csv`가 없으면 409이고, API가 기본 경로에 파일을 추가하지 않는다.
5. 기본 seed와 다르면 `data/api_runs/seed{seed}/`를 선택한다. 그곳에 `forget_requests.csv`가 이미 있으면 해당 디렉터리를 재사용한다.
6. 없으면 프로세스 내부 `_pipeline_lock`을 잡고 `api_runs/.seed{seed}_<임의문자>/`에 두 데이터셋의 분할·Episode를 모두 생성한다. 기존 불완전한 최종 seed 폴더가 있다면 지운 뒤 임시 폴더를 최종 경로로 rename한다. 성공·실패와 관계없이 남은 임시 폴더는 정리한다.
7. 요청한 데이터셋의 분할 요약을 계산하고 DB에 `add`→`commit`한다.
8. 201과 `Location: /api/splits/{split_id}`를 반환한다.

`run_pipeline()`은 모듈 전역을 바꾸는 방식이므로 잠금이 필요하다. 별도 Python 자식 프로세스를 만드는 방식이 아니다. 파이프라인이 한 데이터셋만 생성하는 것도 아니다. **첫 API 생성에는 CIFAR-10과 SVHN 원본 모두가 필요**하다. 기존 기본 CSV만 집계하는 경로는 원본을 다시 읽지 않지만, 이미지·공식 통계 API는 원본을 읽는다.

파일 생성과 DB 등록은 하나의 원자적 트랜잭션이 아니다. Lock은 한 프로세스 내부 파일 생성만 보호하며 DB의 “기존 행 조회 후 insert” 구간, 여러 서버 프로세스, 별도 CLI 실행은 보호하지 않는다.

## 7. HTTP 엔드포인트

아래 경로의 마지막 `/` 유무를 그대로 사용한다. Flask가 slash가 필요한 경로로 redirect할 수 있으므로 클라이언트는 정식 경로를 보내는 것이 명확하다.

| 메서드·경로 | Resource | 성공 | 주요 오류·동작 |
| --- | --- | --- | --- |
| `GET /` | `index` | 200 HTML | 단일 페이지 UI |
| `GET /api/docs` | RESTX | 200 HTML | Swagger UI |
| `GET /api/swagger.json` | RESTX | 200 JSON | 현재 모델·URL 스키마 |
| `GET /api/datasets/` | `DatasetList` | 200 배열 | 원본 없이 상수 목록 반환 |
| `GET /api/datasets/{dataset_id}/summary` | `DatasetSummary` | 200 `DatasetSummary` | 없는 데이터셋 404, 포착된 원본 로딩 RuntimeError 503 |
| `POST /api/splits/generate` | `SplitGenerate` | 새 등록 201 `Split`, 재사용 200 | 잘못된 스키마/seed 400, 기본 Episode CSV 누락 409, 원본 없음 503, 읽기/생성 실패 500 |
| `GET /api/splits/{split_id}` | `SplitItem` | 200 `Split` | 미등록 ID 404; DB 스냅샷 반환 |
| `POST /api/deletion-requests/` | `DeletionRequestList` | 새 등록 201 `DeletionRequest`, 재사용 200 | 입력/분할/seed/대상 클래스 규칙 오류 400; CSV 읽기/요청 누락 500 |
| `GET /api/deletion-requests/{id}` | `DeletionRequestItem` | 200 `DeletionRequestDetail` | 미등록 ID 404; CSV 누락 500; 목록을 현재 CSV에서 읽음 |
| `GET /api/samples/{sample_id}/image` | `SampleImage` | 200 PNG | ID 형식/인덱스 범위 오류 404, 원본 로딩 RuntimeError 503 |

분할 목록 조회, 삭제 요청 목록 GET, PUT, DELETE, 학습/Unlearning 실행 API는 없다. `DeletionRequestList`라는 클래스 이름이어도 구현 메서드는 POST뿐이다.

### 요청 스키마

RESTX의 `expect(...,validate=True)`가 JSON 스키마를 검사하고 핸들러가 추가 규칙을 검사한다. 명시하지 않은 필드의 strict 금지 정책은 구현하지 않았다. API 클라이언트는 알려진 필드만 보낸다.

| 요청 | 필드 | 타입·필수·기본값 |
| --- | --- | --- |
| SplitInput | `dataset_id` | 필수 문자열, `cifar10` 또는 `svhn` |
|  | `dataset_version` | 선택 문자열, 허용값 `v1`; 핸들러는 payload에서 사용하지 않고 응답을 v1로 고정 |
|  | `seed` | 선택 integer 스키마, 허용값 21/42; 생략은 21 |
| DeletionRequestInput | `split_id` | 필수 문자열, DB에 등록된 Split ID |
|  | `scenario` | 필수 문자열, `S1` 또는 `S2` |
|  | `seed` | 선택 integer 스키마; 생략은 해당 Split의 seed, 제공하면 Split seed와 같아야 함 |
|  | `target_class` | 선택 integer 스키마, 0~9; S2는 생략 시 3이고 제공해도 3만 허용; S1에서는 값이 전달되어도 요약의 target은 null |

```json
{"dataset_id":"cifar10","dataset_version":"v1","seed":21}
```

위 payload를 `POST /api/splits/generate`에 보낸 응답의 실제 `split_id`를 다음 요청에 사용한다.

```json
{"split_id":"<앞 응답의 split_id>","scenario":"S2","seed":21,"target_class":3}
```

동일 설정을 다시 POST하면 200이다. 삭제 요청의 캐시 키는 request ID이므로 요청에 전달된 split ID의 동일성까지 확인해 재사용하는 구현은 아니다.

### 응답 스키마

모든 JSON 성공 응답이 공통 envelope로 감싸지는 구조는 아니다. `GET /api/datasets/`는 배열, 나머지 JSON API는 객체다. RESTX `marshal_with`/`marshal_list_with`가 아래 필드만 선택하고 날짜 등을 직렬화한다.

| 모델 | 필드와 타입 |
| --- | --- |
| `Dataset` | `dataset_id`, `name`, `modality`, `purpose`, `source`: string; `image_shape`: integer[3]; `num_classes`: integer; `class_names`: string[10] |
| `ClassCount` | `class_id`: integer, `class_name`: string, `count`: integer |
| `SourceSplit` | `count`: integer, `class_counts`: ClassCount[10] |
| `DatasetSummary` | `schema_version`, `dataset_id`, `dataset_version`, `name`, `modality`: string; `num_classes`, `total`: integer; `class_names`: string[10]; `train`,`test`: SourceSplit |
| `SplitSummary` | `split`,`source_split`: string(선택된 행이 없으면 source_split은 null); `count`: integer; `class_counts`: integer[10] |
| `SplitChecks` | `duplicate_ids`: integer; `sizes_ok`: boolean |
| `Split` | `schema_version`,`split_id`,`dataset_id`,`dataset_version`,`split_hash`,`manifest_sha256`: string; `seed`: integer; `sizes_per_class`: object; `splits`: SplitSummary[4]; `checks`: SplitChecks; `files`: 아래 객체; `created_at`: RESTX DateTime 문자열 |
| `DeletionChecks` | `overlap_ids`: integer; `union_equals_train`,`episode_count_ok`,`reproduced`: boolean |
| `DeletionRequest` | `schema_version`,`deletion_request_id`,`split_id`,`dataset_id`,`dataset_version`,`scenario`,`scenario_name`,`request_hash`,`forget_requests_sha256`: string; `seed`,`base_count`,`episode_count`: integer; `target_class`: integer 또는 null; `base_class_counts`,`episode_class_counts`: integer[10]; `checks`: DeletionChecks; `files`: 아래 객체; `created_at`: RESTX DateTime 문자열 |
| `EpisodeSample` | `sample_id`: string, `label`: integer |
| `DeletionRequestDetail` | DeletionRequest 전체 + `episode_samples`: EpisodeSample[]; 정상 CSV에서는 500개 |

`Split.splits` 순서는 `train`, `validation`, `public_test`, `holdout`이다. `class_counts[i]`는 클래스 i의 개수다. `created_at` 생성 함수는 UTC이며 DB 열은 `DateTime(timezone=True)`다. DB 드라이버를 바꿔도 항상 문자열 끝에 `Z`가 붙는다고 가정하지 말고 RESTX 날짜 직렬화 결과를 사용한다.

`Split.files`는 다음 형식이다. `<root>`는 `data` 또는 `data/api_runs/seed42` 등의 프로젝트 기준 상대 경로다.

```json
{
  "split_manifest":"<root>/manifests/split_manifest.csv",
  "labeled":["<root>/labeled/train_labels.csv","<root>/labeled/validation_labels.csv","<root>/labeled/public_test_labels.csv"],
  "holdout_inputs":"<root>/holdout/holdout_inputs.csv",
  "holdout_labels":"<root>/holdout/holdout_labels.csv",
  "forget_requests":"<root>/forget_requests.csv"
}
```

`DeletionRequest.files`는 `forget_requests`와 `train_labels` 두 키다. 이 값들은 파일 다운로드 URL이 아니다. 해당 경로를 읽는 별도 HTTP 파일 서버는 구현되어 있지 않다.

### 검사값의 정확한 의미

| 필드 | 계산 |
| --- | --- |
| `Split.checks.duplicate_ids` | 해당 데이터셋 manifest ID 목록 길이 − ID 집합 길이 |
| `sizes_ok` | 각 분할의 실제 클래스별 개수가 지정한 10개 동일 수량과 모두 같은가 |
| `Deletion.checks.overlap_ids` | `len((Train − Episode) & Episode)`; Base를 차집합으로 만들기 때문에 정의상 0 |
| `union_equals_train` | `(Base ∪ Episode) == Train`; Train 밖 Episode가 들어오면 false |
| `episode_count_ok` | CSV 목록 길이와 고유 ID 수가 **모두** 500인가 |
| `reproduced` | `create_episode.select_episode(train_rows,scenario,seed) == episode_set` |

`base_count`/`episode_count`는 집합 크기다. `episode_ids()`는 중복 보존 목록이므로 상세 응답에 중복 행이 남을 수 있다. `reproduced`가 true라도 별도의 모든 입력 검증을 대체하지 않는다.

### 오류와 이미지 응답

명시적인 도메인 오류는 `namespace.abort(status,message)`를 사용한다. 일반적으로 JSON의 `message`를 읽으면 된다. JSON 입력 스키마 오류에는 RESTX의 `errors` 객체가 붙을 수 있다. 예외 처리 범위 밖의 `KeyError`, CSV 정수 변환 오류, SQLAlchemy 오류 등은 일반 500으로 남는다. 코드에 전역 rollback/일반 예외 정규화 핸들러는 없다.

이미지는 JSON이 아니라 `Content-Type: image/png`이며 `Cache-Control: max-age=86400`을 붙인다. valid sample ID가 원본 인덱스 범위에 있으면 DB/분할/삭제 요청 소속과 관계없이 조회할 수 있다. 이미지 응답에 라벨은 없다. ID는 `cifar10_train_000123`처럼 데이터셋·원본 train/test·6자리 인덱스를 쓴다.

## 8. DB 모델

자동 테이블 이름은 `split`, `deletion_request`다. 아래에서 PK 외 `nullable=False`인 열을 필수로 표기한다. `created_at`은 별도 nullable=False 선언이 없고 Python 기본값 함수 `utc_now`를 사용한다.

| 테이블 | 열 | 타입·역할 |
| --- | --- | --- |
| split | `split_id` | String(40), PK |
|  | `dataset_id`, `dataset_version` | String(20), 필수 |
|  | `seed` | Integer, 필수 |
|  | `data_dir` | String(200), 필수; 프로젝트 상대 디렉터리 |
|  | `split_hash`, `manifest_sha256` | String(64), 필수 |
|  | `splits`, `checks` | JSON, 필수 |
|  | `created_at` | DateTime(timezone=True), 기본값 UTC 함수 |
| deletion_request | `deletion_request_id` | String(40), PK |
|  | `split_id` | String(40), 필수; ForeignKey(`split.split_id`) |
|  | `scenario` | String(2), 필수 |
|  | `seed` | Integer, 필수 |
|  | `target_class` | Integer, nullable; S1 null / S2 3 |
|  | `request_hash`, `forget_requests_sha256` | String(64), 필수 |
|  | `base_count`, `episode_count` | Integer, 필수 |
|  | `base_class_counts`, `episode_class_counts`, `checks` | JSON, 필수 |
|  | `created_at` | DateTime(timezone=True), 기본값 UTC 함수 |

ORM relationship, cascade, 별도 `(dataset_id,seed)` UNIQUE 제약은 없다. FK 선언과 별개로 DB 엔진의 FK enforcement 설정은 이 코드에서 추가하지 않는다. ID로 `db.session.get()`하거나 `Split.query.filter_by(...).first()`로 읽고, 생성 시 `db.session.add()`→`commit()`한다. CSV/이미지는 DB Blob 열로 복사하지 않는다.

## 9. 현재 구현의 제약·알려진 문제

아래는 주석·문서 작성 과정에서 확인한 현재 동작이다. 문서화 작업에서 실행 로직을 고치지 않았다. 동일 구현 재현과 향후 개선을 구분해야 한다.

1. **진단 실패를 생성 실패로 바꾸지 않는다.** 분할/삭제 요청의 checks가 false여도 비어 있는 Episode 예외 등의 별도 오류가 없으면 DB에 저장하고 201을 반환할 수 있다. 성공 HTTP 코드만으로 데이터 유효성을 보장하지 않는다.
2. **기본 manifest의 seed는 첫 행만 읽는다.** 여러 seed가 섞여도 `manifest_seed()`는 전체 일관성을 검사하지 않는다. API 산출물의 `forget_requests.csv` 존재만으로 완료를 판단하는 것도 같은 제약이다.
3. **DB 캐시와 파일이 어긋날 수 있다.** 재POST/GET Split은 파일 누락·변경을 재검사하지 않는다. 삭제 상세 GET만 현재 CSV를 읽으므로 저장된 개수/해시와 현재 목록이 서로 달라질 수 있다.
4. **동시 생성의 DB 경합을 처리하지 않는다.** 동일 설정 두 요청이 모두 기존 행 없음으로 판단하면 기본키 충돌로 한 요청이 일반 500이 될 수 있다. 파일 생성 Lock이 이 구간을 보호하지 않는다.
5. **요청 ID에 split ID가 없다.** 같은 데이터셋·seed로 CSV를 바꿔 다른 Split을 등록하더라도 기존 삭제 요청을 200으로 재사용할 수 있다. request_hash가 ID의 충돌을 막아 주지는 않는다.
6. **JSON 정수의 실체를 추가 정규화하지 않는다.** 일부 JSON 스키마 검증은 수학적으로 정수인 `21.0`을 integer로 인정할 수 있다. 핸들러는 `int(seed)`를 수행하지 않으므로 `seed21.0` 요청 ID를 찾다가 500이 날 수 있다. 클라이언트는 seed를 `21`/`42` 정수로 보낸다.
7. **원본/이미지 캐시와 접근 범위가 단순하다.** 원본 객체 캐시는 파일 갱신을 감지하지 않고 이미지 API는 원본 ID의 형식과 범위만 검사한다. 로그인/역할별 권한, Holdout 전용 접근 정책은 이 서버에 없다.
8. **원본 로딩 오류 전부를 503으로 바꾸지는 않는다.** `RuntimeError`를 포착하지만 그 밖의 라이브러리/파일 오류는 일반 500이 될 수 있다. strict CSV validation은 별도 파이프라인 검증기를 실행해야 한다.
9. **API 생성은 실험 기록·재현성 검증까지 수행하지 않는다.** `record_dataset.py`나 독립 verifier를 자동 실행하지 않고, seed별 API 폴더에 DB 요약만 연결한다. API 201을 Step 1의 전체 검증 완료로 해석하지 않는다.

## 10. 같은 서버를 재구현하는 순서와 확인 기준

1. [파이프라인 계약](../data_pipeline/README.md)을 구현하거나 현재 모듈을 그대로 사용한다. ID와 CSV 헤더·행 순서·seed를 임의로 바꾸지 않는다.
2. 위 상수, 상대 경로, 원본 로더와 CSV 캐시를 구현한다. 재구현체의 DB와 원본 캐시 수명을 명확히 둔다.
3. JSON 정규화·Split ID·요청 ID·전체 파일 해시를 위와 같이 구현한다.
4. 두 DB 테이블과 생성 당시 요약 저장 방식을 구현한다. DB 요약과 CSV 목록을 섞어서 새 합성 결과를 만들지 않는다.
5. `ensure_run`의 기본 data 재사용/다른 seed 생성/예외 변환 순서를 구현한다.
6. RESTX 모델에 해당하는 입력 검증·응답 필드·상태 코드·Location·PNG 헤더를 구현한다.
7. 실제 CSV로 다음 결과를 비교한다: 목록 순서, 공식 통계, Split ID/두 종류 해시, 네 분할의 개수·10개 클래스 배열, 삭제 ID/해시/500개 sample ID의 정렬, 재요청 200, 신규 201, 없는 ID 404, seed 불일치 400, 기본 요청 CSV 누락 409, 원본 미준비 경로의 오류.
8. 앞 절의 알려진 문제를 개선하려면 계약 변경으로 따로 기록한다. 개선된 동작을 기존 구현과 동일하다고 기술하지 않는다.

서버 import/실행 검증에는 임시 DB를 사용하면 기존 DB를 건드리지 않는다. 예를 들어 PowerShell의 `DATABASE_URL`을 별도 절대 SQLite URI로 지정할 수 있다. 이 문서 자체는 DB를 생성하거나 원본을 내려받지 않는다.
