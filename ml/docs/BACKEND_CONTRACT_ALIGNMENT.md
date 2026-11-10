# B Step 1과 갱신된 main 연결

기준: 2026-11-11, main `769292d`. 이전 `14b14c8`의 `unlearning_backend/`는 새 main에서 제거됐다. 이 작업은 현재 `backend_api/`에 맞춰 연결 검증을 다시 구성한 것이다.

## 현재 사용할 수 있는 API

| 메서드·경로 | B가 확인한 용도 |
|---|---|
| `GET /api/datasets/` | CIFAR-10·SVHN 목록 |
| `GET /api/datasets/{id}/summary` | 데이터 개수·클래스 분포 |
| `POST /api/splits/generate` | Train·Validation·Public Test·Holdout 분할 생성 |
| `GET /api/splits/{id}` | 분할 메타데이터·CSV 경로 조회 |
| `POST /api/deletion-requests/` | S1·S2의 Base·Episode 생성 |
| `GET /api/deletion-requests/{id}` | Episode 이미지 ID·레이블 조회 |

모델·예측·학습 이력·Unlearning 실행 API와 D 화면은 이 main에 없다. `fixtures/predictions_*.json`, `history.json`은 해당 기능의 B 로컬 계약 제안이다. 현재 여섯 API의 응답이라고 표시하지 않는다.

## 새로 연결한 부분

`ml/step1_backend_bridge.py`는 실제 API가 돌려준 CSV 경로를 읽고 다음을 확인한다.

- Train 10,000개, Base 9,500개, Episode 500개와 ID 중복·교집합·합집합.
- Train 클래스당 1,000개, S1 Episode 클래스당 50개, S2 지정 클래스 500개.
- Train과 Base·Episode 사이 레이블 일치 및 공식 train 출처.
- `cifar10-train-00123`과 `cifar10_v1_train_000123`의 원본 인덱스 대응. 원래 backend ID도 함께 보존하고 비표준 자릿수 표기를 거부한다.

버전과 `run_mode`는 호출자가 명시한다. 숫자형 split/deletion ID는 `backend_split_id`, `backend_deletion_request_id`로 보존하며 없는 model·checkpoint ID를 만들지 않는다. `schema_version: "1.1"`은 이 B 입력 표현에만 적용하며 backend 전체 응답의 v1.1 준수를 뜻하지 않는다. 이 검증은 파일 구조와 관계를 검사하며, 실제 데이터 출처나 파일의 원본 무결성을 인증하지 않는다.

## 실행 준비 수정

- `requirements.txt`에 누락된 `Flask-SQLAlchemy`를 추가했다.
- `backend_api/requirements-step1.txt`에 학습 없이 API 모의 검증에 필요한 의존성을 분리했다.
- `python -m flask --app backend_api/app.py init-db` 명령을 추가했다. 없는 테이블을 생성하며 기존 행을 지우지 않는다. 기존 스키마를 변경하는 migration 기능은 아니다.

## 검증과 한계

```console
python -m pip install -r backend_api/requirements-step1.txt
python scripts/verify_b_step1_backend.py
python -m unittest discover -s tests
```

실제 Flask 라우트와 임시 SQLite DB·CSV를 사용한다. 데이터 로더만 검증 프로세스 안에서 합성 레이블로 바꾼다. CIFAR-10·SVHN 이름 각각에 seed 21·42와 S1·S2를 조합한 8개 경우, 99개 검사를 통과했다. 두 데이터셋 모두 합성 Train 50,000·Test 10,000을 사용하므로 SVHN 공식 데이터 크기를 검증한 결과가 아니다. 데이터 다운로드·모델 학습은 수행하지 않았다.

보고서: [backend_step1_validation.json](../../reports/backend_step1_validation.json). 요청·응답 예제는 `artifacts/b_step1_backend_mock/api_examples.json`에 저장한다. 이는 독립 pytest 테스트 99개가 아니라 스크립트 내 검사 99개다. 별도 단위 테스트는 총 34개이며 기존 계약 테스트 23개를 포함한다.

C 담당 후속 검토 사항은 남아 있다: 동시 POST의 중복 생성, 재사용하는 CSV의 누락·변조 확인, 잘못된 Train 크기의 생성 차단, 정수처럼 보이는 실수 seed의 오류 처리. 순차 재사용 검사 통과는 이 문제들의 해결을 의미하지 않는다. B 로더의 검증도 서버 오류를 수정한 것은 아니다.

S1-10은 A의 실제 데이터·C의 전체 계약·D 화면 공동 검증이 남아 **BLOCKED**다. 이전 백엔드에서 실행한 98개 테스트 결과를 이 main의 결과로 재사용하지 않는다.
