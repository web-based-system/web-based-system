# A 담당 Step 1 실행 안내

작성일: 2026-11-11. 본인의 담당을 A로 정정한 이후의 작업 기준이다. 이번 개선은 최신 aran을 기반으로 KIMJUNHYUK에 반영하는 변경이다.

A의 Step 1 목표는 **공식 CIFAR-10·SVHN에서 요구한 데이터를 뽑고, 같은 설정으로 같은 분할·삭제 대상을 다시 만들 수 있게 하는 것**이다. 이전에 만든 B 명칭의 공개 예제 자료와 모델 검증 기록은 기존 기록으로 보존한다. A의 공식 데이터 검증 완료 여부는 이 안내와 A 실행 보고서로 따로 확인한다.

## 1. 먼저 역할을 나눈다

두 사람이 A를 공동개발한다면 다음처럼 맡는 것을 권장한다. 이름을 정하기 전의 A1/A2는 역할을 설명하기 위한 임시 구분이다.

| 구분 | 맡을 일 | 상대에게 전달할 것 |
|---|---|---|
| A1: 원본·로더 | CIFAR-10/SVHN 확보, 출처·해시, 원본 인덱스, 이미지 읽기·전처리 | provider 어댑터, 원본 manifest, 실행 방법 |
| A2: 분할·검증 | 고정 시드 분할, S1/S2, 정답 분리, 재생성·무결성 검증 | 분할/삭제 선택기, 정규화한 CSV, 검증 보고서 |
| A 공동 | 파일 계약 검토, 상대 코드 연결, 실제 데이터 재실행 | 같은 조건의 ID·분포·해시 비교 |
| C와 공동 | 숫자형 API ID와 A 자원 ID 대응, 파일 등록·재사용 | API 요청/응답과 저장 파일 대응 |
| D와 공동 | 클래스 분포·삭제 수·이미지·ID 표시 확인 | 실제 데이터 기반 화면 검증 |

이번 구현은 A1과 A2의 연결 지점을 만들고 기본 구현도 제공한다. 팀원의 `aran` 선택기는 `configs/a_step1_aran_mock.json`으로 연결했다. 이후에도 provider 또는 선택기를 명시적으로 바꾸어 연결할 수 있다. 자세한 교체 절차는 [공동개발 안내](A_COLLABORATION.md)를 따른다.

## 2. 이번에 개발하는 범위를 확인한다

| 체크 ID | A가 확인할 내용 | 보존할 증거 |
|---|---|---|
| S1-03 | 네 분할의 전체·클래스별 개수 | 분할 CSV와 통계 |
| S1-04 | 공식 train/test 출처, 원본 인덱스·ID, 분할 중복 0 | 원본 manifest와 검증 결과 |
| S1-05 | Base 9,500 / Episode 500, S1·S2 조건 | 삭제 manifest와 클래스 분포 |
| S1-06 | Base/Episode 교집합 0, 합집합=Train, 같은 삭제 ID 재사용 | `forget_requests.csv`와 검증 결과 |
| S1-07, A+C | 동일 시드·설정의 재생성, 출처·버전·해시 보존 | 재생성 비교와 C 연결 확인 |
| S1-08 | 일반 정답과 Holdout 정답 분리 | CSV 열·ID 대응과 정답 접근 경계 |
| S1-10, 전원 | 공통 입력·출력·API fixture를 각 모듈에서 읽기 | 각 담당 모듈·화면의 공동 검증 |

Step 1 전체에는 B의 공개 예제 실행·출처 확인(S1-01/02), C·D의 API·화면(S1-09)도 포함된다. A 코드의 검사 통과만으로 팀 Step 1 전체를 완료 처리하지 않는다.

이번 범위는 데이터 준비와 그 검증이다. Early/Late 배치 일정·노출 로그·Gap/MIA 평가는 Step 3, Aegis와 최종 Holdout 성능 평가는 Step 5에서 이어 간다.

## 3. 먼저 합성 데이터로 코드 연결을 확인한다

저장소 루트에서 새 가상 환경을 사용한다. A 구현의 의존성 파일과 설치 방법은 저장소 README를 따른다. 실제 데이터를 사용하려면 호환되는 `torch`·`torchvision` 환경이 추가로 필요하다.

한 가지 개발용 경우를 생성한다.

```console
python scripts/prepare_a_step1.py --config configs/a_step1_mock.json --output artifacts/a_step1_demo
```

예제가 이미 있으면 `artifacts/a_step1_my_run`처럼 새 경로로 바꾼다. 출력은 아직 존재하지 않는 경로여야 한다. 비어 있는 폴더라도 이미 존재하면 거절한다. 기존 결과나 미완료 실행이 있으면 새 이름을 쓴다. 기존 실험 파일을 덮어써서 재현 기록을 잃지 않도록 하는 규칙이다.

합성 데이터의 전체 조건과 잘못된 입력을 검사한다.

```console
python scripts/verify_a_step1_aran.py
```

이 스크립트는 CIFAR-10·SVHN 이름 각각에 seed 21·42, S1·S2를 조합한 8개 합성 경우와 재생성·오류 입력 검증을 실행한다. 결과는 `reports/a_step1_aran_validation.json`을 확인한다. **합성 데이터의 검사 성공은 공식 데이터 확보·분할 완료 증거가 아니다.**

개발용 작은 공통 샘플은 이미지 클래스당 2개, 총 20개가 기본이다. 이 샘플로 B·C·D의 연결을 확인할 수 있지만 정식 데이터의 수량을 줄이는 용도로 사용하지 않는다.

## 4. 공식 원본과 출처를 준비한다

공식 원본을 준비한 뒤 `configs/a_step1_research.json`의 source 설정을 확인한다. 기본 원본 위치는 `data/raw`, 자동 다운로드는 `false`다. 이번 개발 과정에서 대용량 연구 데이터를 자동 다운로드하지 않았다.

- CIFAR-10은 공식 Train/Test 원본을 사용한다.
- SVHN은 torchvision의 `train`·`test`와 0~9 라벨을 사용한다. 이미 정규화된 라벨에 10→0 변환을 다시 적용하지 않는다.
- 원본 URL·revision 또는 배포 식별 정보, 다운로드 파일 SHA-256, 클래스 순서, 라벨 매핑을 `dataset_manifest.json`에 남긴다.
- `dataset_version=v1`은 팀 내부 버전이다. 공식 데이터의 배포 버전이라고 설명하지 않는다.
- 원본 파일이 없으면 먼저 공식 데이터 확보 절차를 수행한다. 출처와 파일을 확인하지 않은 데이터를 research 결과로 등록하지 않는다.

기본 이미지 전처리는 ToTensor와 채널별 mean=0.5, std=0.5 정규화다. A 로더에서 한 번 적용하며, B가 다시 정규화하지 않도록 입력 규격을 함께 전달한다.

## 5. 공식 데이터로 분할·삭제 대상을 생성한다

실제 원본을 읽을 수 있는 환경에서 새 출력 폴더를 지정한다.

```console
python scripts/prepare_a_step1.py --config configs/a_step1_research.json --output artifacts/a_step1_research_cifar10_seed21_s1
```

기본 선택기로 8개 경우와 각각의 재생성을 한 번에 실행할 수도 있다. 출력은 새 경로로 지정한다.

```console
python scripts/prepare_a_step1_matrix.py --config configs/a_step1_research.json --output artifacts/a_step1_research_matrix
```

설정 파일의 `dataset_id`, `seed`, `scenario`를 각 경우에 맞춰 저장하고 출력 폴더도 구분한다. 정식 이미지 조건은 CIFAR-10/SVHN × seed 21·42 × S1/S2의 8개 경우다.

| 분할 | 원본 출처 | 총 개수 | 클래스당 개수 |
|---|---|---:|---:|
| Train | 공식 train | 10,000 | 1,000 |
| Validation | 공식 train | 2,000 | 200 |
| Public Test | 공식 test | 2,000 | 200 |
| Holdout | 공식 test | 500 | 50 |

네 분할은 서로 겹치지 않아야 한다. 원본 split과 index를 유지한 `sample_id`를 사용하며, Base/Episode로 나누어도 ID를 새로 만들지 않는다.

| 시나리오 | Episode | Base |
|---|---|---|
| S1 | 각 클래스 50개, 합계 500개 | Train의 나머지 9,500개 |
| S2 | 클래스 3에서 500개 | Train의 나머지 9,500개, 클래스 3의 다른 500개 포함 |

같은 시드·설정·원본에서는 같은 분할과 삭제 대상이 나와야 한다. 모든 Unlearning 방법이 같은 삭제 요청을 참조하도록 생성된 요청 ID와 manifest를 전달한다.

## 6. 생성된 파일을 검토하고 재생성한다

주요 산출물의 열은 다음과 같다. 실제 디렉터리 배치는 실행 결과의 상대 경로 목록을 따른다.

| 파일 | 핵심 열·내용 |
|---|---|
| `dataset_manifest.json` | 원본 출처·버전·해시·클래스·라벨 매핑 |
| `split_manifest.csv` | `sample_id,dataset_id,dataset_version,source_split,source_index,split`; 정답 없음 |
| `train_labels.csv` 등 일반 정답 3종 | `sample_id,label` |
| `deletion_manifest.csv` | `sample_id,role`; base 또는 episode |
| `forget_requests.csv` | `deletion_request_id,split_id,scenario,seed,sample_id` |
| `holdout_inputs.csv` | `sample_id,input_path`; 정답 없음 |
| `private/holdout_labels.csv` | `sample_id,label`; 별도 평가 경로 전용 |
| 실행 설정·검증 결과 | 선택한 구현·시드·설정과 ID·파일 해시, 검증 증거 |

생성 bundle의 루트에는 위 분할·일반 정답·삭제 CSV와 `dataset_manifest.json`, `bundle.json`, `validation_report.json`이 있다. Holdout 정답은 `private/`에 분리하고 이미지는 `images/test/` 아래에 보관한다.

기존 bundle이나 팀원에게 받은 표준화 산출물은 다음 명령으로 검사한다.

```console
python scripts/validate_a_step1.py --bundle artifacts/a_step1_demo --report reports/a_import_check.json
```

파일 검사만 성공했다는 사실로 공식 데이터 출처가 인증되는 것은 아니다. 공식 원본 provider와 실제 파일 해시를 대조하는 절차도 필요하다.

같은 설정을 아직 존재하지 않는 다른 출력 경로로 다시 실행해 분할 ID·삭제 ID, ID 목록, 클래스 분포, 내용 해시가 같은지 대조한다. 시각·장비별 절대 경로는 동일성 해시에 넣지 않는다. 동일성 해시 전체와 `split_`/`del_` 짧은 ID의 관계도 보존한다.

Holdout 입력 경로는 데이터 루트 기준 상대 경로이며 실제 이미지를 읽을 수 있어야 한다. 입력과 정답 파일은 ID가 정확히 일치해야 하지만, 예측·학습 로더는 Holdout 정답 파일을 받거나 읽지 않는다. 코드에 의한 접근 분리는 학생 관리형 정답 가림 절차이며 외부 기관이 통제한 블라인드 평가라는 뜻은 아니다.

## 7. 공동개발자·C·D와 연결한다

공동개발자의 코드를 받으면 기존 파일을 통째로 교체하지 않고 provider 또는 선택기 어댑터를 추가한다. 새로운 설정으로 선택해 같은 검증기를 통과시키고, 기본 구현과 결과 차이를 기록한다. 다른 선택 결과를 기존 split ID 아래에 덮어쓰지 않는다.

C에는 A 작업의 상대 산출물 경로·ID·전체 해시·실행 설정을 전달한다. 현재 백엔드의 숫자형 자원 ID와 A의 `split_`/`del_` ID는 명시적인 대응표로 연결한다. 같은 문자열이라고 가정하거나 A 자원 ID를 임의로 바꾸지 않는다.

D와는 실제 이미지·ID·클래스 분포·삭제 수가 API와 파일에 일치하는지 확인한다. API 호출만 성공하고 실제 화면을 확인하지 못한 상태는 S1-09 전체 PASS가 아니다.

## 8. 완료와 남은 일을 기록한다

| 구분 | 판단 방법 |
|---|---|
| 개발 코드 준비 | 공개 진입점·기본 provider·선택기·CSV·검증·교체 경계가 마련되었는지 확인 |
| 로컬 합성 검증 | 최신 `reports/a_step1_aran_validation.json`의 실행 결과로 확인 |
| 공식 A Step 1 데이터 검증 | 공식 원본 8개 경우의 산출물·출처·해시·재생성·Holdout 경계를 실제로 검증 |
| 팀 공동 완료 | C 저장/재생성과 D 화면, A·B·C·D fixture 연결 증거까지 확인 |

이번 개발은 코드와 합성 검증을 준비하는 단계다. 실제 연구 데이터를 아직 실행하지 않았다면 S1-03~08을 정식 PASS로 올리지 않는다. 공동 검증이 남은 S1-07·S1-10도 실행 증거와 참여 범위를 명시한다. 상태는 `NOT_RUN/PASS/FAIL/BLOCKED`와 유효한 증거 경로로 기록하며, 다른 역할이 작성한 결과를 A 실행으로 소급하지 않는다.

## 참고한 문서와 변경 기록

- 과제 `Project 6.pdf`: 2~4쪽 데이터·정답·삭제 대상, 9~10쪽 Step 1, 19쪽 역할 분담.
- `팀 공통개발 규격_v1.1.pdf`: 2~3쪽 데이터 계약, 6~7쪽 실행 인터페이스, 12~14쪽 저장·ID·fixture, 15~16쪽 Step 1 체크리스트.
- 2026-11-11: 담당을 A로 정정하고 A 공동개발 경계·Step 1 실행·완료 기준을 작성했다. 이전 B 기록은 보존하고 최신 aran 기반 개선과 KIMJUNHYUK 반영 범위는 A_PUBLISH_CHANGES.md를 따른다.

2026-11-11 후속: 팀원의 `aran` 브랜치 A 코드가 올라온 것을 확인해 선택 알고리즘을 로컬에 연결했다. 이후 실행은 [aran 통합 안내](A_ARAN_INTEGRATION.md)와 `reports/a_step1_aran_validation.json`을 참고한다. 이전 NumPy 분할 결과와 ID를 덮어쓰지 않는다.
