# A 공동개발과 코드 연결 안내

작성일: 2026-11-11. A 담당 2명이 따로 구현한 코드를 나중에 합칠 수 있도록 하는 경계와 검증 규칙이다. 2026-11-11 팀원의 `aran` 브랜치 선택 알고리즘을 받아 명시적 factory로 연결했다. 공식 데이터·C/D 전체 통합은 남아 있다. 원본과 연결 내역은 [aran 기록](A_ARAN_INTEGRATION.md)을 따른다. 이번 개선의 대상 브랜치는 `KIMJUNHYUK`이며 기준과 보존 범위는 [개선 내역](A_PUBLISH_CHANGES.md)을 따른다.

## 소유권과 연결 지점

| 영역 | 권장 주담당 | 다른 코드가 의존할 공개 계약 |
|---|---|---|
| 원본 확보·출처·해시 | A1 | provider의 `source_manifest()` |
| 원본 레이블·이미지 읽기 | A1 | `get_labels(source_split)`, `get_image(source_split,index)` |
| Train/Validation/Public Test/Holdout 선택 | A2 | selector의 `select_splits(labels,seed)` |
| S1/S2 Episode 선택 | A2 | `select_episode(train_ids,train_labels,scenario,seed)` |
| 산출물 정규화·ID·해시·검증 | A 공동, A2 취합 | 고정 CSV 계약과 공통 검증기 |
| 정답 없는 Holdout 입력 로더 | A1 구현, A2 검증 | ID·이미지만 반환하는 별도 진입점 |
| Flask·DB·API ID 등록 | C, A2 연결 | `prepare_data(...)->RunResult`의 상대 경로와 A ID |
| 실제 데이터 화면 | D, A 공동 검증 | API 값·이미지·원본 ID·저장 파일의 일치 |

공통 진입점은 다음과 같다. Flask·DB를 A 모듈에 직접 끌어오지 않는다.

```python
from data_pipeline import prepare_data

result = prepare_data(config, inputs, output_dir, on_progress)
```

`config`는 JSON 직렬화 가능한 설정, `inputs`는 C가 해석한 입력 경로·데이터 참조, `output_dir`는 아직 존재하지 않는 작업 전용 출력 경로다. 이미 존재하는 빈 폴더도 거절한다. `on_progress`는 진행 상황 콜백이다. 반환 산출물 경로는 출력 폴더 기준 상대 경로로 전달하고, C가 등록·API 자원 ID 연결을 담당한다.

## provider 계약

provider는 다음 속성과 메서드를 제공한다.

```python
dataset_id: str
dataset_version: str
run_mode: str                 # mock 또는 research
class_names: list[str]        # 예측 확률과 일치하는 0~9 클래스 순서

get_labels(source_split)      # NumPy int64 [N], split은 train 또는 test
get_image(source_split,index) # NumPy uint8 [3,32,32], 전처리 전 원본 이미지
source_manifest()            # JSON 직렬화 가능한 출처·버전·해시 정보
```

provider는 원본 source index의 의미와 순서를 바꾸지 않는다. 이미지 전처리는 공개 로더 경로에서 한 번 수행한다. 이미 정규화한 float 이미지를 `get_image`에 넣거나, SVHN 레이블을 두 번 변환하지 않는다.

기본 source 설정:

```json
{"type": "synthetic"}
```

```json
{"type": "torchvision", "root": "data/raw", "download": false}
```

팀원 구현은 모듈을 직접 지정하는 factory로 연결한다.

```json
{
  "factory": "data_pipeline.contrib.teammate_source:make_provider",
  "options": {"root": "data/raw"}
}
```

실행기는 factory를 다음 형태로 호출한다.

```python
make_provider(dataset_id=dataset_id, dataset_version=dataset_version, **options)
```

따라서 어댑터의 factory는 위 키워드를 받고 provider 계약을 만족하는 객체를 반환해야 한다. 임의 폴더 안의 Python 파일을 자동 탐색·실행하지 않고 설정에 명시된 구현만 불러온다. 전달받은 코드를 먼저 읽고 신뢰할 수 있는 모듈을 선택한다.

### 작은 factory 연결 예제

다음은 기존 합성 provider를 감싸 factory 경로의 연결만 확인하는 예다. `data_pipeline/contrib/demo_source.py`에 두고 package를 import할 수 있게 구성한다.

```python
from data_pipeline.providers import SyntheticProvider


def make_provider(*, dataset_id, dataset_version, **options):
    if options:
        raise ValueError("이 합성 예제는 options를 받지 않습니다.")
    return SyntheticProvider(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
    )
```

`source` 설정은 다음과 같이 선택한다.

```json
{"factory": "data_pipeline.contrib.demo_source:make_provider", "options": {}}
```

이 예제는 계속 `run_mode=mock`이다. 팀원의 실제 원본 구현을 연결할 때에는 factory가 반환하는 객체를 위 provider 계약에 맞게 구현하고, 출처·해시와 이미지·레이블의 원본 대응을 검증한다.

## 선택기 계약

기본 선택기는 교체 가능하다. source provider를 바꾸더라도 정식 수량·출처·ID 조건은 그대로 유지한다.

```python
select_splits(labels, seed)
# labels = {"train": np.ndarray[int64], "test": np.ndarray[int64]}
# 반환: {"train": [source_index,...], "validation": [...],
#        "public_test": [...], "holdout": [...]}

select_episode(train_ids, train_labels, scenario, seed)
# 반환: 선택된 Episode sample_id 목록
```

`train`·`validation` 반환 인덱스는 공식 train 배열의 인덱스이고, `public_test`·`holdout`은 공식 test 배열의 인덱스다. 정식 Train에서 Episode를 선택하고, 나머지 Train을 Base로 정한다.

사용자 선택기는 설정에 factory와 options를 명시한다. selector factory는 `factory(**options)`로 생성된다. 선택기가 임의의 ID·레이블을 반환하더라도 상위 준비 단계가 수량·출처·유일성·분포·집합 관계를 다시 검사해야 한다.

선택 알고리즘이 바뀌어 ID 목록이 달라지면 새 split/deletion ID가 나오는 것이 맞다. 기본 선택기와 꼭 같은 목록을 출력해야 하는 것은 아니지만, 같은 선택기·같은 설정·같은 원본의 재생성 결과는 같아야 한다. 비교할 Unlearning 방법은 하나의 확정된 삭제 요청을 공유한다.

## 팀원 코드를 받은 뒤의 순서

1. ZIP이나 폴더의 원본을 별도 보관하고 파일 목록·버전·의존성·실행 명령을 확인한다.
2. 원본 레이블·이미지 로딩, 분할 선택, 삭제 선택 중 교체할 경계를 정한다.
3. 기존 `data_pipeline/` 전체를 덮어쓰기 전에 어댑터 모듈을 추가한다. 기존 public 진입점과 CSV 계약은 유지한다.
4. 설정 파일에 사용할 factory와 options를 명시한다. 바뀐 설정은 새 파일로 저장한다.
5. 아직 존재하지 않는 새 output 경로에서 실행한다. 기존 실험 파일을 직접 수정하거나 다른 ID 집합을 같은 ID로 덮어쓰지 않는다.
6. 아래 공통 검증을 통과시킨다. 실패 원인을 고치기 위해 공식 표본 수나 검증 오차를 임의로 줄이지 않는다.
7. 같은 설정으로 다른 폴더에 재실행해 ID·클래스 분포·내용 해시를 비교한다.
8. 구현 차이·선택 이유·코드 작성자·검증 보고서를 기록하고 C·D 연결을 확인한다.

팀원이 이미 CSV를 생성했다면, 그 파일을 표준 열과 정규 ID로 정규화한 뒤 같은 검증기를 통과시킨다. 출처·원본 인덱스·레이블 매핑이 없는 파일의 값이나 메타데이터를 추측하여 research 결과로 만들지 않는다.

표준화한 bundle 검사 명령:

```console
python scripts/validate_a_step1.py --bundle artifacts/a_step1_demo --report reports/a_import_check.json
```

프로그램에서 사용할 경우 `data_pipeline.validation.validate_bundle(bundle_dir, provider=None)`를 호출한다. 유효한 결과는 `status`와 `checks`를 담은 dict이며, 실패는 `ProjectError`로 전달한다. 공식 provider 없이 수행한 파일 검증은 원본 출처를 인증한 결과가 아니다. 실제 원본 provider를 함께 넘겨 원본 index·레이블·파일 메타데이터까지 대조한다.

## 반드시 통과할 검증

| 검증 | 거절해야 하는 예 |
|---|---|
| 데이터 정체성 | 다른 dataset ID나 내부 버전의 파일을 혼합 |
| 원본 ID | index 자릿수만 바꾼 같은 원본의 별칭, 음수·범위 밖 index |
| 분할 개수 | Train 9,999개, Holdout 클래스당 49개 |
| 분할 출처·중복 | 공식 test를 Train에 사용, Train/Validation 중복 |
| 클래스·정답 | 클래스 범위 밖 값, 이미지 ID와 다른 레이블 결합 |
| 삭제 조건 | Episode 499개, S1 불균형, S2 클래스 3 밖의 샘플 |
| 집합 관계 | Base/Episode 중복, Train 일부 누락·외부 ID 추가 |
| Holdout 계약 | 입력 CSV에 label 열 포함, 입력/정답 ID 누락·중복 |
| 경로 | 상대 경로가 데이터 루트 밖을 가리키거나 입력 이미지 누락 |
| 재생성·출처 | 같은 설정에서 ID 변동, 파일 해시·원본 정보 부재 |
| 연구·합성 구분 | synthetic source를 research 검증 완료로 표시 |

검증은 교체 구현을 신뢰해서 생략하지 않는다. 코드가 제출되었거나 하나의 테스트가 성공했다는 이유로 Step 1 공식 PASS를 표시하지 않는다.

## Holdout과 C 연결

Holdout 입력 CSV의 열은 `sample_id,input_path`, 정답 CSV의 열은 `sample_id,label`이다. 기본 bundle에서는 입력을 `holdout_inputs.csv`, 정답을 `private/holdout_labels.csv`에 보관한다. 입력 로더는 입력 CSV와 이미지 참조만 받아야 하며 Holdout 정답 경로를 인자로 전달하지 않는다. 정답 파일은 추후 확정 모델의 예측을 평가하는 전용 작업에서만 읽는다.

C의 현재 API는 숫자형 split/deletion ID를 사용한다. A의 `split_`/`del_` ID와 동일시하지 않고 대응 관계를 저장한다. C가 A 출력 파일을 등록한 다음 API 응답과 해당 파일의 ID·해시가 같은지 확인한다. C의 기존 API 형식을 A 내부 CSV 계약에 맞추려는 목적으로 조용히 변경하지 않는다.

S1-07의 A+C 공동 확인과 S1-10의 전원 확인은 로컬 모의 검증과 별도다. D의 실제 화면 증거가 없으면 API만 보고 팀 Step 1 전체를 완료했다고 기록하지 않는다.

## 변경 기록

| 날짜 | 변경 | 근거·영향 |
|---|---|---|
| 2026-11-11 | A 공동개발을 provider·selector·공통 검증 경계로 나눔 | 공통 규격 §2·§3·§5·§8·§9, 기존 B 기록 보존 |
| 2026-11-11 | 명시적 factory 선택과 새 출력 폴더 정책 안내 | 팀원 코드 합류 시 기존 실험·ID·출처 보존 |
| 2026-11-11 | 공식 데이터와 모의 검증 완료를 구분 | Step 1 S1-03~10, 최신 aran 기반 변경의 범위는 A_PUBLISH_CHANGES.md 참고 |

앞으로 public 함수·CSV 열·ID 생성 규칙을 바꾸면 변경 이유와 영향을 이 표에 추가하고 A 공동개발자와 C가 함께 확인한다.

## 기존 Backend CSV를 연결하는 예

`configs/a_step1_existing_backend.example.json`에서 공식 source root, 실제 split/deletion 폴더, dataset/version/seed/scenario를 맞춘다. `data_pipeline.backend_snapshot:create_selector`는 기존 CSV의 원본 인덱스와 Episode 선택을 그대로 가져오고 원본 레이블과 대조한다. 새 작업 폴더에서 canonical bundle을 만든 뒤 검증한다. 이는 CSV 어댑터이며 API·DB에 자동 등록하지 않는다.

C가 `inputs.source`나 `inputs.selector`로 경로·구현을 지정하면 실제 사용한 설정이 `run_config.json`에 보존된다. provider를 전달한 검증은 Holdout PNG 픽셀과 원본 index 이미지도 대조한다. 파일만 전달한 검증은 원본 이미지의 인증을 대신하지 않는다.

실제 연결 예: `data_pipeline.contrib.aran_selector:create_selector`와 `configs/a_step1_aran_mock.json`을 사용한다. 원본 함수는 재작성하지 않고 호출하며, 같은 Python 런타임에서 원본 ZIP의 함수 AST와 대조한다. 새 코드가 들어오면 원본 commit과 해시를 다시 고정한다.
