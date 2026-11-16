# aran 브랜치 A 파트 연결 안내

확인일: 2026-11-11(Asia/Seoul). 원본 브랜치는 `aran`, 기준 commit은 `70721a52e4cfa360a14eb04846ce0af9517f1fc2`다. 이 변경은 최신 aran을 기반으로 기존 KIMJUNHYUK 자료를 보존하여 대상 브랜치에 반영하도록 구성했다.

## 무엇을 가져오는가

팀원은 CIFAR-10/SVHN 다운로드, 분할, S1/S2 삭제 대상 선택, 정답 검증, 원본·산출물 해시 기록, 독립 재생성 검증 스크립트를 작성했다. 이번 연결은 그중 분할·Episode 선택 알고리즘을 기존 A 파이프라인의 선택기로 호출한다. 원본의 데이터 다운로드·파일 저장 `main()`을 실행하지 않는다.

원본은 [보관 폴더](../data_pipeline/contrib/aran/README.md)의 `ORIGINAL_SOURCE.zip`에 그대로 남긴다. `UPSTREAM.json`에서 원본 commit, ZIP 해시, 각 파일의 SHA-256과 Git blob SHA-1을 확인한다. import용 `split_dataset.py`는 torchvision import를 `main()` 안으로 옮기고 순수 선택 함수는 유지한다. 원본 대비 함수 AST와 선택 결과의 동등성은 최신 검증 보고서로 확인한다.

작업 시작 기준의 로컬 A 코드는 `b4880ba` 위에 개발되어 있다. 최신 main에는 별도 C·D의 backend/frontend 변경이 있다. 최신 aran 4b27ea5에 포함된 backend/frontend와 A 모듈을 연결하고 합성 API 검증을 추가했다. 공식 데이터·실제 화면 상호작용과 자원 등록의 공동 검증은 별도로 확인한다.

## 원본과 공통 규격의 차이

| 항목 | 원본 aran 구현 | 연결 방법 |
|---|---|---|
| 데이터 루트 | 최신 aran은 저장소 `data/raw`로 통일됨 | 설정의 source root와 output 경로를 명시한다 |
| 분할 난수 | Python `random.Random(seed)` | 원본 알고리즘을 그대로 사용한다 |
| 시드 | 실행 스크립트의 `SEED=21` 전역 상수 | 설정에서 21·42를 전달하고 원본 코드를 편집하지 않는다 |
| 샘플 ID | `cifar10_train_000123`처럼 내부 버전 없음 | 원본 index를 보존해 `cifar10_v1_train_000123`으로 정규화하고 대응표를 보관한다 |
| 분할 열 | `dataset`, seed 등 추가 열 | 공통 `dataset_id,dataset_version,...` 계약으로 출력한다 |
| 삭제 요청 | `request_id,dataset,seed,scenario,sample_id` | 공통 split/deletion ID와 `forget_requests.csv` 열로 출력한다 |
| 데이터 출처 기록 | 자체 `schema_version=1`, 여러 데이터셋을 한 manifest에 기록 | 실제 provider의 버전·클래스 순서·원본 파일 해시와 작업별 bundle을 사용한다 |
| Holdout | PNG와 정답을 별도 파일로 저장 | 공통 검증기에서 ID·경로·해시를 확인하고, provider가 있으면 원본 index의 픽셀도 대조한다 |

같은 seed여도 기존 NumPy 기본 선택기와 팀원의 Python 난수 선택기는 다른 샘플을 고를 수 있다. 이는 두 구현을 연결할 때 보존해야 할 차이다. 선택 결과가 다르면 새 split/deletion ID로 기록하고, 다른 방법의 실험에는 하나의 확정된 요청을 공유한다. 기존 분할이나 ID를 덮어쓰지 않는다.

`selection_source.json`은 선택 알고리즘의 출처·원본 commit을, `upstream_id_map.csv`는 원본 버전 없는 ID와 정규 ID의 대응을 보존하는 sidecar다. 실행 결과의 산출물 목록과 등록 해시를 함께 확인한다. 원본 CSV 자체를 수정하거나 원본 ID가 공통 규격을 이미 만족했다고 기록하지 않는다.

## 합성 데이터로 연결 검증

저장소 루트에서 A 개발용 의존성을 설치한 환경을 사용한다.

```console
python -m pip install -r backend/requirements-step1.txt
python scripts/prepare_a_step1.py --config configs/a_step1_aran_mock.json --output artifacts/a_step1_aran_demo
python scripts/validate_a_step1.py --bundle artifacts/a_step1_aran_demo
python scripts/verify_a_step1_aran.py
```

출력 경로는 아직 존재하지 않아야 한다. 이미 예제가 있으면 다른 새 이름으로 바꾼다. 검증 보고서는 `reports/a_step1_aran_validation.json`에 기록한다. 검사 수·실제 상태는 최신 보고서를 따른다. 합성 검증은 팀원 선택 함수와 어댑터·공통 계약의 연결을 확인하며 공식 이미지 분할의 완료 증거가 아니다.

선택기 설정은 다음 형태다.

```json
{
  "selector": {
    "factory": "data_pipeline.contrib.aran_selector:create_selector",
    "options": {"dataset_id": "cifar10", "dataset_version": "v1"}
  }
}
```

dataset/version과 선택기 options는 서로 일치해야 한다. source provider는 합성 또는 공식 torchvision 원본 중 하나를 명시한다. C가 해석한 실제 경로·구현은 `inputs.source`, `inputs.selector`로 전달할 수 있으며 실제 사용한 설정을 저장한 `run_config.json`으로 재현한다.

## 공식 원본으로 실행할 때

공식 원본과 호환되는 torch·torchvision·scipy 환경을 준비한 뒤 `configs/a_step1_aran_research.json`의 source root와 다운로드 설정을 확인한다. 기본 다운로드가 꺼져 있으면 원본을 먼저 해당 위치에 준비한다. 팀원의 평면 raw 폴더는 `source.svhn_subdir: ""`로 지정한다. 기존 `raw/svhn` 폴더를 사용할 때는 `"svhn"`으로 바꾼다. source root와 상대 폴더 설정으로 경로를 하나로 정하고 자동 파일 이동이나 경로 추측을 하지 않는다.

```console
python -m pip install -r requirements-a-step1-research.txt
python scripts/prepare_a_step1.py --config configs/a_step1_aran_research.json --output artifacts/a_step1_aran_research_cifar10_seed21_s1
python scripts/prepare_a_step1_matrix.py --config configs/a_step1_aran_research.json --output artifacts/a_step1_aran_research_matrix
```

일괄 실행은 CIFAR-10/SVHN × seed 21·42 × S1/S2를 각각 새 출력에 생성하고 재생성을 비교한다. 실행기가 dataset/version을 각 경우에 맞춰 선택기 options에도 전달하는지 검증한다. 시드 42를 만들기 위해 원본 `SEED` 상수를 고치거나 기존 결과 폴더를 재사용하지 않는다.

이번 로컬 연결 검증만으로 공식 원본 다운로드·실데이터 8개 경우·팀원의 이전 실행 결과를 독립 확인했다고 기록하지 않는다. 원본 README에는 시드 21 완료 기록이 있지만, 이번에 가져온 코드 snapshot에는 공식 실행 결과 전체가 포함되어 있지 않다. 정식 S1-03~08은 실제 provider·원본 해시·이미지·산출물·재생성 보고서로 확인하고, S1-07/10 공동 완료는 C 저장·D 화면과 전원 계약 증거를 확인한 뒤 판단한다.

## 공동개발자가 이어서 전달할 자료

팀원에게 사용한 원본 경로, 실행 환경, 시드별 설정, `dataset_manifest.json`, 분할·삭제 요청 CSV, 검증 로그와 원본 파일 해시를 받는다. 공식 이미지와 Holdout 정답은 팀의 보관 정책에 맞게 관리하고, 예측 작업에는 Holdout 정답 경로를 전달하지 않는다.

다음 코드를 받았을 때는 원본 commit을 새로 고정하고 원본 snapshot과 수정 내역을 추가 보관한다. 새 버전 선택 결과를 새 작업 폴더에서 공통 검증기로 검사한다. 기존 실험의 출처·ID·해시를 새 결과로 소급해서 바꾸지 않는다.
