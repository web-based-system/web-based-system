# Project 6 — aran 기반 A Step 1 개선

선택 알고리즘은 `aran`의 `70721a5`에 고정하고, 최신 main 통합인 `4b27ea5`도 반영했다. 기존 `KIMJUNHYUK`의 공개 예제·B 코드·출처 기록을 보존했다. A의 데이터 준비·삭제 요청·재생성 검증을 개선하고 공동개발자가 교체할 수 있는 입력·출력 경계를 추가했다.

## 개선한 동작

- 재현성 하위 프로세스의 경로 오류를 수정하고 저장된 seed 21·42를 전달한다.
- 기존 분할 스크립트는 `--seed 21|42`로 실행한다. 선택 함수는 팀원 코드 그대로다.
- 공통 실행기는 dataset version·원본 인덱스·ID 대응·파일 해시를 보존한다.
- Train 10,000 / Validation 2,000 / Public Test 2,000 / Holdout 500, S1/S2의 Base 9,500 / Episode 500을 독립 검증한다.
- Holdout 입력과 정답을 분리하고 실제 이미지가 원본 인덱스와 일치하는지도 검사한다.
- provider·selector를 factory로 교체할 수 있어 공동개발자 코드가 와도 기존 실험을 덮어쓰지 않는다.

## 시작하기

저장소 루트, Python 3.10 이상, 별도 가상 환경에서 실행한다.

```console
python -m pip install -r backend/requirements-step1.txt
python scripts/prepare_a_step1.py --config configs/a_step1_aran_mock.json --output artifacts/a_step1_demo
python scripts/validate_a_step1.py --bundle artifacts/a_step1_demo
python scripts/verify_a_step1_aran.py
```

출력은 아직 존재하지 않는 새 경로로 지정한다. 검증은 합성 8개 조건과 재생성·오류 거절·전체 단위 테스트를 실행한다. 최신 결과는 [검증 보고서](reports/a_step1_aran_validation.json)를 따른다. 합성 성공을 공식 데이터 Step 1 완료로 표시하지 않는다.

## 공식 데이터

```console
python -m pip install -r requirements-a-step1-research.txt
python scripts/prepare_a_step1_matrix.py --config configs/a_step1_aran_research.json --output artifacts/a_step1_research_matrix
```

호환되는 torch·torchvision 환경과 공식 원본이 필요하다. `configs/a_step1_aran_research.json`의 root를 확인하고, 원본이 없을 때만 `download: true`를 명시한다. 팀원 코드의 SVHN 보관 방식은 raw 루트의 `.mat` 파일이므로 `svhn_subdir: ""`이다. `raw/svhn` 폴더를 사용할 경우에는 `"svhn"`을 지정한다.

기존 standalone 명령도 유지한다.

```console
python data_pipeline/split_dataset.py --seed 42
python data_pipeline/create_episode.py
python data_pipeline/validate_labels.py
python data_pipeline/validate_requests.py
python data_pipeline/record_dataset.py
python data_pipeline/verify_reproducibility.py
```

이 명령은 기존 `data/`를 사용하며 기존 산출물을 덮어쓰지 않는다. 공통 v1.1 정규 ID와 작업별 출력이 필요하면 위 JSON 설정 기반 실행기를 사용한다. 원본 스크립트 형식과 canonical bundle 형식을 섞지 않는다.

## 안내 문서

- [A 담당 단계별 할 일](docs/A_STEP1_GUIDE.md)
- [공동개발자 코드 연결 계약](docs/A_COLLABORATION.md)
- [aran 원본·변경·통합 기록](docs/A_ARAN_INTEGRATION.md)
- [이번 개선 및 남은 일](docs/A_PUBLISH_CHANGES.md)
- [작은 공통 샘플](fixtures/README.md)

`selection_source.json`에 팀원 코드 commit을, `upstream_id_map.csv`에 원본 ID와 정규 ID 대응을 보존한다. CSV 검증은 Flask·DB에 의존하지 않는다. 구형 `backend_api/`는 복원하지 않고 최신 `backend/`와 frontend 템플릿에 A 모듈을 연결한다. API·이미지·화면 렌더링은 합성 입력으로 검사하며 실제 데이터 화면의 공동 검증은 별도다.

## 기존 B 기록

[B 작업 설명](B_STEP1_WORK_SUMMARY.md), `ml/`, 공개 예제 증거와 과거 검증 보고서를 보존했다. 해당 보고서는 당시 백엔드 기준의 이력이며 현재 A 코드의 검증 결과와 구분한다. `scripts/verify_b_step1_backend.py` 등 구형 API 검증은 삭제된 `backend_api` 코드가 필요하다. 이번 A 검증은 구형 서버를 실행하거나 팀 전체 API 완료를 주장하지 않는다.

## Step 1 웹 서버

```console
python -m pip install -r backend/requirements-step1.txt
python -m flask --app backend/app.py run
```

공식 데이터가 필요한 API는 원본·모델 라이브러리를 추가로 준비한다. A 파일 검증 자체는 Flask나 DB를 import하지 않는다.
