# aran 기반 A Step 1 개선 내역

기준: `aran` commit `70721a52e4cfa360a14eb04846ce0af9517f1fc2`. KIMJUNHYUK에서 A 데이터·실험 관리 기능을 제공하는 변경이다.

## 수정한 문제

1. 독립 재현 실행기의 `str(project_dir) / "data_pipeline"` 표현식이 TypeError를 내던 문제를 올바른 Path 결합으로 수정했다.
2. 저장된 manifest의 seed를 검증하고 하위 프로세스에 전달한다. seed 42 결과를 코드 상수 21로 재생성하던 문제를 막았다.
3. `split_dataset.py --seed 21|42`를 추가했다. torchvision은 실제 데이터 로딩 시 import하므로 함수 검사와 `--help`에는 모델 라이브러리가 필요하지 않다.
4. `validate_requests`의 패키지 import와 기존 스크립트 직접 실행을 모두 지원한다.
5. 팀원의 선택 함수를 재사용하는 공통 실행기에 명시적 provider·selector 설정, canonical ID·원본 대응표, 무결성·분포·Holdout 픽셀 검증을 연결했다.

최신 aran에는 원본 경로 통일 수정(`9b834f3`)이 이미 포함되어 있다. 이전 검토에서 발견한 경로 차이를 이번에 새로 고친 것으로 기록하지 않는다. 분할·Episode 선택의 핵심 여섯 함수는 원본 archive와 AST로 대조한다.

## 보존과 범위

- 현재 브랜치는 A 데이터 파이프라인과 백엔드·화면 연결을 유지한다.
- aran에서 삭제한 구형 `backend_api`는 되살리지 않는다. 작업 중 추가된 최신 aran의 backend/frontend 변경도 함께 반영하며, 실제 데이터·화면 상호작용의 공동 검증은 별도 단계다.
- 원본 코드는 `data_pipeline/contrib/aran/ORIGINAL_SOURCE.zip`, commit·해시는 `UPSTREAM.json`으로 보존한다.
- 원본의 버전 없는 ID는 대응표를 남겨 공통 ID로 정규화한다. 선택 결과가 다르면 새 split/deletion ID를 부여한다.
- 기존 결과를 덮어쓰지 않고 새 작업 폴더를 사용한다.

## 검증

```console
python -m pip install -r requirements-a-step1.txt
python scripts/verify_a_step1_aran.py
```

최신 [A 검증 보고서](../reports/a_step1_aran_validation.json)는 합성 8개 조건의 정확한 재생성과 전체 단위 테스트를 기록한다. 재현 실행기는 실제 별도 Python 프로세스에서 import 경로·seed 전달·출력 격리·실패 전파를 검사한다.

공식 CIFAR-10·SVHN 데이터의 새 실행은 수행하지 않았다. S1-03~08 정식 데이터 완료와 S1-07·10의 C/D 공동 확인은 이 합성 검증으로 대체하지 않는다. [공식 체크 상태](../reports/a_step1_verification_results.csv)를 따른다.

## 최신 aran의 웹 연결 보완

작업 중 `aran`에 `4b27ea5`가 추가되어 main의 backend/frontend도 반영했다. 이 병합에는 백엔드가 import하는 A 모듈 3개가 빠져 있었다. C의 기존 인터페이스 구현(`18dd7ff`)을 바탕으로 `data_pipeline/datasets.py`, `splits.py`, `deletions.py`를 연결하고, 선택은 같은 AranSelector를 사용한다. 빈 requirements 목록도 실제 직접 의존성으로 복구했다.

백엔드는 명시적 패키지 import를 사용하며 실제 frontend 템플릿 경로를 참조한다. 이 연결의 API·이미지·화면 렌더링 검사는 합성 원본과 격리된 SQLite/데이터 디렉터리를 사용한다. 공식 이미지 기반 화면 검증과 최종 연구 완료는 별도다.

```console
python -m pip install -r backend/requirements-step1.txt
python -m flask --app backend/app.py run
```

위 가벼운 의존성은 합성 검증용이다. 실제 데이터 API에는 공식 원본과 torch/torchvision이 추가로 필요하며 root requirements로 설치할 수 있다. 네트워크 데이터 다운로드를 수행한 검증 결과로 표기하지 않는다.

후속 C 검토 항목: 동시 생성 요청의 중복 제어와, 기존 DB 행을 재사용할 때 해당 CSV 파일의 누락·변조를 다시 확인하는 처리는 별도 개선이 필요하다. 이번 연결 검증은 순차 실행과 새 작업의 유효 입력·거절 조건을 확인한다.

웹 API의 공식 원본 위치는 기본 `data/raw`이며 `PROJECT6_RAW_DIR`로 명시할 수 있다. `PROJECT6_SVHN_SUBDIR`은 기본 빈 문자열(평면 raw 폴더), `PROJECT6_DOWNLOAD_DATA=1`은 명시적 다운로드 허용이다. 기본값은 자동 다운로드를 하지 않는다. API 테스트는 원본 provider만 합성 입력으로 대체하며 실제 모델을 학습하지 않는다.

## A 담당 범위 정리

담당 정정에 따라 이전 모델·Unlearning 코드, 공개 Baseline 노트북·가중치·실험 자료, 전용 예측·이력 fixture와 검증 도구·보고서를 현재 브랜치에서 제거했다. A 공통 샘플은 SyntheticProvider의 원본 ID·정답·이미지로 독립 생성하며, 예측 지표는 생성하지 않는다. A 파이프라인·CSV 변환기·백엔드·화면과 공식 원본 로더의 의존성은 유지한다.
