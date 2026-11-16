> 이 문서는 기존 standalone 형식의 호환 실행 안내다. 공통 v1.1 ID·작업별 산출물과 21/42 일괄 실행은 [루트 README](../README.md)와 [개선 내역](../docs/A_PUBLISH_CHANGES.md)을 따른다.

# Project 6 — 데이터 준비 및 검증

CIFAR-10과 SVHN을 불러오고, 과제에 필요한 데이터 분할과 삭제 요청을 생성·검증하는 코드다. 현재 범위는 역할 A의 20% 단계 중 데이터 준비 부분이다.

## 프로젝트 구조

    web-based-system/
    ├── data_pipeline/                  # 데이터 준비 Python 코드
    │   ├── load_dataset.py
    │   ├── split_dataset.py
    │   ├── create_episode.py
    │   ├── validate_labels.py
    │   ├── validate_requests.py
    │   ├── record_dataset.py
    │   └── verify_reproducibility.py
    ├── data/                            # 실행 시 생성
    │   ├── raw/
    │   ├── manifests/
    │   ├── labeled/
    │   ├── holdout/
    │   └── forget_requests.csv
    ├── .gitignore
    ├── README.md
    └── requirements.txt

data_pipeline/은 코드 파일을 모으기 위한 디렉터리다. Python 파일명이나 경로가 위 목록과 다르면 실행 명령을 실제 저장 위치에 맞춰 조정한다. 스크립트의 데이터 경로 설정도 프로젝트 구조에 맞는지 확인한다.

## 데이터 구성

아래 수량은 데이터셋별 기준이다.

| 집합 | 전체 수량 | 클래스당 수량 | 원본 |
| --- | ---: | ---: | --- |
| Train | 10,000 | 1,000 | 공식 train |
| Validation | 2,000 | 200 | 공식 train |
| Public Test | 2,000 | 200 | 공식 test |
| Holdout | 500 | 50 | 공식 test |

Train은 삭제 요청별로 Base 9,500장과 Episode 500장으로 나눈다.

| 시나리오 | Episode | Base |
| --- | --- | --- |
| S1 | 클래스마다 50장 | 클래스마다 950장 |
| S2 | 클래스 3에서 500장 | 클래스 3은 500장, 나머지는 클래스마다 1,000장 |

CIFAR-10/SVHN과 S1/S2 조합으로 삭제 요청 4개를 만든다. 각 요청의 Base는 해당 데이터셋 Train에서 해당 요청의 Episode ID를 제외해 구성한다.

## 설치

Python 3.10 이상을 권장한다. 가상환경을 만든 뒤 저장소의 기존 requirements.txt를 사용한다.

### Windows PowerShell

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

데이터 파이프라인에 필요한 torch, torchvision, scipy가 requirements.txt에 없다면 기존 목록을 지우지 말고 누락된 패키지만 추가한다. SVHN의 .mat 파일을 읽을 때 scipy가 필요하다.

## 데이터 생성 및 검증

저장소 최상위 디렉터리에서 다음 명령을 순서대로 실행한다. load_dataset.py는 첫 실행 때 원본을 다운로드하므로 네트워크 연결이 필요하다.

    python data_pipeline/load_dataset.py
    python data_pipeline/split_dataset.py --seed 21
    python data_pipeline/create_episode.py
    python data_pipeline/validate_labels.py
    python data_pipeline/validate_requests.py
    python data_pipeline/record_dataset.py
    python data_pipeline/verify_reproducibility.py

| 순서 | 스크립트 | 결과 |
| --- | --- | --- |
| 1 | load_dataset.py | CIFAR-10/SVHN 공식 원본 다운로드 및 로딩 |
| 2 | split_dataset.py | 네 집합 분할, 정답 CSV, Holdout 입력 이미지 생성 |
| 3 | create_episode.py | S1/S2 삭제 요청 생성 |
| 4 | validate_labels.py | 저장된 정답·ID·원본 라벨·Holdout 입력 검사 |
| 5 | validate_requests.py | Episode 수량·분포·ID·재현성 검사 |
| 6 | record_dataset.py | dataset_manifest.json에 환경·설정·파일 해시 기록 |
| 7 | verify_reproducibility.py | 임시 디렉터리에서 재생성한 결과와 기존 파일 비교 |

requirements.txt를 갱신하기 전에 기존 의존성을 확인한다. pip freeze는 현재 가상환경의 패키지 전체를 출력하므로 팀의 기존 목록을 무조건 덮어쓰지 않는다.

생성 스크립트는 기존 파일을 덮어쓰지 않도록 설정되어 있다. 이미 산출물이 있다면 보관한 뒤 별도 작업 사본에서 다시 생성한다. 원본은 재사용할 수 있다.

## 생성 파일

| 경로 | 설명 |
| --- | --- |
| data/raw/ | CIFAR-10 및 SVHN 원본 |
| data/manifests/split_manifest.csv | 분할 ID·원본 인덱스·분할명·시드; 정답 열 없음 |
| data/manifests/dataset_manifest.json | 데이터 출처·실행 환경·설정·원본 및 결과 파일 해시 |
| data/labeled/train_labels.csv | Train 정답과 Base/Episode 구분 |
| data/labeled/validation_labels.csv | Validation 정답 |
| data/labeled/public_test_labels.csv | Public Test 정답 |
| data/forget_requests.csv | 데이터셋·시나리오별 Episode ID |
| data/holdout/inputs/ | 정답 없이 추론할 Holdout 이미지 |
| data/holdout/holdout_inputs.csv | Holdout ID와 입력 파일 경로 |
| data/holdout/holdout_labels.csv | 별도로 관리할 Holdout 정답 |

holdout_predictions.csv는 아직 생성하지 않는다. 최종 모델을 확정한 뒤 예측 단계에서 만든다.

Train·Validation·Public Test 이미지는 PNG로 복사하지 않는다. Dataset의 source_split과 source_index로 원본에서 읽는다. Holdout 정답은 모델 학습과 설정 선택에 사용하지 않는다. 최종 모델을 확정한 뒤 Holdout 입력으로 예측하고, 별도 평가 단계에서 정답과 대조한다.

## Git 관리

.gitignore는 원본 데이터와 Holdout 입력·정답을 제외한다. 분할 명단, 학습·검증·공개 테스트 정답, 삭제 요청, Manifest는 팀의 데이터 관리 방식에 따라 Git에 포함할 수 있다. dataset_manifest.json에는 Holdout 정답값이 아니라 파일 경로·크기·해시가 기록된다.

이미 Git이 추적하는 파일은 .gitignore에 규칙을 추가해도 추적이 해제되지 않는다. 업로드할 파일을 확인한다.

    git status --short

다른 컴퓨터에서 재현성을 확인하려면 원본 데이터가 필요하다. 원본과 Holdout 파일은 Git에서 제외하므로, 팀원은 각자 원본을 내려받고 데이터를 생성해야 한다. 작성자 환경에서의 검증이 다른 컴퓨터의 검증을 대신하지 않는다.

## 현재 상태와 후속 작업

원본 작성자의 시드 21 로컬 완료 기록은 별도 이력이다. 이 변경에서는 합성 8개 조건과 자동 테스트로 코드를 검증하며, 공식 원본의 새 21·42 실행 및 C/D 통합 완료를 주장하지 않는다. 기존 결과를 보존하고 시드를 바꿔 실행한다.

## 데이터 출처

- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [SVHN](http://ufldl.stanford.edu/housenumbers/)
