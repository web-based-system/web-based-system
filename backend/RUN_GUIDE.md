# 실행 방법

이 파일은 **실행 방법만** 다룹니다. API 하나하나의 요청·응답 모양은 [README.md](README.md)를 보세요.

1. 터미널에 무엇을 입력하면 무엇이 되는지
2. 화면 세 개(`/`, `/improve`, `/experiments`)에서 어떤 버튼을 누르면 무엇이 실행되는지 (뒤에서 부르는 API 포함)

---

## 1. 터미널 명령

모든 명령은 **저장소 루트(`web-based-system/`)** 에서 입력합니다.

### 처음 한 번만

| 입력 | 하는 일 |
|---|---|
| `python -m venv .venv` | 이 프로젝트만 쓰는 파이썬 가상환경(`.venv/`)을 만듭니다 |
| `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) | 가상환경을 켭니다. 터미널을 새로 열 때마다 다시 입력합니다 |
| `python -m pip install -r requirements.txt` | Flask, flask-restx, torch, scikit-learn 등 필요한 패키지를 설치합니다 |
| `python data_pipeline/load_dataset.py` | CIFAR-10, SVHN 원본을 인터넷에서 받아 `data/raw/`에 저장합니다. 이게 없으면 이미지가 필요한 API가 503을 돌려줍니다 |

분할(`split_dataset.py`)과 삭제 요청(`create_episode.py`)은 터미널에서 따로 실행하지 않아도 됩니다. 화면의 **분할 만들기** 버튼(= #3 API)이 대신 실행합니다.

### 서버 켜기 / 끄기

| 입력 | 하는 일 |
|---|---|
| `python backend/app.py` | 서버를 켭니다. `Running on http://127.0.0.1:5000`이 나오면 준비 완료입니다 (torch를 불러오느라 10초쯤 걸림) |
| 서버 터미널에서 `Ctrl + C` | 서버를 끕니다 |

`app.py`는 켜질 때 같은 폴더의 `cnn.py`, `memory_bank.py`, `history.py`를 함께 불러옵니다. 그러니 이 세 파일은 따로 실행하지 않습니다. 실제 학습·Memory Bank 계산은 화면에서 해당 버튼을 눌렀을 때 실행됩니다.

서버를 켜면 이런 것이 생깁니다 (git에는 올라가지 않음):
- `backend/instance/pipeline_api.db`: 분할, 삭제 요청, 모델, 작업 상태를 담는 DB
- `artifacts/`: 학습된 모델(`.pt`), Memory Bank(`.npz`), 실험 결과 파일
- `data/api_runs/seed42/`: `data/`와 다른 시드로 분할을 만들었을 때

### 처음부터 다시 하고 싶을 때

서버를 끄고 `backend/instance/`와 `artifacts/` 폴더를 지운 뒤 다시 켭니다. `data/raw/`(원본)는 지우지 않아도 됩니다.

### 브라우저 주소

| 주소 | 화면 |
|---|---|
| http://127.0.0.1:5000/ | 1 데이터 및 삭제 요청 |
| http://127.0.0.1:5000/improve | 2 모델 · 설정 (Base 모델 B1, CNN 개선 B2, Fine-tuning 설정 B3 저장) |
| http://127.0.0.1:5000/experiments | 3 실험 · 결과 비교 (실험 실행, 학습 이력, Unlearning 결과, 여러 실험 B0~B3 비교, B0 등록) |
| http://127.0.0.1:5000/api/docs | Swagger 문서. 모든 API를 화면 없이 직접 눌러 시험할 수 있습니다 |

**순서는 `/` → `/improve` → `/experiments`** 입니다. 앞 화면에서 만든 ID(분할 ID, 삭제 요청 ID)와 모델 · 설정을 다음 화면에서 씁니다. ID 칸을 누르면 최근에 쓰거나 만든 ID 후보가 나와서 눌러서 넣을 수 있습니다 (`GET /api/recent/{split|deletion|model|experiment}`).

---

## 2. 화면 `/` — 데이터 및 삭제 요청 (Step 1)

화면을 열면 바로 `GET /api/datasets/`(#1)를 불러와 데이터셋 목록을 채웁니다.

### ① 데이터셋 선택

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 데이터셋 선택 (CIFAR-10 / SVHN) | (API 없음) | 클래스 이름, 이미지 크기 등 기본 정보가 바뀝니다 |

### ② 데이터 분할 (Train / Validation / Public Test / Holdout)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 분할 시드 입력 (21 또는 42) + **분할 만들기** | `POST /api/splits/generate` (#3). 서버가 `data_pipeline/split_dataset.py` → `create_episode.py`를 실행 | 분할 ID(`split_...`), 집합별 개수, 중복 0건 확인. 같은 데이터셋·시드로 다시 누르면 새로 만들지 않고 기존 것을 불러옴 |
| 분할 ID 입력 + **ID로 불러오기** | `GET /api/splits/<split_id>` (#4) | 예전에 만든 분할을 다시 보여줍니다 |

### ③ 삭제 요청 (Base / Episode)

②에서 분할을 먼저 만들거나 불러와야 합니다.

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 시나리오 선택 (S1 / S2) | (API 없음) | S2를 고르면 대상 클래스 칸이 나옵니다 |
| 삭제 시드, (S2면) 대상 클래스 + **삭제 요청 저장** | `POST /api/deletion-requests/` (#5) → `GET /api/deletion-requests/<id>` (#6) | 삭제 요청 ID(예: `cifar10_seed21_S1`), Base 9,500 / Episode 500 카드, 클래스별 Base/Episode 막대 |
| 삭제 요청 ID 입력 + **ID로 불러오기** | `GET /api/deletion-requests/<id>` (#6) | 예전에 만든 삭제 요청을 다시 보여줍니다 |

주의할 점:
- 삭제 시드는 **분할 시드와 같아야** 합니다. 다르면 400 오류가 납니다.
- S2의 대상 클래스는 파이프라인 규칙상 **3번만** 됩니다.

👉 여기서 나온 **삭제 요청 ID**를 다음 화면에서 씁니다.

---

## 3. 화면 `/improve` — 모델 · 설정 (Step 4)

### ① Base 모델 · CNN 학습 설정 (B1 / B2)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 분할 ID, 삭제 요청 ID, 미리 채우기(B1 기본 / B2 개선 예시), 설정 칸 + **학습 시작** | `POST /api/models/train` → 1.5초마다 `GET /api/jobs/<id>` | 진행 막대. 끝나면 모델 ID, 구분(B1/B2), 학습 시간, Val Acc |

### ② 학습한 모델 · 에폭별 학습 곡선

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| **이 분할의 모델 불러오기** | `GET /api/models/?split_id=...` | 모델 표 (구분, 설정 요약, 에폭, 학습 시간, Val/Test Acc, 파라미터 수) |
| 표의 "곡선" 체크박스 | `GET /api/models/<id>` | 에폭별 Train/Validation 곡선 |

### ③ Fine-tuning 설정 저장 (B3 방식)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 이름, Step 수, 학습률, 계층 범위, Retain 선택, 조기 종료 + **설정 저장** | `POST /api/ft-presets/` → `GET /api/ft-presets/` | 설정 표에 한 줄 추가. 기본 M2 와 다르면 B3 |

👉 여기서 학습한 **모델**과 저장한 **Fine-tuning 설정**을 다음 화면에서 고릅니다.

---

## 4. 화면 `/experiments` — 실험 · 결과 비교 (Step 3 · 4)

### ① 공개 Baseline(B0) 결과 등록

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 이름, 데이터셋, 지표 등 + **B0 등록** | `POST /api/baselines/` | ⑦ 비교에 B0 행 추가 |

### ② 실험 실행 / 불러오기

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| **모델 · 설정 불러오기** (화면을 열 때도 자동) | `GET /api/models/?limit=200`, `GET /api/ft-presets/` | 학습한 모든 Base 모델(지금 분할 · 삭제 요청의 것이 위, 쓸 수 없는 것은 이유와 함께 회색)과 Fine-tuning 설정 목록. 다른 분할 · 삭제 요청의 모델을 고르면 두 ID 칸이 그 모델 값으로 바뀝니다 |
| Base 모델, Fine-tuning 설정, 시드, 실행 모드 + **실험 실행** | `POST /api/experiments/` (#9) → 1.5초마다 `GET /api/jobs/<id>` (#11) → 끝나면 `GET /api/experiments/<id>` (#10), `/history` (#14), `/metrics` (#13) | 진행 막대. Fine-tuning 설정을 골랐으면 이어서 Early · Late 에 `POST /api/unlearning {"method": "M2", "config": 설정}` (B3). 끝나면 아래 ③~⑤가 채워지고 ⑦ 여러 실험 비교에 이 실험이 더해집니다 |
| 실험 ID + **ID로 불러오기** | `GET /api/experiments/<id>` + `/history` + `/metrics` | 예전에 끝난 실험 결과를 다시 봅니다 |

입력값과 실행 모드:
- **Base 모델**을 "새로 학습 (B1 기본)"으로 두면 실험 앞에 Base 학습부터 합니다.
- **실행 모드 mock**: 빠른 확인용입니다. Base 학습을 1 에폭만 합니다.
- **실행 모드 research**: 정식 결과용이라 오래 걸립니다.

실험 안에서는 Early/Late/Reference 학습(각 200 Step), Step 0/40/100/160/200 체크포인트 저장, M1·M2·M3 실행, Prediction Gap·MIA 계산이 모두 실행됩니다.

### ③ 학습 이력 (Early / Late)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 지표 선택 (Loss, Forget/Retain/Test Accuracy, Prediction Gap) | (API 없음, 불러온 history로 다시 그림) | Step별 선 그래프가 바뀝니다 |
| 예측 기준 (결합 / CNN만) | (API 없음) | 같은 그래프를 다른 예측 기준으로 그립니다 |
| Early / Late 등 체크박스 | (API 없음) | 그래프에서 해당 학습 이력을 켜고 끕니다 |
| Step 슬라이더 / Step 버튼(0·40·100·160·200) / 그래프 클릭 | (API 없음) | 그 Step의 값을 표시합니다 |

### ④ Unlearning 결과 비교

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| Early / Late 체크박스, 방법(M0~M3) 체크박스 | (API 없음, metrics로 다시 그림) | Accuracy 막대, 비용-Gap 산점도, MIA ROC 곡선, 비교표, 클래스별 정확도 |
| 집합 선택 (Forget / Retain / Public Test) | (API 없음) | 산점도의 Gap 기준 집합을 바꿉니다 |
| 비용 선택 (실행 시간 / Gradient Update 수 / Checkpoint 용량) | (API 없음) | 산점도의 가로축을 바꿉니다 |
| 비교표의 행 클릭 | (API 없음) | 그 조건의 클래스별 정확도를 보여줍니다 |
| **비교표 CSV 저장** | (API 없음) | 비교표를 `<실험ID>_comparison.csv`로 내려받습니다 |

### ⑤ 개별 이미지 예측 변화

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 학습 이력(Early/Late), 방법(M1/M2/M3), 집합, 정렬 기준 + **불러오기** | `GET /api/experiments/<id>/samples?history=&method=&subset=&sort=` (#15) | 이미지별 Unlearning 전후 예측과 Reference와의 차이 표 (이미지는 `/api/samples/<id>/image`) |
| **이전** / **다음** | 같은 API, `offset`만 바꿔서 | 다음 페이지 이미지들 |

---

### ⑥ Fine-tuning 설정별 비교 (B3)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 실험 ID, 학습 시점, 저장한 설정(또는 직접 입력) + **M2 다시 실행** | `POST /api/unlearning {"method": "M2", "config": {...}}` → `GET /api/jobs/<id>` | 설정별 표와 Forget Gap · Test Accuracy 막대, ⑦ 비교도 다시 불러옴 |

### ⑦ 여러 실험 비교 (B0 ~ B3)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 실험 ID 여러 개(쉼표) + **비교 불러오기** | `GET /api/improvements/compare?experiment_ids=...` | B0~B3 정확도 · Gap · MIA 막대, 비교표(B1 대비 초록/빨강), 학습 시간 대비 성능 산점도 |

---

## 한 번에 따라 해 보기 (가장 짧은 흐름)

1. 터미널: `python data_pipeline/load_dataset.py` (처음 한 번) → `python backend/app.py`
2. `/` 화면: CIFAR-10 → 시드 21 → **분할 만들기** → S1 → 삭제 시드 21 → **삭제 요청 저장** → 삭제 요청 ID(`cifar10_seed21_S1`) 확인
3. `/improve` 화면: 같은 분할 ID · 삭제 요청 ID → B1 기본으로 **학습 시작** (→ B2 개선 예시로 한 번 더) → ③에서 Fine-tuning 설정 하나 **설정 저장**
4. `/experiments` 화면: 분할 ID, `cifar10_seed21_S1` → **모델 · 설정 불러오기** → Base 모델(B1), Fine-tuning 설정, mock → **실험 실행** → ③~⑤ 그래프와 표, ⑦ B0~B3 비교 확인 (B2 모델로 한 번 더 실행하면 ⑦에 나란히 나옵니다)
