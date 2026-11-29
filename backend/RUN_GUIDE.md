# 실행 방법

이 파일은 **실행 방법만** 다룹니다. API 하나하나의 요청·응답 모양은 [README.md](README.md)를 보세요.

1. 터미널에 무엇을 입력하면 무엇이 되는지
2. 화면 세 개(`/`, `/predictions`, `/experiments`)에서 어떤 버튼을 누르면 무엇이 실행되는지 (뒤에서 부르는 API 포함)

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
| http://127.0.0.1:5000/ | Step 1: 데이터 및 삭제 요청 |
| http://127.0.0.1:5000/predictions | Step 2: 개별 이미지 예측 (CNN / Memory Bank / M1) |
| http://127.0.0.1:5000/experiments | Step 3: 학습 이력과 Unlearning 결과 비교 |
| http://127.0.0.1:5000/api/docs | Swagger 문서. 모든 API를 화면 없이 직접 눌러 시험할 수 있습니다 |

**순서는 `/` → `/predictions` → `/experiments`** 입니다. 앞 화면에서 만든 ID(분할 ID, 삭제 요청 ID, 모델 ID)를 다음 화면에 넣어 씁니다.

---

## 2. 화면 `/` — 데이터 및 삭제 요청 (Step 1)

화면을 열면 바로 `GET /api/datasets/`(#1)를 불러와 데이터셋 목록을 채웁니다.

### ① 데이터셋 선택과 요약

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 데이터셋 선택 (CIFAR-10 / SVHN) | (API 없음) | 클래스 이름, 이미지 크기 등 기본 정보가 바뀝니다 |
| **요약 보기** | `GET /api/datasets/<id>/summary` (#2) | 공식 Train/Test 개수와 클래스별 개수 막대그래프. `data/raw`가 없으면 오류 메시지 |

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
| 삭제 시드, (S2면) 대상 클래스 + **삭제 요청 저장** | `POST /api/deletion-requests/` (#5) → `GET /api/deletion-requests/<id>` (#6) | 삭제 요청 ID(예: `cifar10_seed21_S1`), Base 9,500 / Episode 500 카드, 클래스별 Base/Episode 막대, 삭제 대상 이미지 목록 |
| 삭제 요청 ID 입력 + **ID로 불러오기** | `GET /api/deletion-requests/<id>` (#6) | 예전에 만든 삭제 요청을 다시 보여줍니다 |
| 클래스로 거르기 | (API 없음) | 삭제 대상 이미지를 클래스별로 거릅니다 |
| **더 보기** | 이미지마다 `GET /api/samples/<sample_id>/image` | 삭제 대상 이미지를 더 보여줍니다 |

주의할 점:
- 삭제 시드는 **분할 시드와 같아야** 합니다. 다르면 400 오류가 납니다.
- S2의 대상 클래스는 파이프라인 규칙상 **3번만** 됩니다.

👉 여기서 나온 **삭제 요청 ID**를 다음 화면에서 씁니다.

---

## 3. 화면 `/predictions` — 개별 이미지 예측 (Step 2)

### ① 모델과 Memory Bank

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 삭제 요청 ID + epochs + **M0 학습 시작** | `GET /api/deletion-requests/<id>`로 분할 ID 확인 → `POST /api/models/train` (#7) → 끝날 때까지 1.5초마다 `GET /api/jobs/<job_id>` (#11) → `GET /api/models/<id>` (#8) | 진행 막대가 차오르고, 끝나면 모델 ID(`model_...`), 정확도, Memory Bank 개수(Base 1,000 / Episode 500) 카드 |
| 모델 ID + **불러오기** | `GET /api/models/<id>` (#8) + `GET /api/deletion-requests/<id>` (#6) | 이미 학습한 모델을 다시 불러옵니다. 마지막에 쓴 모델 ID는 브라우저가 기억해 다음에 자동으로 불러옵니다 |

M0 학습은 **Base 9,500장으로 진짜 CNN을 학습**하므로 epochs 5면 몇 분 걸립니다. 빨리 확인만 하려면 epochs를 1로 하세요.

### ② 이미지 고르기

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| **Episode (삭제 대상)** / **Base (남는 데이터)** 탭 | 이미지마다 `GET /api/samples/<id>/image` | 해당 이미지들을 격자로 보여줍니다 |
| 격자의 **이미지 클릭** | `GET /api/predictions/<sample_id>?model_id=...` (#16) | 아래 ③, ④에 결과가 나옵니다 |
| sample_id 직접 입력 (예: `cifar10_test_000012`) + **예측 보기** | 같은 #16 | Memory Bank에 없는 Public Test 이미지도 볼 수 있습니다 |
| **더 보기** | 이미지 API | 이미지를 더 보여줍니다 |

### ③ 예측 결과 / ④ 최근접 이웃 5개

버튼은 없습니다. ②에서 이미지를 고르면 결과가 채워집니다.
- **③ 예측 결과**: CNN 예측, Memory Bank k-NN 예측, 결합 예측(0.8×CNN + 0.2×k-NN)의 클래스별 확률
- **④ 최근접 이웃**: Memory Bank에서 가장 비슷한 5장과 거리, base/episode 구분

### ⑤ M1 Memory Deletion (삭제 전후 비교)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| **M1 실행 (Episode 삭제)** | `POST /api/unlearning` `{model_id, method: "M1"}` (#12) → `GET /api/jobs/<id>` 반복 → `GET /api/models/<id>` | Memory Bank가 Base 1,000 / Episode 0으로 바뀝니다. 삭제 전후 정확도와 검증 결과(CNN 그대로인지 등)가 나옵니다. 이미지를 골라 둔 상태면 그 이미지의 **삭제 전 / 후** 예측을 바로 비교해 보여줍니다 |

M1은 모델마다 한 번만 할 수 있습니다. 실행 후에는 버튼이 꺼집니다.

👉 여기서 나온 **모델 ID**를 다음 화면에 넣으면 같은 Base 모델로 실험합니다. 넣지 않아도 됩니다.

---

## 4. 화면 `/experiments` — 학습 이력과 Unlearning 결과 비교 (Step 3)

### ① 실험 실행 / 불러오기

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 분할 ID, 삭제 요청 ID, (선택) 모델 ID, 시드, 실행 모드 + **실험 실행** | `POST /api/experiments/` (#9) → 1.5초마다 `GET /api/jobs/<id>` (#11) → 끝나면 `GET /api/experiments/<id>` (#10), `/history` (#14), `/metrics` (#13) | 진행 막대. 끝나면 아래 ②~④가 채워집니다. 실험 ID는 브라우저가 기억해 입력 칸 목록에 나옵니다 |
| 실험 ID + **ID로 불러오기** | `GET /api/experiments/<id>` + `/history` + `/metrics` | 예전에 끝난 실험 결과를 다시 봅니다 |

입력값과 실행 모드:
- **모델 ID**를 비우면 실험 앞에 Base 학습부터 합니다.
- **실행 모드 mock**: 빠른 확인용입니다. Base 학습을 1 에폭만 합니다.
- **실행 모드 research**: 정식 결과용이라 오래 걸립니다.

실험 안에서는 Early/Late/Reference 학습(각 200 Step), Step 0/40/100/160/200 체크포인트 저장, M1·M2·M3 실행, Prediction Gap·MIA 계산이 모두 실행됩니다.

### ② 학습 이력 (Early / Late)

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 지표 선택 (Loss, Forget/Retain/Test Accuracy, Prediction Gap) | (API 없음, 불러온 history로 다시 그림) | Step별 선 그래프가 바뀝니다 |
| 예측 기준 (결합 / CNN만) | (API 없음) | 같은 그래프를 다른 예측 기준으로 그립니다 |
| Early / Late 등 체크박스 | (API 없음) | 그래프에서 해당 학습 이력을 켜고 끕니다 |
| Step 슬라이더 / Step 버튼(0·40·100·160·200) / 그래프 클릭 | (API 없음) | 그 Step의 값을 표시합니다 |

### ③ Unlearning 결과 비교

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| Early / Late 체크박스, 방법(M0~M3) 체크박스 | (API 없음, metrics로 다시 그림) | Accuracy 막대, 비용-Gap 산점도, MIA ROC 곡선, 비교표, 클래스별 정확도 |
| 집합 선택 (Forget / Retain / Public Test) | (API 없음) | 산점도의 Gap 기준 집합을 바꿉니다 |
| 비용 선택 (실행 시간 / Gradient Update 수 / Checkpoint 용량) | (API 없음) | 산점도의 가로축을 바꿉니다 |
| 비교표의 행 클릭 | (API 없음) | 그 조건의 클래스별 정확도를 보여줍니다 |
| **비교표 CSV 저장** | (API 없음) | 비교표를 `<실험ID>_comparison.csv`로 내려받습니다 |

### ④ 개별 이미지 예측 변화

| 누르는 것 | 실행되는 것 | 결과 |
|---|---|---|
| 학습 이력(Early/Late), 방법(M1/M2/M3), 집합, 정렬 기준 + **불러오기** | `GET /api/experiments/<id>/samples?history=&method=&subset=&sort=` (#15) | 이미지별 Unlearning 전후 예측과 Reference와의 차이 표 (이미지는 `/api/samples/<id>/image`) |
| **이전** / **다음** | 같은 API, `offset`만 바꿔서 | 다음 페이지 이미지들 |

---

## 한 번에 따라 해 보기 (가장 짧은 흐름)

1. 터미널: `python data_pipeline/load_dataset.py` (처음 한 번) → `python backend/app.py`
2. `/` 화면: CIFAR-10 → 시드 21 → **분할 만들기** → S1 → 삭제 시드 21 → **삭제 요청 저장** → 삭제 요청 ID(`cifar10_seed21_S1`) 확인
3. `/predictions` 화면: `cifar10_seed21_S1`, epochs 1 → **M0 학습 시작** → Episode 탭에서 이미지 클릭 → **M1 실행** → 같은 이미지의 삭제 전후 비교
4. `/experiments` 화면: 분할 ID, `cifar10_seed21_S1`, 3에서 나온 모델 ID, mock → **실험 실행** → ②~④ 그래프와 표 확인

---

## GPU 에서 학습하기 (선택)

학습·예측 장치는 `backend/torch_device.py` 가 서버를 켤 때 한 번 고릅니다. 순서는 **NVIDIA GPU(cuda) → Apple Silicon GPU(mps) → CPU** 입니다. Base 학습, Early/Late/Reference, M1~M3, 평가, Step 4 개선 학습이 모두 같은 장치를 씁니다.

| 하는 일 | 명령 |
|---|---|
| NVIDIA GPU 용 PyTorch 설치 (CUDA 12.6 예시, Windows/Linux) | `python -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126` |
| GPU 가 보이는지 확인 | `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` → `True` 와 GPU 이름 |
| 서버 켜기 | `python backend/app.py` → 첫 줄에 `[torch_device] 학습·예측 장치: cuda (GPU 이름)` |
| GPU 가 있어도 CPU 로 | `TORCH_DEVICE=cpu python backend/app.py` (Windows PowerShell: `$env:TORCH_DEVICE="cpu"; python backend/app.py`) |

- Mac(M1 이상)은 기본 `pip install torch` 로 이미 `mps` 가 잡힙니다.
- Step 4 학습 결과의 `device` 값으로도 어느 장치에서 학습했는지 확인할 수 있습니다.
- GPU 에서도 같은 seed 면 같은 결과가 나오도록 cuDNN 자동 선택을 껐습니다. 다만 CPU 결과와 GPU 결과는 소수점 끝자리가 조금 다를 수 있습니다.
