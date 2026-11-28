# B STEP4 Colab 로컬 GPU 실행 안내

Project 6 설명서 12~13쪽, 팀 공통 개발 규격 v1.1 04.1~04.3 및 체크리스트 C04를 적용한다. 노트북 01 → 02 → 03 순서로 실행한다. 저장 결과와 모델은 Jupyter가 실행되는 컴퓨터에 생긴다.

| 모델 | Base | Fine-tuning |
| --- | --- | --- |
| B0 | 공개 CIFAR 튜토리얼 CNN을 128차원 특징 규격에 맞춰 학습 | 공개 Retain FT 절차를 v1.1 기본 설정에 맞춤 |
| B1 | 기본 CNN을 지정 Base에서 초기화부터 학습 | 50 Step, Adam, lr 0.0001 |
| B2 | 같은 기본 CNN의 Base 학습에 Adam weight decay 0.0001 추가 | B1과 동일 |
| B3 | B2와 같은 Base·Original·Memory Bank | 50 Step, 같은 Retain 배치, lr 0.00005 |

B0 공개 소스와 조정 내역은 [B0 출처 기록](docs/B0_SOURCE.md)에 있다. B1을 같은 GPU에서 새로 학습해 시간을 비교한다. 모델마다 지정된 Base 9,500장, 5 Epoch, batch 50, Adam lr 0.001을 사용한다. B2의 weight decay는 Base에만 적용한다. Original과 Reference는 각 모델의 Base에서 같은 추가 학습 규칙으로 시작한다.

## 로컬 GPU 컴퓨터 준비

1. 작업 폴더를 만든다. 아래는 Windows의 `C:\Project6_STEP4` 예시다. Linux라면 해당 PC의 절대 경로를 쓰고 노트북의 PROJECT도 변경한다.
2. `B_STEP4_Source.zip`과 이전에 보존한 `B_STEP2_Artifacts.zip`을 작업 폴더에 내려받는다. STEP4 ZIP을 풀어 `B_Step4` 폴더를 만든다. STEP2 ZIP은 노트북 01이 확인하고 푼다. 이미 STEP2가 풀려 있으면 기존 STEP2 디렉터리를 지정해도 된다.
3. NVIDIA 드라이버와 Python을 확인한다. PowerShell에서 `nvidia-smi`로 RTX 5070 Ti가 실제 인식되는지 확인한다. CUDA PyTorch는 RTX 50 계열을 지원하는 빌드를 설치한다. 다음 명령은 Python 3.12와 CUDA 12.8 지원 휠을 사용하는 예시다. 이미 GPU에서 정상 동작하는 PyTorch가 있다면 그 환경을 그대로 사용한다. [PyTorch 설치](https://pytorch.org/get-started/locally/), [버전별 PyTorch 설치](https://pytorch.org/get-started/previous-versions/).

```powershell
Set-Location -LiteralPath 'C:\Project6_STEP4'
nvidia-smi
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r .\B_Step4\requirements-B.txt notebook
.\.venv\Scripts\python.exe -m notebook --ServerApp.ip=127.0.0.1 --ServerApp.port=8888 --ServerApp.port_retries=0 --ServerApp.allow_origin=https://colab.research.google.com --ServerApp.allow_credentials=True
```

4. PowerShell 창을 열어 둔다. 출력 중 `http://127.0.0.1:8888/?token=...` 형태의 접속 URL을 사용한다. 경로에 `/tree`가 있으면 서버 기본 주소와 토큰 형식으로 입력한다.
5. Colab에서 노트북을 열고 우측 상단 **연결 → 로컬 런타임에 연결**을 누른다. PowerShell의 URL을 입력한다. 노트북을 바꿀 때도 같은 로컬 런타임에 연결한다. 브라우저와 GPU PC가 서로 다르면 GPU PC의 서버에 SSH 포트 포워딩으로 연결한다. Colab 공식 문서의 다른 컴퓨터 연결 절차를 따른다. [Colab 로컬 런타임](https://research.google.com/colaboratory/local-runtimes.html).

```text
C:\Project6_STEP4\
  B_Step4\                STEP4 소스 ZIP을 풀어 생성
  B_STEP2_Artifacts.zip    기존 인계 ZIP
  B_Step2\                노트북 01에서 준비
  raw\                    공식 이미지 파일 위치
  step4_results\          실행 후 생성되는 결과
```

로컬 GPU 컴퓨터에 파일이 있어야 한다. Colab의 호스팅 런타임, `/content/drive` 및 `drive.mount()`를 전제로 하지 않는다. 공식 원본과 체크포인트·예측 저장 공간을 확보한다. 실행 중 파일을 옮기면 입력 경로가 달라지므로 결과를 모으는 작업은 실행이 끝난 뒤에 한다.

## 노트북 01 · 로컬 GPU와 입력 확인

1. **로컬 경로 지정 셀**의 PROJECT를 실제 작업 폴더로 변경한다. 이미 압축을 푼 STEP2 자료가 있다면 STEP2는 `artifacts/prepared`와 `artifacts/runs`를 포함한 상위 폴더로 지정한다. RAW에는 CIFAR-10의 `cifar-10-batches-py` 폴더와 SVHN의 `train_32x32.mat`, `test_32x32.mat`가 위치한다.
2. **GPU 확인 셀**에서 GPU 이름과 `CUDA 합성곱 순전파·역전파 PASS`를 확인한다. 실패하면 출력된 Python 경로가 Jupyter를 시작한 가상환경인지, CUDA PyTorch 휠과 드라이버가 맞는지 확인한다.
3. **STEP2 준비 셀**을 실행한다. 압축을 풀 때에는 기존 ZIP의 해시를 먼저 확인한다. 이미 STEP2 폴더를 준비했다면 파일을 재사용한다.
4. **공식 이미지·입력 검증 셀**을 실행한다. 공식 이미지가 있으면 `DOWNLOAD_OFFICIAL_RAW = False`로 두고, 없으면 True로 공식 파일을 받는다. 출력의 `필수 입력 검증 PASS 8`과 `step4_results/input_check.json`을 확인한다. 누락된 파일을 출력하면 경로 또는 기존 STEP2 입력을 확인한 후 해당 셀을 다시 실행한다.

## 노트북 02 · Validation 비교와 설정 기록

1. **경로 확인 셀**의 PROJECT, STEP2, RAW, RESULTS를 노트북 01과 맞춘다.
2. **Base 학습과 FT 비교 셀**을 실행한다. 첫 조건인 CIFAR-10 / seed 21 / S1에서 B1과 B2를 직접 학습해 Base Validation 정확도와 CE를 비교한다. B2의 Early/Late와 대응 Reference에서 B2/B3의 FT를 비교한다. 두 FT는 동일 Original, 동일 Retain 배치, 동일 업데이트 횟수를 사용한다. Validation 예측으로 Accuracy와 Gap을 계산한다.
3. **설정 확인 셀**에서 두 Base의 Validation 지표와 FT 선호 설정을 확인한다. FT 선호는 각 이력에서 기본 FT보다 Accuracy가 떨어지지 않는 조건을 우선하고 평균 Gap으로 평가한다. 변경안의 결과가 낮아도 그대로 기록한다. B0~B3 정식 비교에는 미리 정한 B2와 B3 변경안이 들어간다.
4. 결과 폴더의 `validation/locked_settings.json`과 `validation/ft_validation.json`을 확인한다. 정식 평가에 앞서 이 설정과 근거를 고정한다. Public Test나 Holdout 결과를 기준으로 재선택하지 않는다.

## 노트북 03 · 정식 실행과 결과 검증

1. **경로·고정 설정 확인 셀**의 경로를 앞선 두 노트북과 맞춘다. 출력된 Validation 설정을 확인한다.
2. **첫 정식 조건 셀**로 CIFAR-10 / seed 21 / S1에서 B0~B3의 Early/Late를 확인한다. B0, B1, B2는 각각 학습과 대응 Reference를 수행하고 B3는 B2의 같은 Original에서 분기한다. 이 셀부터 Public Test와 MIA를 기록한다.
3. **정식 8조건 셀**을 실행한다. CIFAR-10/SVHN × seed 21/42 × S1/S2의 8개 프로필이며 각각 Early/Late를 포함한다. 완료 작업은 해시 확인 후 재사용한다. 중간에 끊겼다면 같은 작업 폴더·입력·환경으로 연결해 실패한 셀부터 실행한다. 셀 변수가 사라졌다면 1번 셀과 실행 함수가 포함된 2번 셀부터 실행한다. 코드나 설정을 바꾼 경우 새 RESULTS 폴더를 사용한다.
4. **결과 검증 셀**을 실행한다. 8개 프로필과 네 변형의 평가·계보 확인에 성공하면 `report/step4_comparison_summary.json`가 생긴다. 공통 Reference와 각 FT 설정을 적용한 대응 Reference는 별도 표다.
5. **결과 읽기 셀**에서 평균과 검증 상태를 확인한다. `b_variant_deltas.csv`의 B1→B2 열로 CNN 학습 설정의 변화, B2→B3 열로 FT 변화의 효과를 해석한다. Accuracy는 높을수록, Gap은 낮을수록 대응 Reference에 가깝다. MIA는 공격의 판별력을 나타내며 AUC 0.5에 가까운 정도를 함께 살핀다. 비용 비교는 Base 학습 시간과 FT 호출 시간·업데이트 수를 구분한다. B3가 공유한 B2 Base 시간을 별도의 학습으로 더하지 않는다.

## 저장할 STEP4 자료

- `base/`의 체크포인트, 설정, 환경, Base 학습·Validation 이력 및 Memory Bank
- `validation/`의 Validation 비교·선택 근거
- `formal/`의 Early/Late Original·Reference와 FT 체크포인트, 노출·학습 이력, 예측 확률, 지표, 비용, 검증 기록
- `report/`의 두 Reference 정책 비교표, B1→B2/B2→B3 변화, 이력별 평균과 비교 검증 기록

B는 조건별 Accuracy·Gap·MIA·비용의 개선과 악화를 기록해 A와 분석한다. C는 공개 기준선과 학생 모델의 구분 및 결과 등록을 확인하고, C·D는 웹 학습 실행과 실제 비교 화면을 검증한다. 해당 통합 증거와 팀 기여 기록은 C04의 S4-08~10에서 별도로 확인한다.
