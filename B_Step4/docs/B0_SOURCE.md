# STEP4 공개 기준선 B0 출처

B0는 PyTorch 공식 CIFAR-10 튜토리얼의 소형 CNN과 NeurIPS 2023 Starting Kit의 Retain Fine-tuning 절차를 팀 공통 개발 규격 v1.1에 맞춰 조정한 공개 기준선이다. CIFAR-10과 SVHN 모두 프로젝트의 지정 분할에서 무작위 초기화한 모델을 학습한다. [Project 6에 나열된 PyTorch 튜토리얼](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)과 [NeurIPS Starting Kit](https://github.com/unlearning-challenge/starting-kit).

| 구분 | 원본에서 확인한 설정 | B0 적용 범위 |
| --- | --- | --- |
| CNN | 3×32×32 입력, 5×5 Conv 3→6→16, 각 Conv 뒤 ReLU·MaxPool, FC 400→120→84→10 | 마지막 분류층 직전 폭 84→128로 변경해 128차원 Memory Bank 특징 지원. 출력 클래스 10개 유지 |
| Base 학습 | CIFAR-10 튜토리얼의 학습 데이터, 2 epoch, batch 4, SGD lr 0.001·momentum 0.9 | 프로젝트 Base 9,500장, 5 epoch, batch 50, Adam lr 0.001, Cross-Entropy |
| 추가 학습 | 튜토리얼의 범위 밖 | 공통 Early/Late 및 대응 Reference 배치 일정, Adam lr 0.0003, 200 Step |
| Retain FT | Starting Kit의 유지 데이터 전용 추가 학습, 5 epoch, SGD lr 0.1·momentum 0.9·weight decay 0.0005와 cosine schedule | 유지 데이터 전용 절차를 사용하고, 프로젝트의 기본 FT인 50 Step·batch 50·새 Adam·lr 0.0001 적용 |

CNN의 고정 참조는 PyTorch Tutorials 커밋 `d7a5681d8321a86b263e55d51b2620617eb49441`의 `beginner_source/blitz/cifar10_tutorial.py`다. 모델 구조는 115~131행, Base 학습 예시는 142~152행을 참고했다. 해당 리비전의 라이선스는 BSD 3-Clause이며 저작권 표시는 Copyright (c) 2017-2022, Pytorch contributors이다. [고정 소스](https://raw.githubusercontent.com/pytorch/tutorials/d7a5681d8321a86b263e55d51b2620617eb49441/beginner_source/blitz/cifar10_tutorial.py), [고정 라이선스](https://raw.githubusercontent.com/pytorch/tutorials/d7a5681d8321a86b263e55d51b2620617eb49441/LICENSE), [커밋 기록](https://github.com/pytorch/tutorials/commit/d7a5681d8321a86b263e55d51b2620617eb49441).

Retain FT의 고정 참조는 Starting Kit 커밋 `901e784c4243eee541a5748a075d132c1724f5ed`의 `unlearning-CIFAR10.ipynb`에 있는 `unlearning` 함수다. 라이선스는 Apache 2.0이다. 모델과 유지 데이터 배치를 받아 Cross-Entropy로 추가 학습하는 절차를 공통 STEP4 파이프라인에 연결했다. [고정 원본 노트북](https://github.com/unlearning-challenge/starting-kit/blob/901e784c4243eee541a5748a075d132c1724f5ed/unlearning-CIFAR10.ipynb), [고정 Starting Kit 라이선스](https://raw.githubusercontent.com/unlearning-challenge/starting-kit/901e784c4243eee541a5748a075d132c1724f5ed/LICENSE).

각 B0 Base에서 학습한 특징 추출기로 128차원 Memory Bank를 만들고, 해당 모델군의 Original·Reference 및 FT 비교에서 특징 추출기를 고정한다. 대응 FT Reference에는 Original과 같은 FT 설정과 배치를 사용한다.

STEP1에서 확보한 Starting Kit 결과는 공개 ResNet-18 가중치와 Starting Kit 고유 분할로 실행한 별도 재현 기록이다. STEP4 B0 비교에서는 프로젝트 분할과 체크포인트를 사용한다.

로컬 STEP1 보존 자료의 확인용 SHA-256은 아래와 같다. 해시는 당시 보존본 바이트를 기준으로 한다.

| 보존 파일 | SHA-256 |
| --- | --- |
| 튜토리얼 라이선스 `UPSTREAM_LICENSE.txt` | `5703fcbe2d5dfcc48d486d26e4b9d2e48255c24602e1bd0270b60b8978116f86` |
| Starting Kit 라이선스 `UPSTREAM_LICENSE.txt` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| STEP1 실행본 `starting_kit.ipynb` | `68e87a9e68504370bc4455761dc9215794dfd44b056211fc009c8f3e8195ab4f` |
