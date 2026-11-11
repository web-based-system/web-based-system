# B 담당 Step 1 실행·증거 안내

최초 작성: 2026-11-09, main 연결 갱신: 2026-11-11(한국 시간). 전달된 실험 파일과 저장된 노트북 출력을 검토한 기록이다. 이 문서를 작성하면서 재학습하거나 모델을 다시 평가하지 않았다.

## 1. 현재 확인 범위

| 항목 | 확인한 내용 | 남은 일 |
|---|---|---|
| S1-01 공개 예제 실행 | CNN 학습·평가 출력, 공개 Unlearning 실행·평가 출력, 결과 CSV, 모델 파일 존재와 무결성 확인 | 현재 작업본의 증거 감사 19개 PASS; 팀 연구 실험과 별도 관리 |
| S1-02 공개 코드 출처 | Starting Kit commit·원본·라이선스·수정 내역 확인, CNN 출처와 현재 라이선스 확인 | 새 고정 비교 버전 대조 완료; 최초 사용 commit과 C 담당 공동 확인은 남음 |
| S1-10 공통 형식 검증 | 로컬 mock fixture 검증은 별도 검증 스크립트와 최신 보고서로 확인 | 실제 팀 `contracts/` 및 A·C·D 모듈과의 공동 검증 |

팀 저장소 `https://github.com/web-based-system/web-based-system`는 2026-11-09 연결 GitHub API 조회에서도 404였다. 저장소가 없다고 확정한 것이 아니며, 현재 계정의 접근 권한 또는 주소를 확인해야 한다. 이후 사용자 제공 로컬 체크아웃을 확보했고, 2026-11-11 갱신된 main 769292d의 backend_api를 기준으로 연결 검증을 다시 구성했다. 연결 결과와 미완료 차이는 BACKEND_CONTRACT_ALIGNMENT.md에 기록한다. 팀 공동 검증은 아직 완료가 아니다.

이전 대화에 언급된 29개 테스트의 코드·출력은 이번 인계 ZIP에 없다. 새 로컬 검증 결과와 이전 대화의 통과 주장을 구분한다.

## 2. 자료 위치와 구분

아래 경로는 저장소 루트를 기준으로 한다. 인계 원본은 artifacts/b_step1_public_baseline/에 있다. 기존 B 브랜치에서 추적하던 증거 파일은 보존한다. 새 대용량 산출물은 ignore 규칙에 따라 별도로 관리한다.

| 경로 | 용도 |
|---|---|
| `artifacts/b_step1_public_baseline/notebooks/B_step1_cnn.ipynb` | 실행 출력이 저장된 CNN 노트북 |
| `artifacts/b_step1_public_baseline/notebooks/B_step1_unlearning.ipynb` | 실행 출력이 저장된 Starting Kit 수정 노트북 |
| `artifacts/b_step1_public_baseline/evidence/cifar_net.pt` | 공개 CNN 튜토리얼 실행의 결과 가중치 |
| `artifacts/b_step1_public_baseline/evidence/project6_B_step1(1).zip` | Starting Kit 원본·라이선스·환경·CSV·fine-tuning 가중치 묶음 |
| `artifacts/b_step1_public_baseline/evidence/public_baseline_metrics.csv` | 원본 ZIP의 `metrics.csv`를 내용 변경 없이 추출한 공개 예제 결과 |
| `artifacts/b_step1_public_baseline/evidence/unlearning_environment.json` | 원본 ZIP의 `environment.json`과 동일한 실행 환경 기록 |
| `artifacts/b_step1_public_baseline/SHA256SUMS.txt` | 인계 원본 9개 파일의 SHA-256 목록 |
| `fixtures/` | 연결 개발과 형식 검증을 위한 mock 예제; 실측 모델 출력이 아님 |

공개 예제 결과, 팀 연구 결과, mock 예제는 서로 다른 자료다. 공개 예제의 CSV는 팀 연구용 지표 CSV로 이름만 바꿔 사용하지 않는다. 공개 가중치를 팀 지정 분할에서 학습한 Base 또는 Reference로 표시하지 않는다.

## 3. CNN 공개 예제의 저장된 실행 결과

노트북: [B_step1_cnn.ipynb](../../artifacts/b_step1_public_baseline/notebooks/B_step1_cnn.ipynb). 셀 번호는 JSON `cells` 배열의 **0부터 시작하는 인덱스**다.

| 항목 | 저장된 근거 |
|---|---|
| 실행 환경 | cell 2: Python 3.13.18, PyTorch 2.11.0+cpu, TorchVision 0.26.0+cpu |
| 시드 | cell 2: `torch.manual_seed(42)` |
| 데이터 | cell 9: CIFAR-10 Train 50,000 / 공식 Test 10,000 |
| 전처리·배치 | cell 6: 입력을 float32로 변환하고 채널별 평균·표준편차 0.5로 정규화, batch size 4 |
| 모델 | cell 11: Conv2d 2개와 Linear 3개로 구성된 튜토리얼 CNN |
| 학습 | cell 13·15: SGD, lr 0.001, momentum 0.9, 2 epoch; `Finished Training` 출력 있음 |
| 모델 저장 | cell 17: `cifar_net.pt` |
| 정확도 | cell 30: **54.07% (5,407/10,000)** |

cell 27의 54%는 정수 나눗셈으로 표시한 값이다. 정확한 결과 정리에는 cell 30의 54.07%를 사용한다. 노트북 metadata의 Python 3.12.3은 저장된 실행 출력과 다르므로 실행 환경 값으로 쓰지 않는다. 후반 GPU 안내 cell 32에는 실행 출력이 없다.

재실행 절차:

1. 노트북을 별도 Colab CPU 세션에서 연다.
2. 처음부터 `5. Test the network on the test data`의 평가·다운로드 셀까지 순서대로 실행한다.
3. 데이터 개수, 환경, 정확도, 새로 저장된 가중치의 SHA-256을 새로운 실행 기록으로 보관한다.
4. 현재 라이브러리와 기존 실행 환경이 다르면 차이를 기록한다. 시드가 같다는 이유만으로 기존 정확도와 완전히 같다고 보장하지 않는다.

## 4. Starting Kit 공개 Unlearning 예제

노트북: [B_step1_unlearning.ipynb](../../artifacts/b_step1_public_baseline/notebooks/B_step1_unlearning.ipynb).

| 항목 | 저장된 근거 |
|---|---|
| 실행 환경 | cell 1 및 환경 JSON: Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130, numpy 2.4.6, sklearn 1.6.1, Tesla T4 |
| 시드 | cell 1·2: Python/NumPy/PyTorch 42, 분할용 torch Generator 42 |
| 분할 | cell 9: Train 50,000 / Retain 45,000 / Forget 5,000 / Validation 5,000 / Test 5,000 |
| 기반 모델 | cell 6: 공개 CIFAR-10 ResNet18 가중치 다운로드·로딩 |
| Unlearning | cell 14: Retain만으로 5 epoch fine-tuning; SGD lr 0.1, momentum 0.9, weight decay 5e-4; cosine scheduler |
| 시간 | cell 15 및 CSV: 68.58091023700035초 |
| 결과 저장 | cell 37·38: CSV, fine-tuned state_dict, ZIP 저장 |

공식 CIFAR-10 테스트 10,000장을 Validation과 Test 각 5,000장으로 나눈다. Forget 인덱스는 공개 Starting Kit 파일을 내려받아 사용한다. 이는 팀 연구용 데이터 분할의 실행 증거가 아니다.

| 모델 | Test 정확도 | MIA 공격 정확도 | Unlearning 시간(초) |
|---|---:|---:|---:|
| Original | 88.34% | 57.78% | 기록 없음 |
| Fine-tuned | 83.50% | 51.58% | 68.58091 |
| Public retrained | 87.96% | 49.92% | 기록 없음 |

MIA는 cell 22의 `simple_mia`가 계산한 **공격 분류 정확도**다. 개별 샘플 loss를 LogisticRegression에 넣고 StratifiedShuffleSplit 10회로 평가하며 `scoring="accuracy"`를 사용한다. 팀 연구의 loss 기반 ROC-AUC와 구분해야 한다. Original과 Public retrained의 시간 빈칸은 0초가 아니라 기록 없음이다.

재실행 절차:

1. CNN과 분리된 새 Colab GPU 세션에서 노트북을 연다.
2. 처음부터 환경 기록, 데이터·가중치 다운로드, fine-tuning, MIA, 공개 재학습 모델 비교, 내보내기까지 순서대로 실행한다.
3. `environment.json`, `metrics.csv`, `unlearned_resnet18.pth`와 실행 출력이 저장된 노트북을 함께 보관한다.
4. 이전 파일을 덮어쓰지 않는 새 실행 폴더에 보관하고 SHA-256을 기록한다.

**부분 재실행 주의:** cell 31이 `weights_pretrained`를 공개 retain 재학습 가중치로 재할당한다. 그 후 cell 15만 다시 실행하면 최초 공개 모델에서 fine-tuning을 시작하지 않는다. 새 세션에서 전체 실행하거나, 최초 가중치 로딩 상태를 명확하게 복원해야 한다.

현재 원본 노트북은 Colab 경로 `/content/project6_B_step1`과 `google.colab.files`를 사용한다. Windows에서 그대로 실행되는 일반 Python 스크립트가 아니다. 이 문서는 원본을 수정하지 않았다.

## 5. 무결성 확인과 범위

2026-11-09 ZIP을 직접 읽어 `SHA256SUMS.txt`의 9개 항목을 모두 비교했고 전부 일치했다. 외부 CSV·환경 JSON도 내부 ZIP의 같은 자료와 바이트 단위로 일치했다. 이는 전달 파일의 일관성 검증이며 모델 재실행 검증은 아니다.

내부 ZIP의 fine-tuning 결과:

- 파일: `unlearned_resnet18.pth`
- 크기: 44,807,179 bytes
- SHA-256: `33dddc4c7f7f82e2324878d7aca938363fab2a9f45d569cdc17c81933d50520a`

공개 원본 가중치, 공개 retain 재학습 가중치, `forget_idx.npy`는 내부 ZIP에 포함되지 않았다. 다운로드 URL과 원래 학습 데이터에 관한 설명은 [PUBLIC_CODE_SOURCES.md](PUBLIC_CODE_SOURCES.md)를 따른다. 대용량 모델은 팀 저장 정책에 맞는 별도 위치와 해시를 기록한 뒤 연결한다.

## 6. Step 1 완료 판단

- S1-01: 저장된 공개 예제 실행 증거와 정리 문서가 있다. 이번 작업에서 새 학습을 수행한 것으로 기록하지 않는다.
- S1-02: Starting Kit 출처는 확인했다. CNN 최초 사용 버전과 C 담당 공동 확인은 남아 있다.
- S1-10: 로컬 mock 검증의 통과 여부는 최신 검증 보고서를 따른다. 실제 계약과 A·B·C·D 모듈 연결을 검증하기 전에는 팀 전체 PASS로 올리지 않는다.
- S1-03~09, Step 2의 실제 팀 CNN·Memory Bank, Step 3의 연구 실험, GitHub 반영은 이 공개 예제 증거만으로 완료되지 않는다.
