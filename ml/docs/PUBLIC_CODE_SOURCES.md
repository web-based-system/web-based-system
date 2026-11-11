# 공개 코드·가중치 출처 명세

확인일: 2026-11-09(한국 시간). 원본 인계 ZIP과 저장된 노트북을 읽어 확인했다. 원본 노트북과 `START_HERE.md`는 변경하지 않았다. 본 문서의 `cell`은 노트북 JSON `cells` 배열의 0-based 인덱스다.

## 1. NeurIPS 2023 Machine Unlearning Challenge Starting Kit

| 항목 | 값·근거 |
|---|---|
| 프로젝트 | Starting kit for the NeurIPS 2023 Machine Unlearning Challenge |
| 저장소 | <https://github.com/unlearning-challenge/starting-kit> |
| 사용 commit | `901e784c4243eee541a5748a075d132c1724f5ed` |
| 고정 원본 | <https://github.com/unlearning-challenge/starting-kit/blob/901e784c4243eee541a5748a075d132c1724f5ed/unlearning-CIFAR10.ipynb> |
| 원본 보관 | `evidence/project6_B_step1(1).zip` 내부 `upstream/unlearning-CIFAR10.ipynb`, `upstream/README.md`, `upstream/LICENSE` |
| 수정본 | [notebooks/B_step1_unlearning.ipynb](../../artifacts/b_step1_public_baseline/notebooks/B_step1_unlearning.ipynb) |
| 라이선스 | Apache License 2.0; ZIP 내부 LICENSE 원문 확인 |
| commit 확인 | 환경 JSON, 수정본 cell 1, 내부 ZIP `upstream/.git/refs/heads/main`이 모두 같은 commit |

프로젝트 출처 표기 예: “NeurIPS 2023 Machine Unlearning Challenge Starting Kit, `unlearning-challenge/starting-kit`, commit `901e784c4243eee541a5748a075d132c1724f5ed`, Apache-2.0. CIFAR-10 예제를 수정하여 사용.” 저장소 README의 제목을 바탕으로 한 표기이며, 확인되지 않은 논문 저자·DOI를 덧붙이지 않았다.

### 원본 대비 수정 내역

내부 원본의 35개 셀과 수정본의 39개 셀 전체 `source`를 비교했다. 실행 출력·노트북 metadata는 이 소스 비교에서 제외했다.

| 수정본 위치 | 확인된 변경 |
|---|---|
| cell 1 추가 | 원본 저장소 clone·고정 commit checkout, Python/NumPy/PyTorch 시드 42 설정, 환경 버전·GPU 기록 및 `environment.json` 저장 |
| cell 9 추가 | Train/Retain/Forget/Validation/Test 데이터 개수 출력 |
| cell 15 변경; 원본 cell 12 | `unlearning(..., test_loader)` 호출을 `val_loader`로 변경; `time.perf_counter()` 실행 시간 측정 추가 |
| cell 37 추가 | 세 모델의 Test 정확도·MIA 공격 정확도·fine-tuning 시간을 CSV로 저장; fine-tuned `state_dict` 저장 |
| cell 38 추가 | 결과 폴더를 ZIP으로 묶고 Colab 다운로드 호출 |
| 기타 | 빈 셀 조정. 위 호출 변경 외 기존 비어 있지 않은 원본 source 셀은 동일 |

fine-tuning 알고리즘과 MIA 함수 자체는 원본 source와 같다. 이 fine-tuning 함수는 Retain 데이터만 사용하고 Forget·Validation 인자는 학습 계산에 사용하지 않는다. 호출 인자를 `val_loader`로 바꾼 사실만으로 새 검증 기반 학습 기능이 생긴 것은 아니다. 추가한 전역 시드 설정은 실행 조건 변경에 해당한다.

원본 보존 파일의 SHA-256:

- `upstream/unlearning-CIFAR10.ipynb`: `fb35f896ef365dc37e9ed4c9e222d1e67a8b75de6bceaf6ea5dc40a9f5ca6f23`
- `upstream/LICENSE`: `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`

배포할 때 코드 출처와 해당 LICENSE를 함께 유지한다. 코드의 Apache-2.0 표기를 외부 데이터·가중치의 별도 라이선스 확인 대신 사용하지 않는다.

## 2. PyTorch CIFAR-10 CNN 튜토리얼

| 항목 | 값·상태 |
|---|---|
| 제목 | Training a Classifier |
| 튜토리얼 | <https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html> |
| 원본 저장소 | <https://github.com/pytorch/tutorials> |
| 원본 소스 경로 | `beginner_source/blitz/cifar10_tutorial.py` |
| 수정본 | [notebooks/B_step1_cnn.ipynb](../../artifacts/b_step1_public_baseline/notebooks/B_step1_cnn.ipynb) |
| 라이선스 | 공식 저장소 `LICENSE`의 BSD 3-Clause를 2026-11-09 GitHub 연결 API로 확인 |
| 라이선스 주소 | <https://github.com/pytorch/tutorials/blob/main/LICENSE> |
| 확인한 LICENSE content blob SHA | `338dffbfe74250782ba30466dc9f6a7aed0f3187` |
| **최초 사용한 원본 commit** | **미확인** |

위 LICENSE blob SHA는 라이선스 파일의 Git blob 식별자다. 튜토리얼을 처음 내려받았던 commit도, 실행에 사용한 튜토리얼 코드의 버전도 아니다. 현재 LICENSE 확인만으로 최초 사용 버전 기록이 보완되었다고 판단하지 않는다.

수정본에서 확인할 수 있는 기록·내보내기 셀:

- cell 2: 환경 버전 출력과 `torch.manual_seed(42)`.
- cell 9: Train/Test 데이터 개수 출력.
- cell 30: 정확한 Test 정확도·정답 개수 출력과 Colab 파일 다운로드.

인계 문서는 위 셀을 추가했다고 기록한다. 당시 원본 노트북·commit이 포함되지 않았으므로, CNN에 대해서는 Starting Kit과 같은 전체 원본 대비 코드 차이를 검증하지 못했다. 나머지 코드가 당시 원본과 완전히 동일하다고 단정하지 않는다.

출처 표기 예: “PyTorch Tutorials, ‘Training a Classifier’, `pytorch/tutorials`, BSD-3-Clause. 사용 당시 원본 commit 미기록; 실행 출력이 포함된 수정 노트북을 증거로 보존.”

남은 작업은 당시 다운로드 경로·버전 기록을 찾아 commit을 확인하는 것이다. 확인할 수 없다면 과거 버전 미확인 상태를 유지하고, 이후 사용할 새 commit을 별도로 고정해 수정본과 대조한다. 새 commit을 과거 사용 commit으로 소급 기록하지 않는다.

## 3. 데이터와 모델 가중치 출처

원본 자료 경로는 저장소의 `artifacts/b_step1_public_baseline/` 기준이다.

| 항목 | 생성·학습 출처 | 위치·다운로드 URL | 현재 보존 상태 |
|---|---|---|---|
| CIFAR-10 | 노트북에서 `torchvision.datasets.CIFAR10`으로 로드; CNN은 공식 Train 50,000과 Test 10,000 사용 | 노트북의 CIFAR10 생성 셀 | 이미지 데이터 자체는 인계 ZIP에 없음 |
| CNN 결과 `cifar_net.pt` | 제공 CNN 노트북에서 공식 Train 50,000장으로 2 epoch 학습한 결과로 기록 | `evidence/cifar_net.pt` | 포함, 인계 SHA-256 일치 |
| 공개 원본 ResNet18 | Starting Kit 설명상 CIFAR-10 학습 모델 | <https://storage.googleapis.com/unlearning-challenge/weights_resnet18_cifar10.pth> | 다운로드 원본은 ZIP에 없음; URL은 수정본 cell 6 확인 |
| 공개 Forget 인덱스 | Starting Kit가 제공하는 Train의 Forget 5,000장 분할 | <https://storage.googleapis.com/unlearning-challenge/forget_idx.npy> | ZIP에 없음; URL은 수정본 cell 4 확인 |
| 공개 Retain 재학습 ResNet18 | Starting Kit 설명상 Forget을 제외한 Retain만으로 학습한 비교 모델 | <https://storage.googleapis.com/unlearning-challenge/retrain_weights_resnet18_cifar10.pth> | 다운로드 원본은 ZIP에 없음; URL은 수정본 cell 31 확인 |
| Fine-tuned ResNet18 | 공개 원본 ResNet18에서 Retain 45,000장으로 5 epoch fine-tuning | `evidence/project6_B_step1(1).zip` 내부 `unlearned_resnet18.pth` | 포함, SHA-256 아래 기록 |

공개 가중치의 학습 데이터 설명은 제공된 원본 Starting Kit의 설명을 근거로 한다. 이번 감사에서 가중치를 재학습하거나 학습 데이터 계보를 독립적으로 검증하지 않았다. 외부 다운로드 파일의 현재 응답·바이트·별도 라이선스도 이번 로컬 증거 감사로 확정하지 않는다. 다음 재현 실행에서는 다운로드 원본 3개의 해시와 관련 사용 조건을 함께 보관한다.

| 보존 가중치 | SHA-256 |
|---|---|
| `evidence/cifar_net.pt` | `073f0753eb99e1fb49f05aa5500285d9ef2642395a4176fd97e378a809edd0ae` |
| 내부 `unlearned_resnet18.pth` | `33dddc4c7f7f82e2324878d7aca938363fab2a9f45d569cdc17c81933d50520a` |

## 4. 결과 인용과 연구 지표 구분

공개 예제의 원본 `metrics.csv`와 추출한 `public_baseline_metrics.csv`는 바이트 단위로 동일하다. 여기의 `mia_attack_accuracy`는 loss 기반 공격 분류기의 **교차 검증 정확도**다. 팀 연구에서 요구하는 ROC-AUC로 인용하거나 해당 열에 복사하지 않는다.

`Original`, `Fine-tuned`, `Public retrained`는 이 공개 예제의 세 비교 모델이다. 팀 지정 분할에서 새로 만드는 Base·Reference 모델의 완료 여부와 구분한다. `fixtures/`에 있는 `run_mode: "mock"` 예제는 계약 검증용이며 이 문서의 실측 결과가 아니다.

## 5. 팀 공동 확인 목록

1. C 담당과 출처 명세 및 원본 LICENSE 보관 경로를 확인한다.
2. CNN 최초 버전 미기록 문제를 위 원칙에 따라 처리한다.
3. 팀 저장소 주소·접근 권한과 실제 폴더 규칙을 확인한다. 2026-11-09 연결 API 조회는 404였으며 업로드를 수행하지 않았다.
4. 실제 `contracts/`, A의 샘플 ID, C의 검증기, D 화면 입력과 B fixture를 대조한다. PDF 기반 로컬 mock 검증만으로 팀 통합 완료를 표시하지 않는다.
5. 공개 Baseline 파일과 향후 팀 연구 산출물·대용량 가중치의 저장 위치를 구분하고 해시를 기록한다.

로컬 저장소 후속 확인: 2026-11-11 사용자 제공 체크아웃의 main `769292d`를 기준으로 B 입력 연결과 검증을 다시 구성했다. [계약 연결 기록](BACKEND_CONTRACT_ALIGNMENT.md)에 현재 연결 검증과 남은 차이를 정리한다.

## 6. 2026-11-11 새 CNN 비교 기준 고정

과거 사용 commit을 확인할 수 없어 **이후 비교에 사용할 별도 기준**을 고정했다. 최초 실행의 출처가 이 commit이었다는 증거는 아니다.

| 항목 | 기록 |
|---|---|
| 비교 기준 commit | `9e8a306f78aaea3dfa867f9d7466f231f3a9c62f` |
| 고정 코드 | [cifar10_tutorial.py](https://github.com/pytorch/tutorials/blob/9e8a306f78aaea3dfa867f9d7466f231f3a9c62f/beginner_source/blitz/cifar10_tutorial.py) |
| 고정 라이선스 | [LICENSE](https://github.com/pytorch/tutorials/blob/9e8a306f78aaea3dfa867f9d7466f231f3a9c62f/LICENSE), BSD-3-Clause |
| 보관 경로 | `ml/provenance/pytorch-tutorials/` |
| 소스 Git blob | `1acc4bcf220e6eb7b7824e5a352da9d6adb8a365` |
| 대조 보고서 | [cnn_reference_comparison.json](../../reports/cnn_reference_comparison.json) |
| 재실행 | `python scripts/compare_cnn_reference.py` |

공식 저장소의 고정 소스와 LICENSE를 저장하고 원본 CNN 노트북은 그대로 두었다. AST로 각 코드 셀의 최상위 문장이 기준 소스에 존재하는지 비교했다. 모델·학습·평가 등을 담은 15개 셀은 모든 문장이 발견됐다. 환경 기록(cell 2), 데이터 개수(cell 9), 정확도·내보내기(cell 30)는 추가되거나 다른 문장을 포함하며, cell 0은 일반 Python 구문이 아니다.

이 비교는 주석과 문장 순서를 무시하므로 과거 계보·전체 코드 동일성·동작 동등성을 증명하지 않는다. 이 기준으로 모델을 새로 학습하거나 평가하지 않았다. `historical_source_commit=null`, `historical_source_verified=false`를 유지하며 S1-02의 C 공동 확인도 남아 있다.
