# Project 6 Codex 인계

이 문서는 WEB프로젝트의 Project 6에서 B 담당자가 수행한 실험과 팀 규격 검토를 Codex에서 이어가기 위한 기록이다. 원본 노트북, 실험 파일, 명세서를 함께 제공한다. 전체 채팅 원문은 기존 Work 대화에 있다.

## Codex에서 이어가기

압축을 풀고 Codex 데스크톱 앱의 프로젝트에서 이 폴더를 열거나, 팀 저장소를 연 Codex 채팅에 이 폴더를 추가한다. VS Code 확장이나 CLI에서도 같은 폴더를 읽을 수 있게 연다. 다음 문장을 첫 요청으로 사용한다.

> START_HERE.md, reference/Project 6.pdf, reference/팀 공통개발 규격_v1.1.pdf를 읽고 WEB프로젝트 Project 6의 B 담당 작업을 이어서 진행해 줘. 완료된 공개 Baseline의 실행 결과를 사용해 S1-01과 S1-02 증거 및 출처 문서를 정리하고, 실제 팀 저장소에서 공통 계약을 확인한 뒤 B의 S1-10 fixture와 검증을 준비해 줘. 기존 연구 결과와 mock을 구분해 줘.

원래 대화를 Codex 채팅에 문맥으로 추가할 수 있는 경우에는 그 대화도 함께 선택한다. 대화 원문을 따로 저장했다면 이 폴더의 conversation.md로 두고 첫 요청에 해당 파일을 포함한다.

## 프로젝트와 역할

- 프로젝트는 Flask 기반 Machine Unlearning 및 학습 이력 분석·개선 웹 시스템이다. 사용자는 B(모델·Unlearning) 담당이다.
- 우선순위는 Project 6 원문, 팀 공통개발 규격 v1.1 순이다. 팀 규격 §2·§5·§6·§8~10과 부록 C01에서 B의 코드, 결과 계약, 검증 범위를 확인한다.
- 팀 저장소로 전달받은 주소는 https://github.com/web-based-system/web-based-system 이다. 이전에 연결 계정으로 조회했을 때 404가 나와 저장소 구조, 브랜치, PR 상태는 미확인이다. 새 Codex 세션에서 접근할 수 있는 실제 체크아웃이나 연결을 확인한다.

## 완료한 실행과 근거

| 실험 | 실행·결과 | 원본 증거 |
|---|---|---|
| PyTorch CIFAR-10 기본 CNN 튜토리얼 | CPU, seed 42, SGD, 2 Epoch. 학습 50,000장과 공식 테스트 10,000장. 테스트 54.07%(5,407/10,000) | notebooks/B_step1_cnn.ipynb, evidence/cifar_net.pt |
| NeurIPS Starting Kit 공개 예제 | Colab Tesla T4, seed 42. CIFAR-10 Train 50,000 / Retain 45,000 / Forget 5,000 / Validation 5,000 / Test 5,000. 공개 ResNet18을 불러와 Retain으로 5 Epoch Fine-tuning 후 평가 | notebooks/B_step1_unlearning.ipynb, evidence/project6_B_step1(1).zip |

| 공개 예제의 모델 | Test 정확도 | MIA 공격 정확도 |
|---|---:|---:|
| Original | 88.34% | 57.78% |
| Fine-tuned | 83.50% | 51.58% |
| Public retrained | 87.96% | 49.92% |

Fine-tuning 실측 시간은 68.58091초다. 위 수치는 ZIP의 metrics.csv와 저장된 노트북 출력에서 확인했다. MIA 값은 Starting Kit의 공격 분류 정확도이며, 팀 연구의 Loss 기반 ROC-AUC는 별도로 계산한다. 공개 예제에서 사용한 가중치와 CIFAR-10 전체 학습으로 얻은 cifar_net.pt는 이 실험의 증거다. 연구용 Base와 Reference는 팀 지정 분할에서 생성한다.

재현은 각 노트북을 별도 Colab 세션에서 열고 위에서부터 실행한다. CNN은 CPU에서 5절 테스트·다운로드까지, Starting Kit은 GPU에서 비교 모델 평가·저장까지 진행했다. Starting Kit은 비교 모델을 읽을 때 weights_pretrained를 재할당하므로 세션 재시작 후 전체 실행으로 재현한다. 노트북 출력과 CSV를 검토했으며 이 인계 작업 중 재학습은 수행하지 않았다.

## 공개 코드 출처와 변경 기록

- Starting Kit: https://github.com/unlearning-challenge/starting-kit, commit 901e784c4243eee541a5748a075d132c1724f5ed. ZIP의 upstream/에 원본 노트북·README·Apache 2.0 LICENSE가 있다. 수정 노트북에는 환경·시드 기록, 데이터 개수 확인, val_loader 연결과 실행 시간 측정, CSV·가중치·ZIP 내보내기를 추가했다. 원본 노트북의 공개 CIFAR-10 ResNet18 가중치 및 Retain 전용 공개 재학습 가중치 URL은 수정 노트북의 다운로드 셀에서 확인할 수 있다.
- CNN: https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html. 원본 저장소는 https://github.com/pytorch/tutorials, 라이선스는 BSD 3-Clause(https://github.com/pytorch/tutorials/blob/main/LICENSE). 환경·시드 출력, 데이터 개수 확인, 정확도 출력·파일 다운로드 셀을 추가했다. 실제 내려받은 튜토리얼의 정확한 원본 commit은 아직 기록하지 않았다.
- 환경과 결과 CSV는 비교하기 쉽도록 원본 ZIP에서도 추출했다. 각 실행 환경은 노트북 출력 또는 evidence/unlearning_environment.json에 있다. ZIP의 다른 이름으로 내려받은 사본 project6_B_step1.zip과 project6_B_step1(1).zip은 바이트가 동일해 후자 한 개를 넣었다.

## 팀 규격 검토 결과와 다음 작업

| 항목 | 확인 상태 | 다음 작업 |
|---|---|---|
| S1-01 공개 예제 실행(B) | 학습·Unlearning·평가 출력 및 결과 확인 | 팀 문서에 실행 순서와 증거 경로를 연결한다. |
| S1-02 출처(B+C) | Starting Kit URL·commit·라이선스, 원본·수정본 분리 확인 | 인용, 수정 내역, 체크포인트별 학습 데이터 출처, CNN 튜토리얼의 정확한 버전과 라이선스를 출처 명세로 정리한다. |
| S1-10 공통 계약 검증(전원) | 팀 fixture와 테스트 증거는 확인되지 않음 | B의 predictions_before.json과 predictions_after_m1.json, B+C의 experiment_config.json, A+B의 history.json을 기존 팀 계약과 맞춘다. mock으로 검증하며, M1 전후 model_probs는 동일하게 유지하고 k-NN·결합 확률은 규격식에 맞춘다. |
| S1-03~09 | A·C·D의 팀 작업 증거가 필요 | 팀 분할·삭제 요청·API·화면 증거로 팀 전체 Step 1을 판정한다. |

이전에 제안한 step1/b/는 규격을 읽기 전의 예시다. 실제 코드 소유 경로는 ml/, 공통 fixture는 fixtures/, 실험 산출물은 artifacts/{experiment_id}/를 따른다. 공개 Baseline CSV와 팀 연구 지표 스키마를 구분한다. 대용량 파일은 SHA-256과 함께 별도로 관리한다. verification_results.csv의 PASS는 실제 증거 경로를 확인한 항목에 기록한다. Step 2의 팀 CNN·Memory Bank, Step 3의 Early/Late·Reference·Rollback, 팀 저장소 반영은 별도 후속 작업이다.

## 묶음 구성

- reference/: 프로젝트 원문과 팀 규격 원본 PDF
- notebooks/: 실행 출력이 들어 있는 두 노트북 원본
- evidence/: 원래 받은 ZIP과 CNN 가중치, ZIP에서 꺼낸 공개 예제 결과·환경
- SHA256SUMS.txt: 위 파일들의 SHA-256

이 폴더는 인계용이다. 팀 저장소에 반영할 때는 실제 브랜치, 폴더 구조, 파일 관리 규칙을 확인한다.
