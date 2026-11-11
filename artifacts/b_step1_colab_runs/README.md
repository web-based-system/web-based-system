# B의 Step 1 Colab 실행 기록

2026년 11월 10~11일에 Google Colab의 Tesla T4에서 실행한 두 CIFAR-10 공개 예제다. 두 실험은 각각 Starting Kit와 PyTorch 튜토리얼의 데이터 분할을 사용했다. [전체 실행 기록 PDF](B_STEP1_실행기록.pdf)

| 실험 | 평가 집합 | 결과 | 근거 |
| --- | --- | --- | --- |
| Starting Kit · 유지 데이터로 Fine-tuning | 삭제 대상 5,000장 | 정확도 99.32% → 85.76% | [삭제 전](../exp_23dce5bc-747d-4b80-809f-8f0ccc247a22/baseline_before.json) · [삭제 후](../exp_23dce5bc-747d-4b80-809f-8f0ccc247a22/baseline_after.json) |
| 같은 실행의 분류 성능 | Starting Kit 테스트 5,000장 | 정확도 88.34% → 83.28% | [테스트 결과 및 Fine-tuning 시간](../exp_23dce5bc-747d-4b80-809f-8f0ccc247a22/baseline_after.json) |
| 같은 실행의 멤버십 추론 공격 | 삭제 대상과 테스트 데이터, 10회 분할 | 공격 정확도 평균 57.83% → 51.66%, 공개 재학습 모델 50.33% | [분할별 MIA 점수](../exp_23dce5bc-747d-4b80-809f-8f0ccc247a22/mia_baseline.json) |
| 기본 CNN · 처음부터 2 epoch 학습 | 공식 테스트 10,000장 | 5,527장 정답, 정확도 55.27% | [평가 결과](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/basic_training_evaluation.json) · [학습 이력](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/training_history.json) |
| 기본 CNN · 가중치 재로드 | 같은 입력 16장 | 최대 로짓 차이 0, PASS | [재로드 검사](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/reload_check.json) |

## 팀원이 실행할 노트북

- **Starting Kit** — Colab에서 새 런타임을 열고 저장된 노트북의 코드 셀을 위에서부터 실행한다. 노트북에는 공개 ResNet-18 로딩, 삭제 전후 평가, MIA 계산과 Drive 백업 코드가 들어 있다. 당시 복제한 커밋은 `901e784c4243eee541a5748a075d132c1724f5ed`다. [실행 노트북](../exp_23dce5bc-747d-4b80-809f-8f0ccc247a22/starting_kit.ipynb) · [실행 당시 공개 소스](https://github.com/unlearning-challenge/starting-kit/blob/901e784c4243eee541a5748a075d132c1724f5ed/unlearning-CIFAR10.ipynb) · [Apache 2.0 라이선스](../exp_23dce5bc-747d-4b80-809f-8f0ccc247a22/UPSTREAM_LICENSE.txt)
- **기본 CNN** — 별도의 Colab 런타임에서 노트북 하단의 **마지막 코드 셀 7개**를 순서대로 실행한다. 첫 셀에는 `basic_experiment_id`, 마지막 셀에는 `import subprocess`가 있다. 위쪽에는 이전 Starting Kit 셀이 함께 저장돼 있다. 시드는 42, 배치 크기는 4, SGD 학습률은 0.001이다. 실행 당시 PyTorch 참고 코드의 커밋은 `NOT_RECORDED`로 남아 있다. [실행 노트북](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/basic_cnn.ipynb) · [공식 튜토리얼](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) · [출처와 수정 내역](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/reference_info.json) · [BSD 3-Clause 라이선스](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/UPSTREAM_LICENSE.txt)

두 노트북에는 Colab에서 저장한 셀과 출력이 그대로 들어 있다. 새로 실행하면 새 실험 ID가 생성된다. [Starting Kit 환경](../exp_23dce5bc-747d-4b80-809f-8f0ccc247a22/environment.json) · [기본 CNN 환경](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/environment.json)

## 가중치와 예측 원자료

| 파일 | 크기(바이트) | SHA-256 | 원본 |
| --- | ---: | --- | --- |
| `public_baseline_ft_weights.pt` | 44,808,267 | `e5472d3a8e68bc7ca1b82a69c41a468173262f60a3d55b5c906d1fe7713507ff` | [Drive 가중치](https://drive.google.com/file/d/1uchN_8tlpJVWcZWrSTH7ZuaDxQC3LRFU/view) |
| `basic_training_weights.pt` | 252,725 | `28e25ba7d2c92d43df5684b57717603063d903e8532e297b407b5dbc2b28e2c8` | [Drive 가중치](https://drive.google.com/file/d/1ShLnZG7C9eEYtDWjPEAPZ2n8A74L3H6H/view) |

기본 CNN의 저장소용 예측 파일에는 공식 테스트 이미지 번호, 예측 클래스, 클래스별 확률, 클래스 순서가 들어 있다. 같은 테스트 집합에서 팀 Holdout을 뽑으므로 정답 열 `labels`는 Drive 원본에 보관했다. 원본 `test_predictions.npz`와 기본 CNN 가중치의 크기·해시는 Colab에서 작성한 원본 명세에서도 확인할 수 있다. [정답 열을 제외한 예측](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/test_predictions_no_labels.npz) · [원본 파일 명세](../exp_82249b4b-1705-48c6-b31c-d9ce1c222d88/artifact_manifest.json)

GitHub 제출 파일의 해시는 저장소 루트 기준 경로로 기록했다. [SHA256SUMS.txt](SHA256SUMS.txt)
