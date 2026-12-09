# 공개 코드 사용 기록 (명세서 5장 공개 코드 관리 규칙)

| 자료 | 저장소 | 사용한 commit | 라이선스 | 사용 단계 · 범위 | 수정 내용 |
|---|---|---|---|---|---|
| NeurIPS 2023 Machine Unlearning Starting Kit | https://github.com/unlearning-challenge/starting-kit | `901e784c4243eee541a5748a075d132c1724f5ed` | Apache-2.0 | Step 1 공개 예제 실행(Colab, 2026-11-10~11), B0 의 Retain Fine-tuning 절차 (`unlearning-CIFAR10.ipynb` 의 `unlearning` 함수) | 5 epoch SGD lr 0.1 cosine → 프로젝트 기본 FT(50 Step · batch 50 · 새 Adam · lr 0.0001), 프로젝트 Base/Episode 분할 사용 |
| PyTorch CIFAR-10 Tutorial | https://github.com/pytorch/tutorials (`beginner_source/blitz/cifar10_tutorial.py`) | `d7a5681d8321a86b263e55d51b2620617eb49441` | BSD-3-Clause | B0 CNN 구조(115~131행)와 Base 학습 예시(142~152행) | 마지막 은닉 폭 84→128 (Memory Bank 128차원), 5 epoch · batch 50 · Adam lr 0.001, 프로젝트 Base 9,500장 |
| SISA Machine Unlearning | https://github.com/cleverhans-lab/machine-unlearning | 사용하지 않음 (참고만) | MIT | — | — |
| SalUn | https://github.com/OPTML-Group/Unlearn-Saliency | 사용하지 않음 (참고만) | MIT | — | — |
| Unlearning Evaluation | https://github.com/google-deepmind/unlearning_evaluation | 사용하지 않음 (MIA 는 명세서 10.3 Loss 기반으로 직접 구현) | Apache-2.0 | — | — |

출처: 팀 브랜치 `origin/B-STEP5-results` 의 `B_Step4/docs/B0_SOURCE.md`, `origin/B-STEP1` 의
`artifacts/b_step1_colab_runs/README.md` (실행 노트북·라이선스 사본·SHA-256 포함).

## 원본 코드와 수정 코드 구분

- 이 저장소의 `backend/`, `data_pipeline/`, `frontend/`, `scripts/`, `tests/` 는 모두 팀이 작성한 코드입니다. 공개 코드는 파일째로 복사하지 않았습니다.
- `backend/cnn.py` 의 `SpecCNN` 은 명세서 6.1 권장 구조이며 위 튜토리얼과 다른 구조입니다 (B1).
- 공개 가중치: Step 1 Starting Kit 의 공개 ResNet-18 가중치는 기능 확인에만 썼습니다. Episode 가 포함됐을 수 있으므로
  Base·Reference 로 쓰지 않습니다. 연구용 결과는 모두 프로젝트 분할로 처음부터 학습한 모델에서 계산합니다.

## 데이터 라이선스

| 데이터 | 라이선스 / 인용 |
|---|---|
| CIFAR-10 | Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. |
| SVHN | Netzer, Y. et al. (2011). Reading Digits in Natural Images with Unsupervised Feature Learning. 비상업 용도 |
| Aegis 2.0 | Ghosh, S. et al. (2025). AEGIS2.0. NVIDIA, CC-BY-4.0, revision `d86bb8bedff51d25ac834ab7838f1cc61acb7a2c` |
