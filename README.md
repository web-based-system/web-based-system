# Project 6 — AI 학습 데이터 삭제 및 기억 변화 검증 웹 시스템

Flask 기반 Machine Unlearning 및 학습 이력 분석·개선 시스템입니다. CIFAR-10 · SVHN 에서 삭제 요청(Episode 500장)을 만들고,
같은 데이터를 같은 횟수만큼 학습하되 **학습 시점(Early / Late)** 만 다르게 한 모델에 Memory 삭제(M1) · Retain Fine-tuning(M2) ·
Rollback + Replay(M3) · 학습 이력 기반 개선 방법(M4)을 적용해 Accuracy · Prediction Gap · MIA · 비용을 비교합니다.
정답을 가린 Holdout 으로 최종 평가하고, 분할·정답·예측·설정·재현 스크립트를 내보냅니다. Aegis 2.0 텍스트 안전성 데이터에도 같은 실험을 축소 적용합니다.

## 빠른 시작

```
python -m venv .venv
.venv\Scripts\activate                       # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python data_pipeline/load_dataset.py         # CIFAR-10 · SVHN 원본 (data/raw)
python backend/app.py                        # http://127.0.0.1:5000  ·  API 문서 /api/docs
```

## 화면 (명세서 14장)

| 메뉴 | 주소 | 명세 |
|---|---|---|
| 데이터 준비 | `/` | V1 데이터셋 선택, 분할, 삭제 요청(S1/S2), 삭제 대상 이미지 |
| 삭제 실험 | `/experiments` | V2 학습 타임라인·Step 별 지표·Checkpoint, V3 Accuracy·비용 vs Gap·MIA ROC·비교표 |
| 결과 비교 | `/compare` | V3 여러 실험·Baseline/개선 모델 비교, CSV |
| 이미지별 결과 · 실패 사례 | `/cases` | V4 이미지 그리드, 확률, 예측 차이 지도, 최근접 이웃, 우선순위 정렬 |
| 모델 개선 / Unlearning 개선 / Ablation | `/improve`, `/unlearning-improve`, `/ablation` | V5 학습 곡선, B0~B3 비교, M4 방법, Ablation |
| 최종 평가 / 내보내기 / 저장소 | `/holdout`, `/export`, `/library` | V6 Holdout 확정·예측·채점, zip 내보내기, 분할·실험 목록 |

## 폴더

```
backend/         Flask 앱(app.py) + API 모듈(*_api.py) + 계산 모듈(cnn, memory_bank, history, improve, m4, ablation,
                 recompute, aegis — Flask 없이 동작)
data_pipeline/   분할·정답·삭제 요청 생성과 검증 (load_dataset, split_dataset, create_episode, validate_*, record_dataset,
                 verify_reproducibility)
frontend/        화면 템플릿 (frontend/templates)
scripts/         reproduce.py (최종 재현 7단계), aegis_experiment.py
tests/           자동 검증 (pytest)
docs/            설명서
data/ artifacts/ reports/   실행하면 생기는 데이터·체크포인트·결과 (git 제외)
```

## 문서

| 문서 | 내용 |
|---|---|
| [backend/RUN_GUIDE.md](backend/RUN_GUIDE.md) | 설치·실행 설명서 (버튼별 동작) |
| [backend/README.md](backend/README.md) · `/api/docs` | API 설명서 (명세서 핵심 API 19개 + 추가 API) |
| [docs/DB.md](docs/DB.md) | DB 설명서 (표·열·관계·파일 위치) |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | 데이터 분할·평가 프로토콜, 정답 가림 Holdout 절차, 자동 검증 목록 |
| [docs/METHODS.md](docs/METHODS.md) | 모델(B0~B3)·Memory Bank·Unlearning(M0~M4)·Aegis 설명 |
| [docs/REPORT.md](docs/REPORT.md) | 실험 결과 및 분석 보고서 |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | 결과 재생성 절차 (`scripts/reproduce.py`) |
| [docs/OPEN_SOURCE.md](docs/OPEN_SOURCE.md) | 공개 코드 URL·commit·라이선스·수정 내용 |
| [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) | 역할별 코드 기여 내역 |
| [data_pipeline/README.md](data_pipeline/README.md) · [frontend/README.md](frontend/README.md) | 파이프라인·화면 상세 |

## API 요약

명세서 13장 핵심 API: `/api/datasets`, `/api/datasets/{id}/summary`, `/api/splits/generate`, `/api/splits/{id}`,
`/api/deletion-requests`, `/api/models/train`, `/api/models/{id}`, `/api/experiments`, `/api/experiments/{id}`,
`/api/jobs/{id}`, `/api/unlearning`, `/api/experiments/{id}/{metrics,history,samples,export}`, `/api/predictions/{sample_id}`,
`/api/holdout/{predict,evaluate}`. 학습·Unlearning 은 작업(job)으로 분리 실행되고 `GET /api/jobs/{id}` 로 상태·결과·오류를 봅니다.

## 재현 · 테스트

```
python scripts/reproduce.py --name final --datasets cifar10 svhn --scenarios S1 S2 --seeds 21 42 \
    --mode research --m4-preset v2 --ablation --aegis --holdout-method M4
python -m pytest tests -q
```
