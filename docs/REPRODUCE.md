# 결과 재생성 절차 (명세서 16장 최종 재현성 제출)

저장소 최상위에서 실행합니다. Python 3.10 이상, CPU 만으로도 됩니다 (전체 약 1.5~2시간).

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/reproduce.py --name final --datasets cifar10 svhn --scenarios S1 S2 --seeds 21 42 ^
    --mode research --m4-preset v2 --ablation --aegis --holdout-method M4
```

| 단계 | 하는 일 | 확인 |
|---|---|---|
| 1 원본 다운로드 | `data_pipeline/load_dataset.py` (CIFAR-10, SVHN). Aegis 는 4단계에서 고정 revision 으로 받음 | torchvision 무결성 검사 |
| 2 분할 재생성 | `POST /api/splits/generate` (시드 21·42) + 임시 폴더에 다시 만들어 7개 파일 SHA-256 비교 + `dataset_manifest.json` | 중복 0, 해시 일치 |
| 3 삭제 요청 재생성 | `POST /api/deletion-requests` (S1·S2) | 중복 0, 합집합 = Train, 500장 |
| 4 학습·Unlearning | M4 방법 등록 → `POST /api/experiments` (Base 5 epoch → Early/Late/R_early/R_late → M1~M4) → Ablation(Early·Late) → Aegis | 실험 `checks` (같은 Base, Episode 4회, Reference 0회, Rollback = Reference) |
| 5 정량 결과 재계산 | `backend/recompute.py`: `predictions.npz` → 지표, `metrics.json` · 웹 API 응답과 비교 | 모든 행 일치 |
| 6 Holdout 예측·정답 대조 | `finalize` → `predict`(정답 파일 안 엶) → `evaluate`, 같은 조합은 한 번만 | 재현 확인, 해시 확인 |
| 7 보고서 표 | `reports/<name>/` 에 `report_tables.md`, `results.csv`, `results_mean.csv`, `ablation.csv`, `holdout.csv`, `aegis.csv`, `runs.json` | — |

- 같은 `--name` 으로 다시 실행하면 끝난 실험·Ablation·최종 평가는 다시 쓰고 빠진 것만 실행합니다. 표만 다시 만들려면 `--stages 5 7`.
- 빠른 확인: `python scripts/reproduce.py --name smoke --datasets cifar10 --scenarios S1 --seeds 21 --mode mock --stages 2 3 4 5 7`
- 웹 서버와 같은 DB 를 쓰므로 서버를 끄고 실행합니다 (실행 중 작업이 있으면 스크립트가 멈춥니다). 다른 DB 는 `--db 경로`.
- 결과는 웹에서도 보입니다: `/experiments`(실험 ID), `/compare`, `/ablation`, `/holdout`, `/export`.

## 내보내기 묶음에서 다시 만들기

`/export` 에서 만든 zip 의 `reproduce/` 폴더에 `reproduce.py`, `run_config.json`(git commit, 데이터셋·시드·시나리오,
실험·M4 설정, 기대 분할 해시), `README.md`(그 묶음을 다시 만드는 명령)가 들어 있습니다.

## 자동 검증 테스트

```
python -m pytest tests -q                # 전체 (분할 재생성 포함 약 1분)
python -m pytest tests -q -m "not slow"  # 빠른 검사만
```
