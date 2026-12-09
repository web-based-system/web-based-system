# 역할별 코드 기여 내역 (명세서 17장)

git 기록(모든 브랜치, `git shortlog -sne --all`, 파일 경로의 첫 폴더 기준)으로 정리했습니다.
역할 이름(A~D)은 커밋한 영역으로 맞춘 것이므로 최종 제출 전에 팀이 확인합니다.

| 역할 (명세서 17장) | 팀원 (git 이름) | 커밋 수 | 주요 영역 · 산출물 |
|---|---|---:|---|
| A. 데이터·실험 관리 | 김아란 | 14 | `data_pipeline/` (분할·정답 관리·삭제 요청 생성, 검증, 재현성 확인 `verify_reproducibility.py`), 학습 이력·데이터 연동 테스트 |
| A. 데이터·실험 관리 (검증·문서) | 김준혁 | 11 | `docs/` (A Step 2·3 평가 도구·검증 문서), 재현성 검증기 경로 수정, DB 등록·데이터 삭제 통합 |
| B. 모델·Unlearning | sysy0814 | 12 | `B_Step2`~`B_Step4`, `step5` (CNN·Memory Bank·M1~M3 재현, 직접 학습·개선 B1/B2/B3 비교, M4 v2 설계·검증, Ablation), `B_reports` |
| C. Backend · D. Frontend | jinu829 | 36 | `unlearning_backend`, `backend/` (Flask API·SQLite·작업 실행), `frontend/`, Step 5 M4 실험 스크립트 |
| (보조) | Claude (Claude Code 세션, PR 로 병합) | 63 | `backend/*_api.py`, `frontend/templates/` 화면, 스크린샷 · 최종 재현 스크립트(`scripts/`), 자동 테스트(`tests/`), Aegis 실험, 문서(`docs/`) |

명세서 17장대로 80% 이후 모델 개선 실험과 100% Ablation·검증에는 팀 전체가 참여했습니다.

## 다시 뽑는 방법

```
git shortlog -sne --all
git log --all --author="<이름>" --name-only --format="" | cut -d/ -f1 | sort | uniq -c | sort -rn
```
