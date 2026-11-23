# 전체 브랜치 원리·사용법·호환 지도

검토일:2026-11-15. 원격15개와 로컬 전용 과거2개·미커밋 A Step3 작업본1개를 구분했다. 실제 소스의 SHA를 고정해 읽고 기존 README의 파일·API·화면 설명을 바탕으로 이 안내를 보완했다.

## 현재 결론

- 원격15개 중 준비된 환경의 기본 시작·API 경로는13개 PASS다. aran은 누락 import로 시작하지 못하고 LSY는 의존성·새 DB 초기화가 부족하다.
- 원격105조합의 텍스트 병합은81개 성공,24개 충돌이다. 원격 KIM bf6ebda와 main133094c의 충돌은 frontend/README.md 한 곳이다. [전체 병합 표](MERGE_MATRIX.md) · [정확한 SHA와 원시 결과](merge_pairs105.json).
- 최신 main의 backend와 A를 격리 폴더에 함께 놓고 main 소스를 보존한 상태의 전체 테스트·HTTP 검사를 수행했다. 최종 검사 수와 세부 증거는 [최신 검증 기록](../A_STEP3_COMPATIBILITY_VALIDATION_20261115.md)을 따른다. 이전199개와 추가 검사를 중복 합산하지 않는다.
- 격리 통합에서 `/`, `/predictions`, `/experiments`, `/api/docs`, `/api/swagger.json`은HTTP200이며 A 신규 모듈 import도 성공했다. 전체 학습·실험·브라우저 클릭을 실행했다는 뜻은 아니다.
- 원격 KIM의 최신 push는 Step2다. 현재 로컬 Step3 변경은 미커밋이며 원격의 일부로 설명하지 않는다. 이번 검토에서 commit·push는 하지 않았다.

## 브랜치별 안내

| 브랜치 | commit | 역할 | 기본 구동 검사 |
|---|---|---|---|
| [B-STEP2](b-step2/README.md) | `dac2b0b` | main 웹 + 독립 B 학습·JSON/Parquet 모듈 | 웹32검사 PASS, 실제8조건 결과 ZIP 미포함 |
| [KIMJUNHYUK](kimjunhyuk/README.md) | `bf6ebda` | A Step2·호환 worker + Step1 웹 | 기본 경로 PASS |
| [LSY](lsy/README.md) | `30d92a7` | 옛 Step1 API·공개 예제 증거 | 새 DB API 실패 |
| [aran](aran/README.md) | `4b27ea5` | 과거 공통 데이터 파이프라인·미연결 서버 | 시작 실패 |
| [claude/backend-readme-format](claude-backend-readme-format/README.md) | `a996f85` | Step3 API·실험 화면·backend 문서 정리 | 기본 경로 PASS |
| [claude/backend-readme-run](claude-backend-readme-run/README.md) | `8ce6de2` | 통합 backend·터미널/화면 실행 안내 | 기본 경로 PASS |
| [claude/prediction-doc](claude-prediction-doc/README.md) | `677c422` | 통합 backend·Step2 예측 화면 설명 | 기본 경로 PASS |
| [claude/project-thread-0ygbs3](claude-project-thread-0ygbs3/README.md) | `f100d8e` | 통합 backend·Step3 화면/설명 | 기본 경로 PASS |
| [claude/project-thread-onixak](claude-project-thread-onixak/README.md) | `c9d0837` | Step3 학습 이력·M2/M3·조회 API | 기본 경로 PASS |
| [claude/step2-api-restx](claude-step2-api-restx/README.md) | `7850466` | Step2 CNN·Memory Bank·M1 API와 화면 | 기본 경로 PASS |
| [claude/step2-frontend](claude-step2-frontend/README.md) | `4da84dd` | Step2 개별 이미지 예측 화면 | 기본 경로 PASS |
| [claude/step2-frontend-main](claude-step2-frontend-main/README.md) | `b3f79b0` | 통합 backend·복구된 Step2 화면 | 기본 경로 PASS |
| [jinu829](jinu829/README.md) | `fa94ec7` | 이전 Step1 웹/API | 기본 경로 PASS |
| [main](main/README.md) | `133094c` | 통합 Step1~3 웹/API | 기본 경로 PASS |
| [revert-5-claude/step2-frontend](revert-5-claude-step2-frontend/README.md) | `5a21d9b` | Step2 화면 되돌리기 분기 | 기본 경로 PASS |

각 링크에는 역할·동작 원리·기존 설명 출처·실행 단계·호환 제약을 넣었다. 앱 화면의 존재와 모델/평가 기능의 존재는 별도로 확인한다.

## 코드가 같은 분기와 문서 분기

backend AST 기준으로 다음 묶음의 계산/API 코드는 같다. 전체 문서·그림·HTML까지 동일하다는 뜻은 아니다.

- B-STEP2의 루트 backend, main, claude/backend-readme-run, claude/prediction-doc, claude/project-thread-0ygbs3, claude/step2-frontend-main.
- claude/backend-readme-format, claude/project-thread-onixak.
- claude/step2-api-restx, claude/step2-frontend.
- KIMJUNHYUK, jinu829, 로컬 KIM Step3는 Step1 backend AST만 같다. KIM의 A 평가/호환 코드는 별도다.

따라서 문서 commit이 추가된 분기를 서로 다른 모델 실험으로 세지 않는다. 반대로 최신main과 과거jinu829가 같은 전체 프로그램이라고 설명하지 않는다.

## 공통 환경과 데이터 준비

1. 원하는 소스 commit의 별도 프로젝트 폴더를 연다. 현재 로컬 A의 미커밋 파일을 다른 브랜치로 덮어쓰지 않는다.
2. 해당 폴더에서 `python -m venv .venv`로 환경을 만든다. PowerShell에서는 `& .\.venv\Scripts\python.exe -m pip install -r requirements.txt`로 같은 환경에 설치한다.
3. 현재 main 계열은 `python data_pipeline/load_dataset.py`로 공식raw를 먼저 준비한다. LSY는 첫 원본 조회에서 다운로드할 수 있으며 SVHN 위치도 다르다.
4. `python backend/app.py`로 서버를 시작한다. LSY는 backend_api/app.py이고 신규 DB 초기화 결함이 있어 별도 조치가 필요하다. `aran`은 현재 그대로 시작하지 못한다.
5. raw/CSV/모델/메모리/예측·DB를 같은 dataset/version/seed/삭제 요청 출처로 묶는다. 같은 seed라는 이유로 과거 LSY와 현재 main의 자료를 교환하지 않는다.
6. 장시간 학습은 job 성공 후 결과를 조회한다. mock도 실행 내용에 따라 실제 학습을 수행하므로 정식 결과와 섞지 않는다.

## 전체 프로그램을 읽는 두 경로

### 통합 웹을 실행하는 경로

최신main 또는 해당 코드의 분기에서는 `/` → `/predictions` → `/experiments` 순서다. Step1에서 만든 split/deletion ID로 Base 모델·메모리를 만들고, 같은 Base를 사용해 Early/Late/Reference·M1/M2/M3를 수행한다. /api/docs는 요청을 직접 확인하는 경로다. `/predictions`가 없는 분기는 Step2 계산 API를 직접 사용한다.

[main Backend 상세](main/backend/README.md)와 [main Frontend 상세](main/frontend/README.md)는 상류 소스의 기존 README를 보존·보완한 설명이다. 이 파일을 읽는 현재 KIM에 그 서버/화면 코드가 이미 추가됐다는 뜻은 아니다.

### 현재 로컬 A를 실행하는 경로

Step2 prepare → 공유 일정/MIA 명단 → 상대 학습·노출·예측 파일 → 명시적 import/export → A 평가 순서다. 기존 기본 A 정책과 새 backend 프로필을 구분한다. [A Step3 실행 안내](../A_STEP3_GUIDE.md)와 [계약](../../contracts/STEP3.md)을 사용한다.

새 backend의 보존 NPZ는 Retain1000·Validation 부재라 A의 전체9500 평가와 구분해야 한다. M2/M3 after와 M2 FT Reference 상태가 기본 파일에 저장되지 않아, 이들의 전체 재추론에는 B의 추가 모델 파일이 필요하다. A는 누락 결과를 가짜로 채우거나 학습을 조용히 재실행하지 않는다.

## 로컬 전용 분기

| 로컬 분기 | 기준 | 의미 |
|---|---|---|
| a-step1-collaboration | b4880ba | 이름과 달리 과거 B Step1 계약·예제/bridge |
| backup/KIMJUNHYUK-before-pc-sync-20261112-5bedc30 | 5bedc30 | 과거 A Step1 통합 백업 |
| 현재 KIMJUNHYUK 작업본 | bf6ebda 위의 미커밋 파일 | A Step3 로컬 구현·이번 호환 수정 |

과거 B34개·A76개 테스트의 이전 통과 기록은 현재 Step3 전체 실행 보증이 아니다. 백업 구현을 최신 A에 자동 복원하지 않는다.

## 검증 범위와 남은 공동 작업

기본 HTTP/단위·계약 검증과 실제 CNN 학습·복원·웹 시연 전체는 다르다. A의 파일 기반 어댑터가 API를 자동 재구현하거나 긴 학습을 완료하지 않는다. 학습 실행 증거·Optimizer/난수 상태·후속 모델 저장·정식 비용은 B/C가 제공하고, D는 실제 출력과 화면 수치를 대조해야 한다.

최신 전체 테스트 수와 로컬 적용 결과는 [루트 README](../../README.md)의 검증 기록을 함께 확인한다. 이 브랜치 지도는 위에 명시한 원격 SHA와 통합 검토 시점을 기준으로 한다.

## 검토 중 추가 업데이트

B-STEP2와 b-step2-v1.0 태그를 다시 fetch해 검토에 포함했다. 나머지14개 원격 head는 최초 검토와 같았다. 독립 B 모듈은 공통 JSON/Parquet와 a_python_v1 준비를 사용하며 루트 웹의 NPZ/NumPy 경로와 구분한다. [B의 단계별 사용법](b-step2/README.md)과 [A 연결 절차](../A_STEP3_BRANCH_COMPATIBILITY.md)를 따른다.
