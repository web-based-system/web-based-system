# 원격15브랜치105조합 텍스트 병합 검사

검토일:2026-11-15. 검토용 복사본에서 git merge-tree를 실행했다. 실제 작업 트리나 브랜치를 병합하지 않고, commit/push도 하지 않았다.

총105조합: 충돌 없음81, 충돌24.

현재 로컬 미커밋 A Step3의 통합 구동은 이 표와 별도 검사다. 텍스트 병합 성공이 런타임·모델·데이터 계약 호환을 보장하지 않는다.

| 브랜치1 | 브랜치2 | 관계 | 텍스트 병합 | 충돌 파일 |
|---|---|---|---|---|
| `B-STEP2` | `KIMJUNHYUK` | 분기 | 충돌 | frontend/README.md |
| `B-STEP2` | `LSY` | 분기 | 성공 | - |
| `B-STEP2` | `aran` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `claude/backend-readme-format` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `claude/backend-readme-run` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `claude/prediction-doc` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `claude/project-thread-0ygbs3` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `claude/project-thread-onixak` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `claude/step2-api-restx` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `B-STEP2` | `claude/step2-frontend` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `B-STEP2` | `claude/step2-frontend-main` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `jinu829` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `main` | 2가1의조상 | 성공 | - |
| `B-STEP2` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `KIMJUNHYUK` | `LSY` | 분기 | 성공 | - |
| `KIMJUNHYUK` | `aran` | 2가1의조상 | 성공 | - |
| `KIMJUNHYUK` | `claude/backend-readme-format` | 분기 | 성공 | - |
| `KIMJUNHYUK` | `claude/backend-readme-run` | 분기 | 충돌 | frontend/README.md |
| `KIMJUNHYUK` | `claude/prediction-doc` | 분기 | 충돌 | frontend/README.md |
| `KIMJUNHYUK` | `claude/project-thread-0ygbs3` | 분기 | 충돌 | frontend/README.md |
| `KIMJUNHYUK` | `claude/project-thread-onixak` | 분기 | 성공 | - |
| `KIMJUNHYUK` | `claude/step2-api-restx` | 분기 | 충돌 | frontend/README.md |
| `KIMJUNHYUK` | `claude/step2-frontend` | 분기 | 충돌 | frontend/README.md |
| `KIMJUNHYUK` | `claude/step2-frontend-main` | 분기 | 충돌 | frontend/README.md |
| `KIMJUNHYUK` | `jinu829` | 2가1의조상 | 성공 | - |
| `KIMJUNHYUK` | `main` | 분기 | 충돌 | frontend/README.md |
| `KIMJUNHYUK` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `LSY` | `aran` | 분기 | 성공 | - |
| `LSY` | `claude/backend-readme-format` | 분기 | 성공 | - |
| `LSY` | `claude/backend-readme-run` | 분기 | 성공 | - |
| `LSY` | `claude/prediction-doc` | 분기 | 성공 | - |
| `LSY` | `claude/project-thread-0ygbs3` | 분기 | 성공 | - |
| `LSY` | `claude/project-thread-onixak` | 분기 | 성공 | - |
| `LSY` | `claude/step2-api-restx` | 분기 | 성공 | - |
| `LSY` | `claude/step2-frontend` | 분기 | 성공 | - |
| `LSY` | `claude/step2-frontend-main` | 분기 | 성공 | - |
| `LSY` | `jinu829` | 분기 | 성공 | - |
| `LSY` | `main` | 분기 | 성공 | - |
| `LSY` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `aran` | `claude/backend-readme-format` | 1이2의조상 | 성공 | - |
| `aran` | `claude/backend-readme-run` | 1이2의조상 | 성공 | - |
| `aran` | `claude/prediction-doc` | 1이2의조상 | 성공 | - |
| `aran` | `claude/project-thread-0ygbs3` | 1이2의조상 | 성공 | - |
| `aran` | `claude/project-thread-onixak` | 1이2의조상 | 성공 | - |
| `aran` | `claude/step2-api-restx` | 1이2의조상 | 성공 | - |
| `aran` | `claude/step2-frontend` | 1이2의조상 | 성공 | - |
| `aran` | `claude/step2-frontend-main` | 1이2의조상 | 성공 | - |
| `aran` | `jinu829` | 1이2의조상 | 성공 | - |
| `aran` | `main` | 1이2의조상 | 성공 | - |
| `aran` | `revert-5-claude/step2-frontend` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-format` | `claude/backend-readme-run` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-format` | `claude/prediction-doc` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-format` | `claude/project-thread-0ygbs3` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-format` | `claude/project-thread-onixak` | 2가1의조상 | 성공 | - |
| `claude/backend-readme-format` | `claude/step2-api-restx` | 분기 | 충돌 | backend/app.py |
| `claude/backend-readme-format` | `claude/step2-frontend` | 분기 | 충돌 | backend/app.py |
| `claude/backend-readme-format` | `claude/step2-frontend-main` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-format` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/backend-readme-format` | `main` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-format` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `claude/backend-readme-run` | `claude/prediction-doc` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-run` | `claude/project-thread-0ygbs3` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-run` | `claude/project-thread-onixak` | 2가1의조상 | 성공 | - |
| `claude/backend-readme-run` | `claude/step2-api-restx` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/backend-readme-run` | `claude/step2-frontend` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/backend-readme-run` | `claude/step2-frontend-main` | 2가1의조상 | 성공 | - |
| `claude/backend-readme-run` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/backend-readme-run` | `main` | 1이2의조상 | 성공 | - |
| `claude/backend-readme-run` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `claude/prediction-doc` | `claude/project-thread-0ygbs3` | 분기 | 성공 | - |
| `claude/prediction-doc` | `claude/project-thread-onixak` | 2가1의조상 | 성공 | - |
| `claude/prediction-doc` | `claude/step2-api-restx` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/prediction-doc` | `claude/step2-frontend` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/prediction-doc` | `claude/step2-frontend-main` | 2가1의조상 | 성공 | - |
| `claude/prediction-doc` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/prediction-doc` | `main` | 1이2의조상 | 성공 | - |
| `claude/prediction-doc` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `claude/project-thread-0ygbs3` | `claude/project-thread-onixak` | 2가1의조상 | 성공 | - |
| `claude/project-thread-0ygbs3` | `claude/step2-api-restx` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/project-thread-0ygbs3` | `claude/step2-frontend` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/project-thread-0ygbs3` | `claude/step2-frontend-main` | 2가1의조상 | 성공 | - |
| `claude/project-thread-0ygbs3` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/project-thread-0ygbs3` | `main` | 1이2의조상 | 성공 | - |
| `claude/project-thread-0ygbs3` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `claude/project-thread-onixak` | `claude/step2-api-restx` | 분기 | 충돌 | backend/app.py |
| `claude/project-thread-onixak` | `claude/step2-frontend` | 분기 | 충돌 | backend/app.py |
| `claude/project-thread-onixak` | `claude/step2-frontend-main` | 1이2의조상 | 성공 | - |
| `claude/project-thread-onixak` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/project-thread-onixak` | `main` | 1이2의조상 | 성공 | - |
| `claude/project-thread-onixak` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `claude/step2-api-restx` | `claude/step2-frontend` | 2가1의조상 | 성공 | - |
| `claude/step2-api-restx` | `claude/step2-frontend-main` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/step2-api-restx` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/step2-api-restx` | `main` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/step2-api-restx` | `revert-5-claude/step2-frontend` | 1이2의조상 | 성공 | - |
| `claude/step2-frontend` | `claude/step2-frontend-main` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/step2-frontend` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/step2-frontend` | `main` | 분기 | 충돌 | backend/app.py, frontend/README.md |
| `claude/step2-frontend` | `revert-5-claude/step2-frontend` | 1이2의조상 | 성공 | - |
| `claude/step2-frontend-main` | `jinu829` | 2가1의조상 | 성공 | - |
| `claude/step2-frontend-main` | `main` | 1이2의조상 | 성공 | - |
| `claude/step2-frontend-main` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
| `jinu829` | `main` | 1이2의조상 | 성공 | - |
| `jinu829` | `revert-5-claude/step2-frontend` | 1이2의조상 | 성공 | - |
| `main` | `revert-5-claude/step2-frontend` | 분기 | 성공 | - |
