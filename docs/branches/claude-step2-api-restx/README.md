# claude/step2-api-restx 브랜치 사용 안내

검토 기준 commit: `7850466d8fb157bd29dbc0191995bcfd34ba934c`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/7850466d8fb157bd29dbc0191995bcfd34ba934c). 검토일:2026-11-15.

## 역할과 구동 판정

**Step2 CNN·Memory Bank·M1 API와 화면**. Step2 계산 코드와 /predictions를 포함한다. Step3 history.py는 없다.

기본 검사: **PASS — 준비된 검토 환경의 해당 기본 시작·API 경로**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: `/`, `/predictions`.

## 동작 원리

Step1의 분할·삭제 요청을 입력으로 CNN을 Base에서 학습하고 특징을 고정한 Memory Bank를 만든다. 이미지 API에서 CNN/kNN/결합 확률을 계산하며 M1은 Episode 메모리만 제거한다.

## 기존 문서에 기반한 설명

- [backend/README.md](https://github.com/web-based-system/web-based-system/blob/7850466d8fb157bd29dbc0191995bcfd34ba934c/backend/README.md): Backend (Flask + flask-restx)
- [backend/STEP1_BACKEND_README.md](https://github.com/web-based-system/web-based-system/blob/7850466d8fb157bd29dbc0191995bcfd34ba934c/backend/STEP1_BACKEND_README.md): Step 1 백엔드 (처음부터 다시, 작게)
- [data_pipeline/README.md](https://github.com/web-based-system/web-based-system/blob/7850466d8fb157bd29dbc0191995bcfd34ba934c/data_pipeline/README.md): Project 6 — 데이터 준비 및 검증
- [frontend/README.md](https://github.com/web-based-system/web-based-system/blob/7850466d8fb157bd29dbc0191995bcfd34ba934c/frontend/README.md): 프론트엔드 (Flask render_template 화면)

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. 공통 준비 절차로 raw·requirements를 준비하고 python backend/app.py를 실행한다.
2. /에서 split ID와 deletion_request_id를 만든다.
3. /predictions에서 삭제 요청으로 Base 모델을 학습하고 job 성공 후 model_id를 확인한다.
4. 이미지의 CNN/kNN/결합 확률과 이웃을 확인하고 M1을 실행해 전후를 비교한다.
5. Step3 API·history.py가 없으므로 학습 이력은 이 분기에서 실행하지 않는다. A 파일 연결은 별도 KIM 프로젝트에서 수행한다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

현재 A의 canonical ID·JSONL과 API의 source ID·NPZ를 명시적으로 연결해야 한다. API의 소수4자리 출력은 평가 입력 정밀도를 충족하지 않을 수 있다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)
