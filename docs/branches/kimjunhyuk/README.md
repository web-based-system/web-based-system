# KIMJUNHYUK 브랜치 사용 안내

검토 기준 commit: `bf6ebdabc5cb192f15714f3abfb023f4860d7f3f`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f). 검토일:2026-11-15.

## 역할과 구동 판정

**A Step2·호환 worker + Step1 웹**. 최신 원격 push는 A Step2까지다. Step3는 현재 로컬의 미커밋 변경이며 이 원격 commit의 일부가 아니다.

기본 검사: **PASS — 준비된 검토 환경의 해당 기본 시작·API 경로**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: `/`.

## 동작 원리

공통 Step1 CSV → canonical ID/메모리 선정 → B의 모델·NPZ 결과 → A의 변환·검증·평가 흐름이다. 이 브랜치의 Flask 앱 자체는 Step1이며 모델 계산은 외부 팀 코드를 읽는 worker로 연결한다.

## 기존 문서에 기반한 설명

- [configs/a_step2/README.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/configs/a_step2/README.md): A Step 2 연구 조건
- [contracts/README.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/contracts/README.md): A Step 2 공통 계약과 Step 1 호환 경계
- [data_pipeline/README.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/data_pipeline/README.md): 데이터 파이프라인: 실행 안내와 재구현 계약
- [docs/STEP1_BACKEND_REFERENCE.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/docs/STEP1_BACKEND_REFERENCE.md): Step 1 Backend 동작 계약과 재구현 설명
- [evaluation/README.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/evaluation/README.md): A Step 2 평가·검증 인터페이스
- [fixtures/step2/README.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/fixtures/step2/README.md): Step 2 합성 계약 예제 — 연구 결과 아님
- [frontend/README.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/frontend/README.md): 프런트엔드 동작 및 재구현 명세
- [README.md](https://github.com/web-based-system/web-based-system/blob/bf6ebdabc5cb192f15714f3abfb023f4860d7f3f/README.md): Project 6 — 데이터 관리 웹 프로그램과 A파트 Step 2

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. 기존 루트 README의 환경·데이터 준비 절차를 따른다. 새 clone에는 raw·모델·가상환경·실험 결과가 포함되지 않는다.
2. scripts/a_step2.py prepare로 조건이 일치하는 A 준비 폴더를 생성한다. 기존 기본 정책과 backend_numpy_v1을 구분한다.
3. Step2 NPZ·외부 CNN을 사용하는 경우 루트의 A Step2 호환 안내에 따라 변환하거나 전체 평가 자료를 내보낸다.
4. 로컬 Step3 명령은 scripts/a_step3.py --help와 Step3 실행 안내를 따른다. 공유 일정과 MIA 명단을 먼저 고정한다.
5. 다른 프로젝트의 원본 산출물은 읽기만 하고 새로운 A 출력 폴더에 결과를 저장한다. 이 Flask 앱에서 /experiments가 열리는 것으로 설명하지 않는다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

원격 Step2의 최신 내용과 로컬 Step3를 구분한다. 실제 모델 학습·상태 복원·서버 통합 완료는 A 단위 검사 통과와 별개다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)
