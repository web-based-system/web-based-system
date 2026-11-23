# jinu829 브랜치 사용 안내

검토 기준 commit: `fa94ec706b9c9471050fcb94234627e2920bee32`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/fa94ec706b9c9471050fcb94234627e2920bee32). 검토일:2026-11-15.

## 역할과 구동 판정

**이전 Step1 웹/API**. main의 조상이지만 최신 main과 같은 전체 프로그램은 아니다. KIM과 Step1 backend AST만 같다.

기본 검사: **PASS — 준비된 검토 환경의 해당 기본 시작·API 경로**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: `/`.

## 동작 원리

Flask가 공통 data_pipeline CSV를 읽어 split/deletion의 요약과 해시를 SQLite에 등록한다. 화면은 같은 서버의 dataset/split/deletion/image API를 부른다.

## 기존 문서에 기반한 설명

- [data_pipeline/README.md](https://github.com/web-based-system/web-based-system/blob/fa94ec706b9c9471050fcb94234627e2920bee32/data_pipeline/README.md): Project 6 — 데이터 준비 및 검증

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. 공통 준비 절차로 가상환경·requirements·공식 raw를 준비한다.
2. 저장소 루트에서 python backend/app.py로 서버를 켠다.
3. /에서 데이터셋 → 분할 만들기 → S1/S2 삭제 요청 등록 순서로 실행한다.
4. /api/docs에서 dataset/split/deletion/image 응답과 저장한 ID·파일 해시를 확인한다.
5. 모델 학습·M1·Step3는 이 분기의 기능이 아니다. 기존 verifier의 경로 오류·seed42 제약을 별도로 확인한다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

모델 API가 없는 이전 단계이며 현재 main과 전체 코드가 같지 않다. 기존 재현성 verifier의 문자열 경로 오류가 남아 있다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)
