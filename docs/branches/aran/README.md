# aran 브랜치 사용 안내

검토 기준 commit: `4b27ea539081e75bcb9ead66fb99ca08a38cd15d`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/4b27ea539081e75bcb9ead66fb99ca08a38cd15d). 검토일:2026-11-15.

## 역할과 구동 판정

**과거 공통 데이터 파이프라인·미연결 서버**. 데이터 파이프라인은 있으나 앱이 없는 datasets/deletions/splits를 import한다.

기본 검사: **FAIL — 누락 모듈로 시작 중단**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: `/`.

## 동작 원리

현재 data_pipeline의 공통 CSV와 이전 API 모듈 이름이 섞여 있는 상태다. 누락 import로 서버 초기화가 중단되므로 CSV 생성 기능과 서버 구동을 분리해 판단한다.

## 기존 문서에 기반한 설명

- [data_pipeline/README.md](https://github.com/web-based-system/web-based-system/blob/4b27ea539081e75bcb9ead66fb99ca08a38cd15d/data_pipeline/README.md): Project 6 — 데이터 준비 및 검증

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. data_pipeline/README의 원본 다운로드·분할·Episode 생성 규칙을 확인한다.
2. backend/app.py가 datasets/deletions/splits를 import하지만 이 모듈이 없어 서버 시작이 실패하는 상태를 확인한다.
3. 이 분기의 requirements와 루트 README는 사실상 비어 있으므로 신규 서버 설치 절차가 완성됐다고 설명하지 않는다.
4. 이미 생성된 공통 CSV는 별도 KIM 프로젝트의 pipeline_v1 준비 계층에서 해시·ID·수량을 검증해 읽는다.
5. A 어댑터 추가와 이 서버의 누락 모듈 복구는 다른 작업으로 관리한다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

누락 import로 기본 실행이 실패한다. 템플릿 기본 위치도 실제 frontend/templates와 맞지 않으므로 import만 복구해도 화면 경로 검토가 필요하다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)
