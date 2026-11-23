# A Step3 로컬 구현·검증 기록

이 문서는 2026-11-14의 최초 구현 기록이다. 이후 팀 브랜치 호환 수정·최신 테스트는 [2026-11-15 검증 기록](A_STEP3_COMPATIBILITY_VALIDATION_20261115.md)을 따른다.

검토 기준은 Project6 설명서의 Step3와 팀 공통개발 규격 v1.1의 일정·평가·인터페이스다. 두 실제 PDF를 다시 읽어 원문 요구와 구현 선택을 구분했다. 이 파일은 로컬 코드 검증 기록이며 팀 전체 Step3 완료나 실제 모델 성능을 주장하지 않는다.

## 실행 환경과 결과

2026-11-14, Windows, Python3.14.6의 기존 로컬 환경에서 실행했다. 새 의존성 설치·데이터 다운로드·GitHub 작업은 수행하지 않았다.

`python -B -X utf8 -m unittest discover -s tests -v` 결과 **167개 PASS**, 실패·오류·skip0이다.

| 구분 | 테스트 수 | 확인 내용 |
|---|---:|---|
| 기존 Step2 | 114 | 기존 데이터·호환·bank·예측·M1·평가·CLI 계약 회귀 |
| Step3 일정 | 13 | 연구 수량·노출·Reference 미노출·7계획·재해시 의미 오류·실노출 순서 |
| Step3 MIA | 14 | S1/S2 연구 표본·명시적 mock·클래스 대응·고정 명단·점수·동률 ROC·CSV/JSON 대조 |
| Step3 지표 | 16 | 손계산 TV/음수 Reduction·Reference 고정·모든 문맥·coverage·확률·비용·수치 경계 |
| 공개 함수·CLI 통합 | 7 | 중첩 설정·추가 정책·노출 CLI·양 Reference 평가·읽는 중 입력 변경·연구 메모리 축소 거부 |
| M3 예측 비교 | 3 | 동일 예측 통과·확률/메모리 불일치 거부·고정 atol/rtol |

## 실제 준비 자료 검증

기존 실제 CIFAR-10/SVHN × seed21/42 × S1/S2의8조건을 기본 A와 새 API 호환 메모리 정책으로 각각 준비한16개 입력에서:

- 일정은 모두 Original/Reference200Step, E500개 각각4회, Reference Episode0회였다.
- 대응8조건의 기본 A·backend 프로필은 메모리 선정이 달라도 동일한 Base/Episode를 사용하여 배치 묶음이 같았다.
- MIA는 S1에서500/500, S2에서클래스3의200/200 표본을 생성·재검증했다.
- 대응 프로필의 MIA 표본 ID는 모두 같고, 준비 파일은 변경되지 않았다.

이 검사는 실제 준비 자료로 계획·표본을 만든 증거다. CNN을 학습하거나 실제 노출 로그를 수집한 증거는 아니다.

## 실행 예제와 교차 검토

새 mock 생성기로 전체 준비·네 코호트·세 모델/추가 Reference 확률을 생성했다. build-schedule → prepare-mia → evaluate의 실제 CLI 연결과 추가 정책별 지표 분리를 확인했다. 합성 노출 로그 검사는 mock에서만 수행하고 실제 학습으로 표시하지 않았다.

교차 검토에서 발견한 다음 경계를 보완하고 회귀 검사를 추가했다.

- 해시를 다시 계산한 잘못된 Reference 계획이나 mock→research 사칭도 일정 로더가 거부한다.
- 연구 준비의 메모리 명단을1행으로 줄이고 해시를 갱신해도 거부한다.
- 준비 파일이 초기 검사 후 읽는 중 바뀌면 최종 바이트 해시 대조에서 거부한다.
- MIA CSV를 변경하고 sidecar 해시까지 갱신해도 JSON 명단의 실제 내용·순서와 다르면 거부한다.
- 요청한 추가 Reference를 누락하면 자동 생략하지 않는다. 동일 before/after를 정책별로 고정한 Reference에 따로 비교한다.

## 남은 공동 검증

실제 B의 같은 Base 초기화·학습·M2 FT·M3 Replay, 실제 exposure_log, 모델/Optimizer/난수 복원, 저장 체크포인트 시점·용량·비용, C의 자원 등록·작업 처리, D의 화면 대조는 별도 증거가 필요하다. 예측이 일치해도 실제 상태 복원이나 학습 출처를 인증했다고 표시하지 않는다.

Parquet 실제 읽기는 기존 환경에 엔진이 없어 미실행이며 JSON/JSONL로 검증했다. Holdout 정답은 읽지 않았고 최종 Holdout 평가를 Step3에 넣지 않았다. 모델 성능 향상이나 공격 성능을 미리 가정하지 않는다.

작성자 PC의 상세 로그는 로컬 `a_step3_local_20261114/unit_tests_final.log`, `schedule_checks/results.json`, `mia_checks/results.json`에 있다. 실제 데이터·산출물·로그는 새 clone에 포함되지 않는다. 재현 명령은 [Step3 실행 안내](A_STEP3_GUIDE.md)를 따른다.
