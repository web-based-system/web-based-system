# A Step2 브랜치 호환 검증 (2026-11-14)

## 대상과 범위

KIMJUNHYUK의 기존 A 코드에 명시적 호환 계층을 추가했다. 상대 모델 코드는 claude/step2-api-restx의 `3eadf968d99c12864a141b481978f818ab8d90c0`, LSY 입력은 `30d92a7c13e9c86ff2b875a7adfa0d89ccdce872`의 실제 CSV 생성 함수를 기준으로 검사했다. 외부 코드를 현재 A 모델로 복제하지 않고 별도 복사본에서 읽었다.

Python3.14.6, numpy2.5.4, torch2.15.0+cpu, torchvision0.29.2+cpu의 기존 환경을 사용했다. 모델 학습·데이터 다운로드는 수행하지 않았다. 체크포인트는 명시적 mock으로 생성한 미학습 모델이며 모델 품질의 증거가 아니다.

## 단위·회귀 검사

`python -B -X utf8 -m unittest discover -s tests -v` 결과 **114개 PASS**, 실패·오류·skip0이다.

| 검사 | 개수 | 핵심 확인 |
|---|---:|---|
| 기존 A Step2 | 76 | 데이터/메모리/예측/M1/지표/CLI 기존 계약 유지 |
| 출처·데이터 선정 호환 | 9 | NumPy 선정 순서, LSY 실제 ID·Episode 보존, Holdout 정답 접근 없음 |
| NPZ 입력·확률 평가 | 14 | dtype/shape/키/ID/라벨/coverage/전후 확률/정책 바인딩·출력 보호 |
| 외부 모델 내보내기 | 8 | 실제 forward, 단일 정규화, 전후 불변, 기존 A 평가와 연결 |
| 검색 프로필 | 7 | 기본 ID 동률 유지, backend 행 순서·float32, 자기 제외, 잘못된 이웃·반올림·overflow 거부 |

재현 명령과 파일 역할은 [호환 안내](A_STEP2_BRANCH_COMPATIBILITY.md)에 있다. 미래 환경의 테스트 결과를 보장하는 기록은 아니다.

## 실제 8조건 선정 비교

CIFAR-10/SVHN × seed21/42 × S1/S2의 기존 실제 CSV를 읽어 새 `backend_numpy_v1` 준비를 만들었다. 상대 브랜치의 원래 memory_bank.build를 호출하되 선택 비교에서는 특징 추출만 stub으로 대체했다. **8조건 전부 Base1000+Episode500의 ID·라벨·role·행 순서가 완전히 일치**했다.

이와 별도로 기본 프로필을 생략한 기존 준비 출력은 각 조건의 여섯 파일 모두 이전2026-11-13 자료와 바이트가 같았다. 기본 실험을 새 정책으로 덮어쓴 것이 아니다.

LSY의 실제 splits.generate/deletions.generate 함수에는 합성 라벨을 공급해 seed21/42×S1/S2의 네 export를 만들고 A로 읽었다. 네 조건 모두 원본 Episode ID를 그대로 보존했다. 이는 공식 데이터의 LSY 분할 재현 검증이나 DB 출처 인증을 뜻하지 않는다.

## 실제 팀 CNN 연결과 전체 CLI 검증

상대 브랜치의 실제 SpecCNN과 기존 공식 CIFAR-10 이미지를 사용했다. 미학습 mock checkpoint를 하나 만들고 상대 memory_bank.build로 실제 특징1500개를 추출했다. A 준비 파일의 정확한 선정 명단과 일치하는지 변환 계층이 확인했다.

| CLI 작업 | 결과 |
|---|---|
| prepare | 기존 seed21/S1 CSV를 읽어 backend 정책 준비 PASS |
| export-backend | 평가14,000개를 실제 CPU CNN으로 추론·내보내기 PASS |
| evaluate | canonical JSONL을 기존 A 지표 평가기에 입력 PASS |
| validate-predictions + query features | 전체14,000개 최근접·투표·자기 제외 독립 재계산 PASS |
| evaluate-backend before | 실제 팀 predict_many로 저장한 전단계 NPZ2500개 확률 평가 PASS |
| evaluate-backend after | 삭제 후 bank와 후단계 NPZ2500개 확률 평가 PASS |

전체 내보내기의 코호트는 forget500, retain9500, validation2000, public_test2000이다. 원래 bank는 Base1000+Episode500, 삭제 후는 Base1000+Episode0이며 남은 특징은 그대로였다. 준비 원본 파일도 변경되지 않았다.

저장된 M1 형식의 두 코호트(episode/public_test)는 원래 팀 memory_bank.predict_many를 직접 실행하여 만들었다. before/after NPZ는 확률 전용 범위로 정상 평가됐고, 보고서의 S2-06/S2-07 BLOCKED는 의도대로 유지되었다. 없는 이웃·출처 증거를 추가한 것처럼 처리하지 않았다.

작은 전체 코호트 테스트에서도 실제 팀 CNN 정의를 외부 로드했다. 원래 B cnn.predict와 A 내보내기의 모델 확률 차이는 최대7.45e-9로 허용 오차1e-6 이내였다. 정규화를 두 번 적용하지 않았음을 함께 확인했다.

## 소스·운영 범위

최종 코드와 다른 원격5브랜치(main/jinu829/aran/LSY/claude/step2-api-restx)의 `git merge-tree` 검사는 모두 텍스트 충돌 없이 통과했다. 새 Step2 API와의 임시 병합 결과를 별도 폴더에 추출해 테스트114개를 다시 통과했고, 루트 화면·docs·Swagger·데이터셋 목록의 HTTP200 및 Step2 모델/작업/예측 경로 등록을 확인했다. 실제 브랜치에는 상대 구현을 병합하지 않았다. 이 검사는 상대의 모든 오류 경로·전체 웹 흐름 완성을 보장하지 않는다.

- 기존 여섯 개 해시 대상 Step1 소스와 requirements는 변경하지 않았다. 기존 backend/app.py는 문서 경로 주석만 바꾸어 AST가 같다.
- 상대 API의 M1 실패 후 재시도 문제·LSY DB 초기화·aran 누락 import·UI 구현은 이번 A 호환 계층의 수정 범위 밖이다.
- Parquet 실제 엔진은 설치하지 않아 실파일 검사는 여전히 미실행이다. JSONL 및 NPZ 경로를 사용했다.
- 실제 학습 체크포인트의 성능·학습 출처·C DB 자원 등록과 최종 연구 Step2 전체 완료는 별도 증거가 필요하다.
- 실제 데이터·체크포인트·큰 예측 파일·로컬 로그는 저장소에 올리지 않는다. 소스·설정 예제·문서·테스트만 공유한다.

작성자 PC의 상세 로그는 `a_compat_20261114/validation/unit_tests_final.log`, `validation/full_cli/result.json`, `validation/actual_backend_export/actual_backend_export_result.json`, `validation/merge_compatibility.json`, `validation/merged_unit_tests.log`, `data_checks/results.json`에 보관했다. 이 경로는 로컬 검증 기록이며 새 clone에 포함되는 자료가 아니다.
