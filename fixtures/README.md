# B Step 1 mock 계약 제안

이 폴더는 팀 공통개발 규격 v1.1 §4.4, §6.1, §9, C01에 근거해 새로 만든 **B 로컬 합성 예제**다. 이전 대화에서 언급한 29개 검증 파일은 인계 ZIP에 없었으므로 그 파일을 복원한 것이 아니다. 2026-11-11 main `769292d`에는 데이터셋·분할·삭제 요청의 여섯 API가 있다. 예측·이력 JSON은 아직 해당 API의 응답이 아니라 B의 독립된 계약 제안이다. `contracts/`, A 소유 `samples.json`, D 화면은 없으며 API 전체 v1.1 이행은 남아 있다. **S1-10 팀 공동 검증 완료를 의미하지 않는다.**

| 파일 | 내용 |
|---|---|
| `experiment_config.json` | B+C 협의용 M1 설정. `operation=unlearn`, `method=M1`, `paired_original` |
| `predictions_before.json` | 합성 CNN·k-NN·결합 예측 20개, M0 |
| `predictions_after_m1.json` | 동일한 CNN 확률·모델·체크포인트, 새 retain-only 메모리, M1 |
| `history.json` | A+B 협의용 Step 0/40/100/160/200 이력. 미계산 지표는 `null/pending` |
| `b_local_inputs.json` | 로컬 검증에만 사용하는 20개 합성 입력·클래스·128차원 벡터. A 소유 `samples.json`의 대체물이 아님 |

위 다섯 JSON 예제는 `schema_version="1.1"`, `run_mode="mock"`을 사용한다. 클래스당 Base 1개와 Episode 1개로 구성하며, mock 메모리는 삭제 전 20개, 삭제 후 10개다. **연구용 1,500→1,000개 메모리나 정식 데이터 분할을 구현·검증한 것이 아니다.** 벡터는 코드로 만든 숫자이며 CNN 특징이나 실제 CIFAR 이미지가 아니다. 분류 확률 역시 실험 측정값이 아니다.

PDF가 지정한 예측 레코드 필드는 그대로 사용했다. 목록의 `items,total,limit,offset` 래퍼, `predicted_labels` 편의 필드(동률은 첫 클래스), `history.json` 내부 레코드 형식, `phase="additional_training"`, demo ID 간 연결은 **이 패키지의 제안**이다. C의 실제 계약과 A의 입력을 확보한 다음 필드/래퍼/enum을 조정해야 한다. 예측 레코드에는 정답을 넣지 않으며 검증용 클래스 정보는 B-local 보조 입력에만 있다.

코사인 거리로 정렬하고 동률이면 `sample_id` 순으로 정렬한다. 자기 자신을 제외한 5개 이웃을 균등 투표하며 결합은 `0.8 * model_probs + 0.2 * knn_probs`다. M1에서는 Episode 이웃이 사라지며 CNN 확률은 정확히 동일하게 유지한다. 실제 CNN 파라미터 불변이나 실제 특징 추출기 실행은 검사하지 않는다.

저장소 루트에서 Python 3으로 실행:

```console
python scripts/verify_b_step1.py
```

표준 라이브러리만 사용하며 모델·데이터 다운로드와 재학습은 없다. 검증 결과는 `artifacts/exp_demo_contract_validation/validation_report.json`에 UTC 시각과 입력 해시를 포함해 저장된다. 깨진 확률, 자기 자신 이웃, 잘못된 거리·투표·결합, M1의 CNN 변화 등을 일부러 넣는 음성 대조 테스트도 실행한다. `python scripts/generate_b_mock_fixtures.py`로 합성 JSON을 결정적으로 다시 만들 수 있다.

팀 통합 시 필요한 확인: A의 실제 class order/sample IDs와 합성 입력 계약, C의 JSON schema/API 응답 및 resource IDs, D의 상태·예측·이력 표시, 전원 모듈에서 fixture 읽기. 그 증거가 모인 뒤 S1-10의 상태를 갱신한다.

`backend_step1_requests.json`은 현재 여섯 API를 호출하는 별도 모의 검증 설정이다. 숫자형 자원 ID는 실행 응답에서 받으며, 검증 스크립트가 임시 DB와 합성 레이블을 사용한다.

현재 백엔드와의 상세 대응 및 검증은 [계약 연결 기록](../ml/docs/BACKEND_CONTRACT_ALIGNMENT.md)을 참고한다.

## A 공통 샘플 추가 (2026-11-11)

`datasets.json`, `samples.json`, `metrics.json`과 `images/`는 A가 제공하는 별도 B/A 연결용 mock 예제다. 클래스당 두 개, 총 20개의 ID와 정답은 기존 `b_local_inputs.json`과 일치한다. 이미지는 합성 색상 PNG이며 공식 이미지가 아니다. `metrics.json`의 Accuracy·Cross-Entropy는 이 정답과 기존 B의 M0/M1 예측 확률에서 다시 계산했다. 이 20개 예제는 전체 데이터 준비용 `SyntheticProvider`의 부분집합이 아니며, 두 mock 원본의 정답·범위를 섞지 않는다.

`python scripts/generate_a_fixtures.py`로 다시 생성하고 `tests/test_a_fixtures.py`로 동일 ID·정답·해시·지표를 확인한다. 실제 API·D 화면에서 사용했다는 증거가 모이기 전까지 S1-10은 미완료다.
