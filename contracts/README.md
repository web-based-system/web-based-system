# A Step 2 공통 계약과 Step 1 호환 경계

> Step3 추가 계약은 [STEP3.md](STEP3.md)다. Step2의 기존 설정·파일·함수는 유지하며, 새 일정/실노출/MIA/Reference 비교 진입점은 별도 모듈에 둔다.

`step2.py`는 상수, 설정 검사, `ProjectError`, SHA-256, 배타적 파일 생성, 필수 artifact 해시 검사, progress/RunResult 도우미를 제공한다. 표준 라이브러리만 필요하고 네트워크·Flask·DB를 사용하지 않는다. 팀 규격 v1.1의 A 작업에 추가 적용하며 기존 API/CSV 형식을 자동 마이그레이션하지 않는다.

## 설정·실행 계약

필수 config는 schema_version="1.1", run_mode=mock/research, dataset_id=cifar10/svhn, dataset_version=v1, seed=정수21/42, scenario=S1/S2다. class_names는 정확한 등록 순서로 정규화한다. S2 target_class=3, 특징 차원128, 확률 오차1e-6은 고정이다. 추가 키를 보존하되 mock 수량 override를 research에서 사용하면 거부한다.

작업 함수는 `prepare_data(config,inputs,output_dir,on_progress)`와 `evaluate(...)`다. inputs의 실제 경로는 호출자(C 또는 로컬 CLI)가 지정한다. 출력 경로를 input ID로 오인하지 않는다. progress는 stage/current/total/unit 객체이고, 결과는 artifacts의 kind/path와 실제 elapsed_seconds/gradient_updates를 담은 dict다. A는 Gradient Update를 하지 않으므로 그 횟수는 0이다. 산출물이 생성되지 않은 성공 결과를 반환하지 않는다.

JSON은 UTF-8, 정렬된 키, 유한한 값만 저장한다. CSV는 UTF-8/BOM없음, 명시한 열 순서, CRLF다. None은 빈 CSV 셀이다. 경로 이탈·기존 artifact 덮어쓰기는 실패한다. config가 미리 있는 작업 폴더 자체는 허용하지만 같은 출력 파일은 재사용하지 않는다.

## ID와 파일 호환

| 항목 | 기존 Step 1 | 새 A Step 2 |
| --- | --- | --- |
| sample_id | `cifar10_train_000123` | `cifar10_v1_train_000123` |
| 분할 CSV | dataset/source/seed 포함 기존6열 | 기존 입력 유지, 새 sample_id_map.csv에 version 포함 매핑 |
| 라벨 CSV | source metadata 포함5열 | 평가용 eval_set,sample_id,label 별도 출력 |
| 요청 ID | `cifar10_seed21_S1` | `del_` + canonical 설정·Episode 해시16자리 |
| split ID | 기존 API의 legacy ID 해시 | version 포함 canonical ID 해시, source_split_id 별도 보존 |

기존 CSV·ID·Manifest를 변경하지 않는다. 새 sample_id_map.csv는 sample_id,source_sample_id,dataset_id,dataset_version,source_split,source_index,split 순서다. B의 로더는 두 ID를 매핑으로 해석한다. 기존 HTTP API는 새 ID를 자동 해석하지 않으며 source 별칭 또는 C의 새 등록이 필요하다.

새 split hash는 `{"config":{"dataset_id", "dataset_version", "seed", "sizes_per_class"},"assignments":sorted((canonical_id,split))}`의 canonical JSON SHA-256이다. 삭제 요청 hash는 dataset/version/split_id/seed/scenario/target_class 설정과 정렬 Episode ID를 해시한다. canonical JSON은 `sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False`다. 전체 해시도 metadata에 보존한다. `memory_selection_hash`는 저장 순서의 선정 row list를 같은 방식으로 해시한다.

## 메모리 bank 어댑터

```python
bank = {
    "schema_version": "1.1", "run_mode": "research",
    "bank_id": registered_bank_id,
    "feature_pipeline_id": registered_frozen_base_feature_id,
    "class_names": dataset_class_names,
    "entries": [
        {"sample_id": sample_id, "class_id": 3, "role": "base",
         "feature_vector": vector_128_finite_floats}
    ]
}
```

실제 entries는 1,500개(M1 후 1,000개)이며 위 코드는 구조만 보여 준다. feature_vector는 128개 유한 실수이고 role은 소문자 base/episode다. ID·라벨·role은 A 선정 CSV와 정확히 일치해야 한다. 선정 CSV에 합성 특징을 넣어 실제 추출 결과인 것처럼 사용하지 않는다.

bank와 쿼리에 같은 feature_pipeline_id의 고정 Base 특징을 사용한다. M1 후에는 새 bank_id를 발급하고 이전 full bank를 보존한다. Base ID·라벨·특징은 바꾸지 않는다. 체크포인트 tensor가 같다면 파일의 부가 metadata는 달라도 된다.

## 예측 레코드

한 레코드에 세 종류의 확률을 담는다. 필수 키는 다음과 같다.

| 구분 | 필드 |
| --- | --- |
| 계약 | schema_version,run_mode |
| 모델 문맥 | experiment_id,model_id,checkpoint_id,phase,step |
| 입력 | sample_id,eval_set,modality="image",class_names |
| 메모리 | memory_bank_id,feature_pipeline_id |
| 확률 | model_probs,knn_probs,combined_probs |
| 검색 | neighbor_ids,neighbor_distances |

필드명은 위 영문을 그대로 사용한다. 확률 배열은 클래스 0~9 순서의 유한한 0~1 실수 10개이며 합은 1이다. combined는 0.8*model+0.2*knn이다. 선택적인 cnn_probs가 있으면 model_probs와 같아야 한다. neighbor는 자기 ID를 제외하고 k=min(5,후보 수), cosine 거리순·동률 ID순으로 정렬한다. knn_probs는 선택된 이웃의 균등 투표다. 실제 최근접성을 재계산하려면 query_features를 별도로 제공한다.

실제 B/C의 파일은 위 영문 키를 그대로 사용한다. 연구용 모델/체크포인트/bank/feature/experiment 자원 UUID의 발급·등록 검증은 C의 책임이다. 이 A 검증기는 문자열 존재와 설정·파일 사이의 일치를 검사하며 모든 UUID 형식·등록 DB를 검증하지는 않는다. `config`의 지정 ID는 파일의 실제 문맥과 대조한다.

## 오류와 예제

실패는 `ProjectError(code,message,details)`다. 주요 code는 INVALID_CONFIG,UNSUPPORTED_SCHEMA,NOT_FOUND,CONFLICT,VALIDATION_FAILED,DEPENDENCY_MISSING,RUN_FAILED다. CLI는 `{"error":{"code":...,"message":...,"details":...}}`와 종료코드1, 성공은 RunResult JSON과 종료코드0을 반환한다. 일부 출력 후 실패한 폴더를 자동 삭제하지 않는다.

작은 예제는 [fixtures/step2](../fixtures/step2/README.md), 전체 흐름은 [A Step 2 안내](../docs/A_STEP2_GUIDE.md)를 참고한다. B의 실제 모델이 없을 때 예제 결과를 연구 완료로 승격하지 않는다.

## 명시적 호환 프로필

config.source_profile은 pipeline_v1(기본)/lsy_step1, memory_selection_policy는 a_python_v1(기본)/backend_numpy_v1이다. 준비 metadata·호출 설정·bank의 해당 값은 생략 기본값까지 일치해야 한다. 다른 정책을 같은 결과로 표시하지 않는다.

bank.neighbor_policy가 없으면 기존 distance_sample_id_v1 규칙이다. backend_numpy_v1이면 float32 계산·bank 행 순서 동률·자기 제외 후5개를 사용하고 API 반올림은 하지 않는다. 검증 보고서에 정책과 재계산 여부를 기록한다. 확률 허용 오차는 동일한1e-6이며, float32 norm overflow나 후보 부족은 오류다.

NPZ 확률 전용 기록은 neighbor_ids/distances가 없는 별도 산출물이다. 기존 정식 예측 계약을 충족한다고 표시하지 않는다. [연결 계층 안내](../docs/A_STEP2_BRANCH_COMPATIBILITY.md)에 source ID 변환, SHA 기반 자원 ID, 전체 export와 부분 평가의 차이를 설명했다.

## Step3 일정과 노출 로그 호환

2026-11-15에는 최신 main의 `backend/history.py`와 로컬 A Step3 사이를 연결하는 명시적 프로필을 추가했다. 최근 push된 KIMJUNHYUK Step2의 계약은 그대로 유지한다. 서로 다른 목적의 프로필을 같은 값으로 사용하지 않는다.

| 설정 키 | 기본·지원 값 | 결정하는 대상 |
|---|---|---|
| source_profile | pipeline_v1 / lsy_step1 | 원본 CSV와 source ID 표현 |
| memory_selection_policy | a_python_v1 / backend_numpy_v1 | 메모리 Base 대표 표본 선정 |
| schedule_profile | a_python_v1 / backend_history_numpy_v1 | 학습 배치 묶음의 RNG·내부 순서 |
| exposure_profile | a_v1 / backend_history_v1 | 노출 CSV의 열과 조건별 저장 형태 |

일정·로그를 연결하는 순서는 다음과 같다.

1. 기존 Step2 준비 폴더와 config의 데이터 조건·출처·메모리 정책을 일치시킨다.
2. A가 새 일정을 정할 때는 build-schedule을 사용한다. 이미 팀 backend가 만든 batches.npz가 있다면 import-backend-schedule로 명단·순서까지 검사한다.
3. backend 파일에는 schedule_profile=backend_history_numpy_v1을 명시한다. 기존 A Python 일정으로 조용히 재선정하지 않는다.
4. 다섯 열짜리 backend 노출 로그에는 exposure_profile=backend_history_v1을 지정한다. 네 조건 전체를 검사하고 선택 조건의 결과를 보고한다.
5. 보고서의 학습 실행 출처 미검증 표시는 유지한다. backend의 write_exposure_log는 계획을 CSV로 기록할 수 있어 Gradient Update가 실행됐다는 증거가 아니다.

정확한 JSON·NPZ·CSV 구조, CLI와 실제8조건 검증 범위는 [Step3 추가 계약](STEP3.md)의 다음 절을 따른다. 해시나 명단 일치가 모델 학습·상태 복원·DB 등록의 진위를 인증하는 기능은 아니다.
