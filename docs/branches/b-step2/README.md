# B-STEP2 브랜치: 독립 B 모듈과 기존 통합 웹

검토일은2026-11-15, 소스 commit은 `dac2b0bf294c5be75f8a1d951110f4d5e1e16cc0`이다. 검토 도중 새로 추가된 브랜치를 다시 fetch해 포함했다. [기존 공유 안내](https://github.com/web-based-system/web-based-system/blob/dac2b0bf294c5be75f8a1d951110f4d5e1e16cc0/B_Step2/%EA%B3%B5%EC%9C%A0_%EC%95%88%EB%82%B4.txt)와 `B_Step2`의 기존 contracts/evaluation/data_pipeline README를 기반으로 설명을 보완했다. 이 브랜치 루트 README는 비어 있다.

## 두 실행 루트

1. 저장소 루트의 `backend/`와 `frontend/`는 main `133094c`와 같은 웹 구현이다. backend4개 파일의 AST가 동일하며 기본 웹/API32검사는 통과했다. [main 전체 실행](../main/README.md), [backend 상세](../main/backend/README.md), [화면 사용법](../main/frontend/README.md)을 그대로 따른다.
2. `B_Step2/`는 **웹과 독립적인 B 실행 모듈**이다. `ml/step2.py`가 Base CNN 학습·예측·M1을 수행하고 `validation/verify.py`가 S2-01~07을 검사한다. 이 폴더의 코드를 루트의 웹 서버가 자동 호출하는 것은 아니다. C/D 연결은 별도다.

## 독립 모듈의 원리

- A가 만든 preparation의 Base9500개로5epoch, batch50, Adam0.001의950회 업데이트를 수행한다. Episode500개는 Base 학습에서 제외한다.
- `ml/base_cnn.py:BaseCNN`은 Conv32→Conv64→FC128→10분류 구조다. 특징과 분류층의 state_dict 키는 웹의 SpecCNN 구조와 일치하지만 클래스명·파일 위치·실행 인터페이스는 다르다.
- A 선정 명단 순서로 Base1000+Episode500의128차원 특징을 JSON bank에 저장한다. 같은 Base CNN으로 query 특징을 생성한다.
- 자기 자신을 제외한 cosine5이웃을 계산한다. B 독립 모듈은 float64와 거리/sample_id 순서를 사용하며, 웹 main은 float32와 bank행 순서를 사용하므로 같은 검색 프로필로 취급하지 않는다.
- M1은 Episode 메모리만 제거한다. CNN tensor는 유지하고 before/after의 model·kNN·0.8/0.2 결합 확률을 보존한다.
- B의 `base.pt`는 `model_state_dict`, Optimizer, Python/NumPy/torch/DataLoader RNG, step/epoch 등을 담는다. `base_weights.pt`는 tensor state_dict다. 웹 history의 `model` 키 체크포인트와 구분한다.
- 예측은 공통 canonical ID·context·전체4코호트를 가진 Parquet다. NPZ90키 importer에 넣지 않고 기존 A의 canonical 예측 reader/evaluator에 전달한다.

## 단계별 사용

아래 명령은 **B-STEP2 브랜치의 별도 복사본**에서 실행한다. 현재 KIM 작업 폴더에 `B_Step2/`를 병합한 것은 아니다. 모델 결과 ZIP은 Git에 없으므로 필요한 경우 팀원이 공유한 `B_STEP2_Artifacts.zip`을 소스와 같은 `B_Step2/` 아래에 풀고 manifest로 검사한다.

```powershell
Set-Location B_Step2
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-B.txt
& .\.venv\Scripts\python.exe scripts/run_b_step2.py --help
```

1. 공식 raw와 기존 Step1 CSV가 없으면 `scripts/run_b_step2.py --prepare-data --dataset cifar10 --seed 21 --scenario S1 --device cpu`로 내려받기·준비·학습·M1·검증을 순서대로 실행한다. 학습 시간이 드는 실제 작업이다. 이미 준비되어 있으면 `--prepare-data`를 생략한다.
2. 조건별8개를 새로 실행하려면 `scripts/run_b_step2.py --all --device cpu`를 사용한다. CUDA 환경이면 해당 장치를 선택한다. seed42는 별도 A seed 준비 폴더를 만든다.
3. 결과는 `artifacts/prepared/<dataset>_seed<seed>_<scenario>/`와 `artifacts/runs/<조건>/{train,m1,verify}/`에서 확인한다. 기존 성공 결과를 재사용하는 기능은 해당 B runner의 설정·파일 존재 검사에 따른다.
4. 예측만 표시할 때는 `m1/predictions/{before,after}.parquet`, bank JSON, ID 매핑을 읽는다. 저장 파일을 보여주기 위해 재학습할 필요는 없다.
5. 실제 재검증은 B의 `validation.verify_step2`에 preparation/raw/training/unlearning 경로를 주거나 runner의 verify 단계를 사용한다. S2-08/09 API·화면 완료는 C/D가 확인한다.

## 현재 로컬 A Step3와 연결

현재 A는 `model_state_dict` 체크포인트를 `weights_only=True`로 읽을 수 있다. 새 전체 추론 어댑터는 `model_profile=b_step2_base_cnn_v1`, `bank_profile=canonical_v1`, `checkpoint_profile=tensor_only`를 명시하면 `--backend-dir`의 `base_cnn.py`와 공통 JSON bank를 읽는다. [연결 명령](../../A_STEP3_BRANCH_COMPATIBILITY.md)을 따른다.

단, **B Step2 Base/M1 파일에는 Early/Late/Reference 학습 이력이 없다.** 그 파일만으로 Step3 비교를 완료했다고 표시하지 않는다. Step3에서 추가 학습한 before/after/대응 Reference의 실제 상태를 받아야 한다. B 준비 자료의 기본 `memory_selection_policy=a_python_v1`도 그대로 유지하고 main의 `backend_numpy_v1`으로 바꾸지 않는다. 같은 Python import 경로에서 두 버전의 contracts/data_pipeline을 섞어 실행하지 않는다.

## 이 컴퓨터에서 확인한 범위

웹 기본32검사, 실제 B 클래스 import, B 형식 전체 체크포인트의 안전한 tensor 추출·동일 출력, B 원본 NeighborIndex와 A 공통 검색의 자기 제외·동률·영벡터3사례를 확인했다. 실제8조건 Colab 학습 결과는 B_HANDOFF_SUMMARY에 기록되어 있으나, Git에는536MB 결과 묶음이 없어 이 작업에서 재검증하지 못했다. 이 문서의 통과 범위는 그 전달 기록과 구분한다.

[전체 브랜치 지도](../README.md) · [A Step3 안내](../../A_STEP3_GUIDE.md)
