# B 공통 Step2 파일을 A에서 읽는 설정

`before.json`과`after.json`은 B-STEP2의 `B_Step2/` 파일 모듈을 위한 연구 형식 예제다. `replace` 값은 실제 B checkpoint/run_result의 식별자로 바꾸고 dataset/seed/scenario/run_mode/출처 프로필을 준비 폴더와 맞춘다. 예제 ID가 실제 등록을 증명하지 않는다.

- B 기본 자료는 `memory_selection_policy=a_python_v1`이다. 기존 main NPZ용 backend_numpy_v1으로 바꾸지 않는다.
- B의 모델/체크포인트/feature ID와 bank ID를 보존한다. M1 후 새 experiment/bank ID를 사용하지만 CNN 상태의 phase=base, step=950와 model/checkpoint ID는 같을 수 있다.
- `--backend-dir`는 `base_cnn.py`를 담는 B의 ml 폴더다. JSON bank에는 canonical_v1, BaseCNN에는 b_step2_base_cnn_v1을 명시한다.
- 전체 checkpoint와 bank의 파일 해시가 연결되어 있으면 원래 base.pt 또는 바이트가 같은 after_m1.pt를 사용한다. 같은 tensor의 다른 직렬화 파일은 SHA가 달라 거부될 수 있다.

실행 순서와 실제 남은 B/C/D 문제는 [A Step2 수정·사용 안내](../../docs/A_STEP2_FIXES_20261116/README.md)를 따른다. 기존 main NPZ 설정·CLI 기본 동작은 그대로다.
