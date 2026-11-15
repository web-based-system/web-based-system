# A Step 2 연구 조건

8개 JSON은 CIFAR-10/SVHN × seed21/42 × S1/S2다. 새 A 준비·검증 함수에서 사용하며 기존 API의 입력 형식을 바꾸지 않는다. CLI가 operation을 명령에 맞춰 설정해 실행 폴더에 보존한다.

21은 기존 Step 1 data 루트, 42는 별도로 생성한 seed42_data를 지정한다. seed21 파일에 seed42 config를 적용하면 혼합 시드 오류로 거부한다. `seed-data` 명령은 해당 config의 seed로 두 데이터셋을 함께 생성한다.

모델 결과를 연결할 때 실제 experiment_id/model_id/checkpoint_id/memory_bank_id/feature_pipeline_id를 추가하면 파일과 대조한다. 삭제 후 평가의 `memory_state`는 retain_only다. UUID 발급·등록은 C가 담당한다. 결과를 다른 설정으로 재사용하지 말고 새 출력 폴더를 사용한다.

연구용 JSON에는 메모리 수량 override를 넣지 않는다. 작은 예제 설정은 [mock fixture](../../fixtures/step2/README.md)에 따로 있다. [실행 안내](../../docs/A_STEP2_GUIDE.md)를 참고한다.
