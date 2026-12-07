# V1 · 삭제 요청 연결

[삭제 대상 목록](deletion_samples.csv)에서 `profile`로 데이터셋·시드·요청을 고른다. `split_id`와 `request_id`는 해당 실험의 분할·삭제 요청 ID다. `sample_id`는 B 연구 기록의 ID이고 `source_sample_id`는 같은 이미지를 가리키는 팀 데이터 파이프라인의 ID다.

8개 프로필마다 500행이 있다. S1은 클래스 0~9에서 각각 50장, S2는 클래스 3에서 500장이다. 같은 프로필의 Early와 Late가 이 목록을 함께 사용한다. 데이터 분할·정답·삭제 요청의 원본 관리는 A가 맡는다. [기존 STEP 2 배포본](https://github.com/web-based-system/web-based-system/releases/tag/b-step2-v1.0)
