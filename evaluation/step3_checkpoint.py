"""팀 이력 체크포인트에서 모델 tensor만 읽는다. 상태 복원/학습은 하지 않는다.

일반 tensor-only 파일은 PyTorch weights_only=True로 읽는다. 명시적
backend_history_v1에서는 기존 팀 파일의 NumPy MT19937 배열에 필요한
제한된 타입만 허용한다. weights_only=False 재시도는 하지 않는다.
"""

from collections.abc import Mapping
from pathlib import Path

from contracts.step2 import ProjectError, file_sha256


def load_tensor_state(path, *, checkpoint_profile="tensor_only"):
    try:
        import torch
    except ImportError as exc:
        raise ProjectError("DEPENDENCY_MISSING", "모델 tensor를 읽으려면 torch가 필요합니다.") from exc
    if checkpoint_profile not in ("tensor_only", "backend_history_v1"):
        raise ProjectError("INVALID_CONFIG", "지원하지 않는 checkpoint_profile입니다.")
    path = Path(path)
    if not path.is_file():
        raise ProjectError("NOT_FOUND", "모델 체크포인트가 없습니다. 누락된 M2/M3 모델을 다른 모델로 대신하지 않습니다.", {"path": str(path)})
    before = file_sha256(path)
    numpy_allowlist_used = False
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as initial:
        if checkpoint_profile != "backend_history_v1":
            raise ProjectError("VALIDATION_FAILED", "tensor-only 체크포인트를 안전하게 읽을 수 없습니다.", {"reason": str(initial)}) from initial
        try:
            import numpy as np
            # NumPy의 MT19937 state에 실제로 쓰이는 ndarray/dtype만 허용한다.
            # 알 수 없는 사용자 클래스나 Python 함수는 추가하지 않는다.
            reconstruct = np._core.multiarray._reconstruct
            allowed_names = {"numpy._core.multiarray._reconstruct", "numpy.core.multiarray._reconstruct", "numpy.ndarray", "numpy.dtype"}
            unknown = set(torch.serialization.get_unsafe_globals_in_checkpoint(path)) - allowed_names
            if unknown:
                raise ValueError("unsupported checkpoint globals: " + ", ".join(sorted(unknown)))
            allowed = [np.ndarray, np.dtype, type(np.dtype("uint32")),
                       (reconstruct, "numpy._core.multiarray._reconstruct"),
                       (reconstruct, "numpy.core.multiarray._reconstruct")]
            with torch.serialization.safe_globals(allowed):
                obj = torch.load(path, map_location="cpu", weights_only=True)
            numpy_allowlist_used = True
        except Exception as exc:
            raise ProjectError("VALIDATION_FAILED", "팀 체크포인트의 제한된 안전 로딩에 실패했습니다. 별도 tensor-only state_dict를 제공하세요.",
                               {"reason": str(exc), "weights_only_false_used": False}) from exc
    metadata = {}
    if isinstance(obj, Mapping) and "model" in obj:
        if checkpoint_profile != "backend_history_v1":
            raise ProjectError("INVALID_CONFIG", "model 키의 팀 이력 파일은 backend_history_v1을 명시하세요.")
        keys = {"model", "optimizer", "torch_rng", "numpy_rng", "condition", "step", "batch_sets"}
        if set(obj) != keys or type(obj["step"]) is not int or obj["step"] < 0 or not isinstance(obj["condition"], str):
            raise ProjectError("INVALID_CONFIG", "팀 이력 체크포인트의 필드·조건·Step이 다릅니다.")
        metadata = {"condition": obj["condition"], "step": obj["step"]}
        state = obj["model"]
    elif isinstance(obj, Mapping) and "state_dict" in obj:
        state = obj["state_dict"]
    elif isinstance(obj, Mapping) and "model_state_dict" in obj:
        state = obj["model_state_dict"]
    else:
        state = obj
    if not isinstance(state, Mapping) or not state:
        raise ProjectError("INVALID_CONFIG", "체크포인트에 비어 있지 않은 모델 tensor mapping이 필요합니다.")
    for key, value in state.items():
        if (not isinstance(key, str) or not key or not isinstance(value, torch.Tensor)
                or value.layout != torch.strided or value.is_quantized):
            raise ProjectError("INVALID_CONFIG", "모델은 이름과 dense tensor로만 구성돼야 합니다.")
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise ProjectError("INVALID_CONFIG", "모델 tensor에 NaN/Infinity가 있습니다.")
    if file_sha256(path) != before:
        raise ProjectError("CONFLICT", "읽는 동안 체크포인트가 변경됐습니다.")
    return state, {"file_sha256": before, "checkpoint_profile": checkpoint_profile,
                   "numpy_rng_types_allowlisted": numpy_allowlist_used, "weights_only": True,
                   "state_restored": False, "training_provenance_verified": False, **metadata}
