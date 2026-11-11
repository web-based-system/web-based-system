import re
from .errors import ProjectError

_PATTERN = re.compile(r"(cifar10|svhn)_(v[1-9][0-9]*)_(train|test)_([0-9]{6,})")

def make_sample_id(dataset, version, part, index):
    if dataset not in ("cifar10", "svhn") or not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ProjectError("INVALID_ID", "Unsupported dataset or internal version")
    if part not in ("train", "test") or type(index) is not int or index < 0:
        raise ProjectError("INVALID_ID", "Invalid original split/index")
    return f"{dataset}_{version}_{part}_{index:06d}"

def parse_sample_id(sample_id):
    match = _PATTERN.fullmatch(sample_id) if isinstance(sample_id, str) else None
    if not match:
        raise ProjectError("INVALID_ID", "Invalid canonical sample ID", {"sample_id": str(sample_id)})
    dataset, version, part, index = match.groups()
    index = int(index)
    if make_sample_id(dataset, version, part, index) != sample_id:
        raise ProjectError("INVALID_ID", "Noncanonical index alias")
    return {"dataset_id": dataset, "dataset_version": version, "source_split": part, "source_index": index}
