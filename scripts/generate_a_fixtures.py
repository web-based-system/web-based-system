"""Build A-owned source samples without model predictions or training."""
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline.identifiers import make_sample_id
from data_pipeline.io import file_hash, write_json
from data_pipeline.providers import SyntheticProvider


def generate_fixtures(output_root=ROOT):
    """Write deterministic A samples to the selected project root."""
    root = Path(output_root)
    provider = SyntheticProvider("cifar10", "v1")
    labels = provider.get_labels("train")
    samples = []
    for class_id in range(10):
        for source_index, role in ((class_id, "base"), (class_id + 10, "episode")):
            sample_id = make_sample_id("cifar10", "v1", "train", source_index)
            label = int(labels[source_index])
            if label != class_id:
                raise ValueError("Synthetic source no longer matches the pinned fixture selection")
            relative = f"fixtures/images/{sample_id}.png"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            image = provider.get_image("train", source_index)
            Image.fromarray(image.transpose(1, 2, 0)).save(path)
            samples.append({
                "sample_id": sample_id, "dataset_id": "cifar10", "dataset_version": "v1",
                "source_split": "train", "source_index": source_index,
                "label": label, "role": role, "input_path": relative, "sha256": file_hash(path),
            })
    write_json(root / "fixtures/samples.json", {
        "schema_version": "1.1", "run_mode": "mock",
        "scope": "A-owned 20-record source fixture; not official images or a formal research split",
        "source": {"provider": "data_pipeline.providers.SyntheticProvider",
                   "revision": provider.source_manifest()["revision"], "source_split": "train"},
        "class_names": provider.class_names, "items": samples,
    })
    write_json(root / "fixtures/datasets.json", {
        "schema_version": "1.1", "run_mode": "mock",
        "items": [
            {"dataset_id": dataset, "dataset_version": "v1",
             "class_names": SyntheticProvider(dataset).class_names,
             "modality": "image", "image_shape": [3, 32, 32]}
            for dataset in ("cifar10", "svhn")
        ],
    })


def main():
    generate_fixtures()
    print("A source fixtures: 20 images, ten classes x two; no predictions or metrics generated")


if __name__ == "__main__":
    main()
