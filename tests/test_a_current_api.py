"""Current C API integration, synthetic source only, with isolated SQLite/data."""
import csv
import importlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import flask
    import flask_restx
    import flask_sqlalchemy
    HAVE_API_DEPENDENCIES = True
except ImportError:
    HAVE_API_DEPENDENCIES = False

from data_pipeline import datasets, splits
from data_pipeline.contrib.aran_selector import AranSelector
from data_pipeline.providers import SyntheticProvider

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAVE_API_DEPENDENCIES, "Install backend/requirements-step1.txt for current API checks")
class CurrentApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / ".test-tmp").mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(prefix="current-api-db-", dir=ROOT / ".test-tmp")
        cls.database_patch = patch.dict(os.environ, {"DATABASE_URL": "sqlite:///" + (Path(cls.temp.name)/"api.db").as_posix()})
        cls.database_patch.start()
        cls.module = importlib.import_module("backend.app")
        cls.module.app.config["TESTING"] = True

    @classmethod
    def tearDownClass(cls):
        with cls.module.app.app_context():
            cls.module.db.session.remove()
            cls.module.db.engine.dispose()
        cls.database_patch.stop()
        cls.temp.cleanup()

    def setUp(self):
        self.data_temp = tempfile.TemporaryDirectory(prefix="current-api-data-", dir=ROOT / ".test-tmp")
        self.root_patch = patch.object(datasets, "DATA_ROOT", self.data_temp.name)
        self.root_patch.start()
        self.provider_patch = patch.object(datasets, "get_provider", side_effect=lambda dataset_id, dataset_version="v1": SyntheticProvider(dataset_id, dataset_version))
        self.provider_patch.start()
        with self.module.app.app_context():
            self.module.db.drop_all()
            self.module.db.create_all()
        self.client = self.module.app.test_client()

    def tearDown(self):
        with self.module.app.app_context():
            self.module.db.session.remove()
        self.provider_patch.stop()
        self.root_patch.stop()
        self.data_temp.cleanup()

    def make_split(self, dataset="cifar10", seed=21):
        result = self.client.post("/api/splits/generate", json={"dataset_id":dataset,"dataset_version":"v1","seed":seed})
        self.assertEqual(result.status_code, 201, result.get_json())
        return result.get_json()

    def test_root_template_and_dataset_list_and_summary(self):
        root = self.client.get("/")
        self.assertEqual(root.status_code,200)
        self.assertIn(b"/api/datasets/",root.data)
        listing = self.client.get("/api/datasets/")
        self.assertEqual(listing.status_code,200)
        self.assertEqual({r["dataset_id"] for r in listing.get_json()},{"cifar10","svhn"})
        for dataset in ("cifar10","svhn"):
            summary = self.client.get(f"/api/datasets/{dataset}/summary")
            self.assertEqual(summary.status_code,200)
            self.assertEqual(summary.get_json()["train"]["count"],50000)

    def test_eight_mock_cases_preserve_aran_selection_and_all_six_api_routes(self):
        for dataset in ("cifar10","svhn"):
            for seed in (21,42):
                with self.subTest(dataset=dataset,seed=seed):
                    selected = self.make_split(dataset,seed)
                    self.assertEqual({r["split"]:r["count"] for r in selected["splits"]},
                                     {"train":10000,"validation":2000,"public_test":2000,"holdout":500})
                    queried = self.client.get("/api/splits/"+selected["split_id"])
                    self.assertEqual(queried.status_code,200)
                    self.assertEqual(queried.get_json()["manifest_sha256"],selected["manifest_sha256"])
                    cached = self.client.post("/api/splits/generate",json={"dataset_id":dataset,"seed":seed,"dataset_version":"v1"})
                    self.assertEqual(cached.status_code,200)
                    path = Path(splits.split_dir(dataset,"v1",selected["split_id"]))/"labeled/train_labels.csv"
                    with path.open(encoding="utf-8",newline="") as stream:
                        train=list(csv.DictReader(stream))
                    selector=AranSelector(dataset)
                    arrays={part:SyntheticProvider(dataset).get_labels(part) for part in ("train","test")}
                    indices=selector.select_splits(arrays,seed)["train"]
                    self.assertEqual([r["sample_id"] for r in train],[f"{dataset}_v1_train_{index:06d}" for index in indices])
                    for scenario in ("S1","S2"):
                        payload={"split_id":selected["split_id"],"scenario":scenario,"seed":seed}
                        made=self.client.post("/api/deletion-requests/",json=payload)
                        self.assertEqual(made.status_code,201,made.get_json())
                        deletion=made.get_json()
                        self.assertEqual((deletion["base_count"],deletion["episode_count"]),(9500,500))
                        detail=self.client.get("/api/deletion-requests/"+deletion["deletion_request_id"])
                        self.assertEqual(detail.status_code,200)
                        actual={r["sample_id"] for r in detail.get_json()["episode_samples"]}
                        expected=set(selector.select_episode([r["sample_id"] for r in train],[int(r["label"]) for r in train],scenario,seed))
                        self.assertEqual(actual,expected)
                        self.assertEqual(self.client.post("/api/deletion-requests/",json=payload).status_code,200)

    def test_sample_image_and_alias_rejection(self):
        from PIL import Image
        response=self.client.get("/api/samples/cifar10_v1_train_000123/image")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.mimetype,"image/png")
        with Image.open(io.BytesIO(response.data)) as image:
            self.assertEqual(image.size,(32,32))
        for sample_id in ("cifar10_v1_train_123","cifar10_v1_train_0000123","cifar10_bad_train_000123","cifar10_v1_train_999999"):
            self.assertEqual(self.client.get(f"/api/samples/{sample_id}/image").status_code,404)

    def test_invalid_seed_and_version_rejected_before_cache(self):
        selected=self.make_split()
        for seed in (21.0,True,-1):
            response=self.client.post("/api/splits/generate",json={"dataset_id":"cifar10","seed":seed})
            self.assertEqual(response.status_code,400,response.get_json())
        response=self.client.post("/api/splits/generate",json={"dataset_id":"cifar10","dataset_version":"../escape","seed":21})
        self.assertEqual(response.status_code,400)
        for changes in ({"seed":21.0},{"target_class":2},{"target_class":3.0}):
            payload={"split_id":selected["split_id"],"scenario":"S2","seed":21}
            payload.update(changes)
            self.assertEqual(self.client.post("/api/deletion-requests/",json=payload).status_code,400)

    def test_corrupted_train_or_manifest_is_rejected_for_new_requests(self):
        selected=self.make_split()
        root=Path(splits.split_dir("cifar10","v1",selected["split_id"]))
        path=root/"labeled/train_labels.csv"
        lines=path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(lines[:-1])+"\n",encoding="utf-8")
        response=self.client.post("/api/deletion-requests/",json={"split_id":selected["split_id"],"scenario":"S1","seed":42})
        self.assertEqual(response.status_code,400)
        self.assertEqual(self.client.get("/api/deletion-requests/del_missing").status_code,404)

if __name__=="__main__":
    unittest.main()
