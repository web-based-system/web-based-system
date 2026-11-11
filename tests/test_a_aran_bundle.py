import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from data_pipeline import prepare_data, ProjectError
from data_pipeline.io import file_hash,read_csv,write_csv,write_json
from data_pipeline.providers import SyntheticProvider
from data_pipeline.selection import selector_for_matrix
from data_pipeline.validation import validate_bundle

ROOT=Path(__file__).resolve().parents[1]
class AranBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/".test-tmp").mkdir(exist_ok=True)
        cls.temp=tempfile.TemporaryDirectory(dir=ROOT/".test-tmp",prefix="aran-bundle-")
        cls.root=Path(cls.temp.name)
        config=json.loads((ROOT/"configs/a_step1_aran_mock.json").read_text(encoding="utf-8"))
        cls.bundle=cls.root/"valid"
        prepare_data(config,{},cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def changed(self):
        target=self.root/self._testMethodName
        shutil.copytree(self.bundle,target)
        return target

    def rehash(self, root, relative):
        meta=json.loads((root/"bundle.json").read_text(encoding="utf-8"))
        meta["files"][relative]=file_hash(root/relative)
        write_json(root/"bundle.json",meta)

    def test_original_ids_and_commit_are_preserved(self):
        report=validate_bundle(self.bundle,SyntheticProvider())
        self.assertEqual(report["status"],"PASS")
        provenance=json.loads((self.bundle/"selection_source.json").read_text(encoding="utf-8"))
        self.assertEqual(provenance["commit"],"70721a52e4cfa360a14eb04846ce0af9517f1fc2")
        mapping=read_csv(self.bundle/"upstream_id_map.csv",["sample_id","upstream_sample_id"])
        self.assertEqual(len(mapping),14500)
        for row in mapping:
            self.assertEqual(row["upstream_sample_id"],row["sample_id"].replace("_v1_","_"))

    def test_rehashed_original_id_mismatch_is_rejected(self):
        root=self.changed()
        rows=read_csv(root/"upstream_id_map.csv",["sample_id","upstream_sample_id"])
        rows[0]["upstream_sample_id"]=rows[1]["upstream_sample_id"]
        write_csv(root/"upstream_id_map.csv",["sample_id","upstream_sample_id"],rows)
        self.rehash(root,"upstream_id_map.csv")
        with self.assertRaises(ProjectError):
            validate_bundle(root)

    def test_commit_is_bound_to_split_identity(self):
        root=self.changed()
        provenance=json.loads((root/"selection_source.json").read_text(encoding="utf-8"))
        provenance["commit"]="0"*40
        write_json(root/"selection_source.json",provenance)
        self.rehash(root,"selection_source.json")
        with self.assertRaises(ProjectError):
            validate_bundle(root)

    def test_aran_requires_registered_source_and_id_map(self):
        root=self.changed()
        meta=json.loads((root/"bundle.json").read_text(encoding="utf-8"))
        del meta["files"]["upstream_id_map.csv"]
        write_json(root/"bundle.json",meta)
        with self.assertRaises(ProjectError):
            validate_bundle(root)

    def test_matrix_binds_dataset_without_mutating_original_config(self):
        config=json.loads((ROOT/"configs/a_step1_aran_mock.json").read_text(encoding="utf-8"))
        before=copy.deepcopy(config["selector"])
        selected=selector_for_matrix(config["selector"],"svhn","v2")
        self.assertEqual(selected["options"],{"dataset_id":"svhn","dataset_version":"v2"})
        self.assertEqual(config["selector"],before)
        with self.assertRaises(ProjectError):
            selector_for_matrix({"factory":"data_pipeline.backend_snapshot:create_selector"},"cifar10","v1")

if __name__=="__main__":
    unittest.main()
