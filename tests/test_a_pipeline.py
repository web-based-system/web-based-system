import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from data_pipeline import prepare_data, ProjectError
from data_pipeline.io import file_hash, write_json, write_csv, read_csv
from data_pipeline.providers import SyntheticProvider
from data_pipeline.selection import DefaultSelector
from data_pipeline.validation import validate_bundle

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"schema_version":"1.1","run_mode":"mock","dataset_id":"cifar10","dataset_version":"v1",
          "seed":21,"scenario":"S1","source":{"type":"synthetic"}}

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/".test-tmp").mkdir(exist_ok=True)
        cls.temp=tempfile.TemporaryDirectory(dir=ROOT/".test-tmp",prefix="a-pipeline-")
        cls.root=Path(cls.temp.name)
        cls.bundle=cls.root/"valid"
        cls.result=prepare_data(CONFIG,{},cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def changed(self):
        target=self.root/self._testMethodName
        shutil.copytree(self.bundle,target)
        return target

    def rehash(self, root, relative):
        path=root/"bundle.json"
        meta=json.loads(path.read_text(encoding="utf-8"))
        meta["files"][relative]=file_hash(root/relative)
        write_json(path,meta)

    def test_public_contract_relative_artifacts_and_counts(self):
        self.assertTrue(all(not Path(a["path"]).is_absolute() for a in self.result["artifacts"]))
        report=validate_bundle(self.bundle, SyntheticProvider())
        self.assertEqual(report["split_counts"],{"train":10000,"validation":2000,"public_test":2000,"holdout":500})
        self.assertEqual(report["formal_completion"],"NOT_RUN")

    def test_no_overwrite_existing_output(self):
        marker=self.bundle/"bundle.json"
        before=marker.read_bytes()
        with self.assertRaises(ProjectError):
            prepare_data(CONFIG,{},self.bundle)
        self.assertEqual(before,marker.read_bytes())

    def test_strict_config_rejects_float_bool_negative_seeds_and_research_mock(self):
        for changes in [{"seed":21.0},{"seed":True},{"seed":-1},{"scenario":"S3"},{"run_mode":"research"},{"target_class":2}]:
            with self.subTest(changes=changes),self.assertRaises(ProjectError):
                prepare_data(dict(CONFIG,**changes),{},self.root/"invalid")

    def test_rejects_plugin_invalid_source_index(self):
        selection=DefaultSelector().select_splits({"train":SyntheticProvider().get_labels("train"),"test":SyntheticProvider().get_labels("test")},21)
        selection["train"][0]=-1
        with patch("data_pipeline.selection.DefaultSelector.select_splits",return_value=selection):
            with self.assertRaises(ProjectError):
                prepare_data(CONFIG,{},self.root/"bad-index")

    def test_rejects_imbalanced_episode_from_selector(self):
        def wrong(selector,train_ids,train_labels,scenario,seed):
            return [sid for sid,label in zip(train_ids,train_labels) if label==0][:500]
        with patch.object(DefaultSelector,"select_episode",wrong):
            with self.assertRaises(ProjectError):
                prepare_data(CONFIG,{},self.root/"bad-episode")

    def test_insufficient_class_fails_without_relaxing_sizes(self):
        with patch.object(SyntheticProvider,"get_labels",return_value=np.zeros(100,dtype=np.int64)):
            with self.assertRaises(ProjectError):
                prepare_data(CONFIG,{},self.root/"insufficient")

    def test_tampered_file_hash_is_detected(self):
        target=self.changed()
        with (target/"train_labels.csv").open("a",encoding="utf-8") as stream:
            stream.write("fake,0\n")
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_rehashed_wrong_class_distribution_is_detected(self):
        target=self.changed()
        rows=read_csv(target/"train_labels.csv",["sample_id","label"])
        rows[0]["label"]=str((int(rows[0]["label"])+1)%10)
        write_csv(target/"train_labels.csv",["sample_id","label"],rows)
        self.rehash(target,"train_labels.csv")
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_rehashed_partition_omission_is_detected(self):
        target=self.changed()
        rows=read_csv(target/"deletion_manifest.csv",["sample_id","role"])
        write_csv(target/"deletion_manifest.csv",["sample_id","role"],rows[:-1])
        self.rehash(target,"deletion_manifest.csv")
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_holdout_labels_cannot_enter_inputs(self):
        target=self.changed()
        rows=read_csv(target/"holdout_inputs.csv",["sample_id","input_path"])
        write_csv(target/"holdout_inputs.csv",["sample_id","input_path","label"],[dict(r,label=0) for r in rows])
        self.rehash(target,"holdout_inputs.csv")
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_path_escape_rejected_even_with_manifest_entry(self):
        target=self.changed()
        meta=json.loads((target/"bundle.json").read_text(encoding="utf-8"))
        meta["files"]["../outside.csv"]="0"*64
        write_json(target/"bundle.json",meta)
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_metadata_id_tampering_rejected(self):
        target=self.changed()
        meta=json.loads((target/"bundle.json").read_text(encoding="utf-8"))
        meta["split_id"]="split_"+"0"*16
        write_json(target/"bundle.json",meta)
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_file_check_rejects_missing_required_entry(self):
        target=self.changed()
        meta=json.loads((target/"bundle.json").read_text(encoding="utf-8"))
        del meta["files"]["holdout_inputs.csv"]
        write_json(target/"bundle.json",meta)
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_explicit_teammate_provider_factory(self):
        from data_pipeline.providers import load_provider
        provider=load_provider({"factory":"data_pipeline.contrib.demo_source:make_provider"},"cifar10","v1")
        self.assertEqual(provider.run_mode,"mock")

    def test_effective_inputs_override_is_saved_and_replays(self):
        source={"factory":"data_pipeline.contrib.demo_source:make_provider"}
        output=self.root/"overridden"
        first=prepare_data(CONFIG,{"source":source},output)
        saved=json.loads((output/"run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["source"],source)
        again=prepare_data(saved,{},self.root/"override-replay")
        self.assertEqual(first["split_id"],again["split_id"])
        self.assertEqual(first["deletion_request_id"],again["deletion_request_id"])

    def test_rehashed_config_seed_mismatch_rejected(self):
        target=self.changed()
        config=json.loads((target/"run_config.json").read_text(encoding="utf-8"))
        config["seed"]=42
        write_json(target/"run_config.json",config)
        self.rehash(target,"run_config.json")
        with self.assertRaises(ProjectError):
            validate_bundle(target)

    def test_holdout_image_content_matches_original_index(self):
        from PIL import Image
        target=self.changed()
        rows=read_csv(target/"holdout_inputs.csv",["sample_id","input_path"])
        Image.fromarray(np.zeros((32,32,3),dtype=np.uint8)).save(target/rows[0]["input_path"])
        self.rehash(target,rows[0]["input_path"])
        with self.assertRaises(ProjectError):
            validate_bundle(target,SyntheticProvider())

    def test_duplicate_holdout_path_rejected_after_rehash(self):
        target=self.changed()
        rows=read_csv(target/"holdout_inputs.csv",["sample_id","input_path"])
        rows[0]["input_path"]=rows[1]["input_path"]
        write_csv(target/"holdout_inputs.csv",["sample_id","input_path"],rows)
        self.rehash(target,"holdout_inputs.csv")
        with self.assertRaises(ProjectError):
            validate_bundle(target)

if __name__=="__main__":
    unittest.main()
