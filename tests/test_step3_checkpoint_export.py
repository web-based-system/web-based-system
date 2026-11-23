"""팀 rich checkpoint 안전 읽기와 고정 Base 특징을 쓰는 전체 추론 검사."""

import copy
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from contracts.step2 import ProjectError
from evaluation.step3_backend_export import export_backend_step3
from evaluation.step3_checkpoint import load_tensor_state
from evaluation.step3 import evaluate, prepare_mia_samples
from tests import test_step2_backend_export as base_fixture


class UnknownCheckpointObject:
    pass


class Step3CheckpointExportTests(unittest.TestCase):
    def setUp(self):
        # 재사용 fixture는 모델·다섯 집합·bank·이미지 factory를 구성할 뿐,
        # 기존 TestCase의 테스트를 중복 실행하지 않는다.
        self.fixture = base_fixture.BackendExportTests(methodName="test_bad_checkpoint_is_rejected_before_output")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        # 이 테스트의 작은 S2는 두 Episode/Public 샘플을 클래스3으로 맞춘다.
        for name, field in (("evaluation_labels.csv","label"),("memory_selection.csv","class_id")):
            path=self.fixture.prepared/name
            with path.open(encoding="utf-8",newline="") as stream:
                reader=csv.DictReader(stream); headers=reader.fieldnames; values=list(reader)
            for row in values:
                if row.get("eval_set") in ("forget","public_test") or row.get("role")=="episode":
                    row[field]="3"
            with path.open("w",encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=headers);writer.writeheader();writer.writerows(values)
        with np.load(self.fixture.bank,allow_pickle=False) as archive:
            arrays={name:archive[name].copy() for name in archive.files}
        arrays["labels"][arrays["roles"]=="episode"]=3
        np.savez(self.fixture.bank,**arrays)
        from contracts.step2 import file_sha256
        path=self.fixture.prepared/"data_preparation.json"
        metadata=json.loads(path.read_text(encoding="utf-8"));metadata["scenario"]="S2"
        metadata["output_hashes"]={name:file_sha256(self.fixture.prepared/name) for name in metadata["output_hashes"]}
        path.write_text(json.dumps(metadata),encoding="utf-8")
        original_factory=self.fixture.factory
        def factory(dataset,source,raw):
            original=original_factory(dataset,source,raw)
            class Dataset:
                def __len__(self):return len(original)
                def __getitem__(self,index):
                    image,label=original[index]
                    return image,3 if (source=="test" and index<2) or (source=="train" and index in (10,11)) else label
            return Dataset()
        self.fixture.factory=factory
        self.config = {**self.fixture.config, "history":"early", "method":"M2", "model_variant":"B1",
                       "scenario":"S2", "mia_samples_per_group":1,
                       "comparison_group_id":"cmp_export", "source_experiment_id":"exp_source",
                       "source_base_model_id":"model_source", "reference_policy":"paired_original"}
        self.after = self.root/"after.pt"
        self.reference = self.root/"reference.pt"
        state = copy.deepcopy(self.fixture.net.state_dict())
        state["features.2.bias"] = state["features.2.bias"] + 3.0
        torch.save(state,self.after)
        torch.save(self.fixture.net.state_dict(),self.reference)
        self.inputs = {"preparation_dir":self.fixture.prepared,"backend_dir":self.fixture.backend,
                       "raw_dir":self.root/"raw","base_checkpoint":self.fixture.checkpoint,"full_bank":self.fixture.bank,
                       "before_checkpoint":self.fixture.checkpoint,"after_checkpoint":self.after,
                       "reference_checkpoint":self.reference,"dataset_factory":self.fixture.factory}

    def test_numpy_rng_history_checkpoint_uses_limited_weights_only_loading(self):
        path=self.root/"rich.pt"
        torch.save({"model":self.fixture.net.state_dict(),"optimizer":{},"torch_rng":torch.get_rng_state(),
                    "numpy_rng":np.random.get_state(),"condition":"early","step":200,"batch_sets":["E"]},path)
        state, report=load_tensor_state(path,checkpoint_profile="backend_history_v1")
        self.assertTrue(report["weights_only"])
        self.assertTrue(report["numpy_rng_types_allowlisted"])
        self.assertFalse(report["state_restored"])
        self.assertEqual(set(state),set(self.fixture.net.state_dict()))
        with self.assertRaises(ProjectError):
            load_tensor_state(path)

    def test_unknown_pickle_globals_and_nan_model_are_rejected(self):
        path=self.root/"unknown.pt"
        torch.save({"payload":UnknownCheckpointObject()},path)
        with self.assertRaises(ProjectError):
            load_tensor_state(path,checkpoint_profile="backend_history_v1")
        torch.save({"x":torch.tensor([float('nan')])},path)
        with self.assertRaises(ProjectError):
            load_tensor_state(path)

    def test_full_export_uses_frozen_base_queries_and_evaluates_with_original_api(self):
        output=self.root/"export"
        result=export_backend_step3(self.config,self.inputs,output)
        report=json.loads((output/"export_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["coverage"],{"forget":2,"retain":10,"validation":2,"public_test":2})
        self.assertFalse(report["missing_model_retrained"])
        queries=json.loads((output/"query_features.json").read_text(encoding="utf-8"))["features"]
        with torch.inference_mode():
            expected=self.fixture.net.features(torch.full((1,3,32,32),-1.0))[0].tolist()
        np.testing.assert_allclose(queries["cifar10_v1_train_000000"],expected,atol=1e-7,rtol=0)
        before=[json.loads(line) for line in (output/"before_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        after=[json.loads(line) for line in (output/"after_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertNotEqual(before[0]["model_probs"],after[0]["model_probs"])
        self.assertEqual(before[0]["feature_pipeline_id"],after[0]["feature_pipeline_id"])
        config=json.loads((output/"comparison_config.json").read_text(encoding="utf-8"))
        prepare_mia_samples({**config,"operation":"prepare_data"},{"preparation_dir":self.fixture.prepared},self.root/"mia")
        evaluate(config,{"preparation_dir":self.fixture.prepared,
                         "before_predictions":output/"before_predictions.jsonl","after_predictions":output/"after_predictions.jsonl",
                         "reference_predictions":output/"reference_predictions.jsonl","mia_samples":self.root/"mia/mia/mia_samples.json"},self.root/"metrics")
        self.assertEqual(result["cost"]["gradient_updates"],0)

    def test_missing_method_state_does_not_use_reference_or_retrain(self):
        del self.inputs["after_checkpoint"]
        with self.assertRaises(ProjectError) as caught:
            export_backend_step3(self.config,self.inputs,self.root/"missing")
        self.assertEqual(caught.exception.code,"NOT_FOUND")
        self.assertFalse((self.root/"missing").exists())

    def test_m1_requires_unchanged_model_and_wrong_rich_reference_is_rejected(self):
        with self.assertRaises(ProjectError):
            export_backend_step3({**self.config,"method":"M1"},self.inputs,self.root/"changed_m1")
        path=self.root/"wrong_ref.pt"
        torch.save({"model":self.fixture.net.state_dict(),"optimizer":{},"torch_rng":torch.get_rng_state(),
                    "numpy_rng":np.random.get_state(),"condition":"r_late","step":200,"batch_sets":[]},path)
        self.inputs["reference_checkpoint"]=path
        with self.assertRaises(ProjectError):
            export_backend_step3({**self.config,"checkpoint_profile":"backend_history_v1"},self.inputs,self.root/"wrong")

    def test_holdout_or_missing_extra_policy_state_is_rejected(self):
        with self.assertRaises(ProjectError):
            export_backend_step3({**self.config,"eval_sets":["holdout"]},self.inputs,self.root/"holdout")
        with self.assertRaises(ProjectError):
            export_backend_step3({**self.config,"extra_reference_policies":["paired_finetuned"]},self.inputs,self.root/"extra")

    def test_rich_after_ft_reference_and_extra_reference_must_match_history(self):
        config={**self.config,"checkpoint_profile":"backend_history_v1","history":"late",
                "reference_policy":"paired_finetuned","extra_reference_policies":["paired_original"]}
        inputs=dict(self.inputs)
        def rich(role, condition, step):
            path=self.root/(role+".pt")
            torch.save({"model":self.fixture.net.state_dict(),"optimizer":{},"torch_rng":torch.get_rng_state(),
                        "numpy_rng":np.random.get_state(),"condition":condition,"step":step,"batch_sets":[]},path)
            return path
        inputs.update(before_checkpoint=rich("before_rich","late",200),
                      after_checkpoint=rich("after_rich","late",50),
                      reference_checkpoint=rich("ft_rich","r_late",50),
                      extra_reference_checkpoints={"paired_original":rich("extra_rich","r_late",200)})
        for role, condition, step in (("after","early",50),("reference","r_early",50),("extra","r_early",200)):
            with self.subTest(role=role):
                changed=dict(inputs)
                if role=="extra":
                    changed["extra_reference_checkpoints"]={"paired_original":rich("bad_extra",condition,step)}
                else:
                    changed[role+"_checkpoint"]=rich("bad_"+role,condition,step)
                with self.assertRaises(ProjectError) as caught:
                    export_backend_step3(config,changed,self.root/("bad_history_"+role))
                self.assertEqual(caught.exception.code,"CONFLICT")
        export_backend_step3(config,inputs,self.root/"valid_late_ft")

    def test_b_step2_model_state_checkpoint_and_canonical_bank_are_supported(self):
        from contracts.step2 import file_sha256
        from evaluation.step2_backend import read_backend_bank
        b_model=self.fixture.backend/"base_cnn.py"
        b_model.write_text((self.fixture.backend/"cnn.py").read_text(encoding="utf-8").replace("SpecCNN", "BaseCNN"),encoding="utf-8")
        full_checkpoint=self.root/"b_base.pt"
        torch.save({"model_state_dict":self.fixture.net.state_dict(),"optimizer_state_dict":{},
                    "rng_state":{"numpy":{"keys":[1,2]}},"step":950},full_checkpoint)
        bank=read_backend_bank(self.config,self.fixture.prepared,self.fixture.bank,checkpoint_path=self.fixture.checkpoint)
        bank["neighbor_policy"]="distance_sample_id_v1"
        bank["checkpoint_sha256"]=file_sha256(full_checkpoint)
        bank["preparation_sha256"]=file_sha256(self.fixture.prepared/"data_preparation.json")
        path=self.root/"b_full_bank.json"
        path.write_text(json.dumps(bank),encoding="utf-8")
        inputs={**self.inputs,"base_checkpoint":full_checkpoint,"full_bank":path}
        config={**self.config,"model_profile":"b_step2_base_cnn_v1","bank_profile":"canonical_v1"}
        output=self.root/"b_exported"
        export_backend_step3(config,inputs,output)
        report=json.loads((output/"export_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["bank_profile"],"canonical_v1")
        self.assertEqual(report["coverage"]["retain"],10)
        self.assertTrue(report["checkpoint_reports"]["base"]["weights_only"])
        bank["checkpoint_sha256"]="0"*64
        path.write_text(json.dumps(bank),encoding="utf-8")
        with self.assertRaises(ProjectError) as caught:
            export_backend_step3(config,inputs,self.root/"bad_b_hash")
        self.assertEqual(caught.exception.code,"CONFLICT")


if __name__=="__main__":
    unittest.main()
