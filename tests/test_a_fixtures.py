import collections
import json
import math
from pathlib import Path
import unittest
from data_pipeline.io import file_hash

ROOT=Path(__file__).resolve().parents[1]

class SharedAFixtureTests(unittest.TestCase):
    def test_twenty_images_match_declared_ids_labels_and_hashes(self):
        samples=json.loads((ROOT/"fixtures/samples.json").read_text(encoding="utf-8"))
        truth=json.loads((ROOT/"fixtures/b_local_inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(samples["run_mode"],"mock")
        self.assertEqual(len(samples["items"]),20)
        self.assertEqual(len({r["sample_id"] for r in samples["items"]}),20)
        self.assertEqual(dict(collections.Counter(r["label"] for r in samples["items"])),{c:2 for c in range(10)})
        self.assertEqual({r["sample_id"]:r["label"] for r in samples["items"]},
                         {r["sample_id"]:r["class_id"] for r in truth["items"]})
        for row in samples["items"]:
            self.assertEqual(file_hash(ROOT/row["input_path"]),row["sha256"])

    def test_metrics_recompute_from_same_predictions_and_truth(self):
        samples=json.loads((ROOT/"fixtures/samples.json").read_text(encoding="utf-8"))
        metrics=json.loads((ROOT/"fixtures/metrics.json").read_text(encoding="utf-8"))
        truth={r["sample_id"]:r["label"] for r in samples["items"]}
        self.assertEqual(len(metrics["items"]),6)
        self.assertEqual(metrics["labels_sha256"],file_hash(ROOT/"fixtures/samples.json"))
        for metric in metrics["items"]:
            path=ROOT/"fixtures"/metric["prediction_file"]
            self.assertEqual(metric["prediction_sha256"],file_hash(path))
            records=json.loads(path.read_text(encoding="utf-8"))["items"]
            correct=0
            losses=[]
            for row in records:
                probs=row[metric["prediction_type"]+"_probs"]
                correct+=max(range(len(probs)),key=probs.__getitem__)==truth[row["sample_id"]]
                losses.append(-math.log(max(probs[truth[row["sample_id"]]],1e-12)))
            self.assertEqual(metric["count"],len(records))
            self.assertEqual(metric["correct"],correct)
            self.assertAlmostEqual(metric["accuracy"],correct/len(records))
            self.assertAlmostEqual(metric["cross_entropy"],sum(losses)/len(losses))

if __name__=="__main__":
    unittest.main()
