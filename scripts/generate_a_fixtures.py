"""Build A's 20 mock samples and metrics from the existing shared B demo."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_pipeline.io import file_hash,write_json
from data_pipeline.providers import SyntheticProvider

def main():
    existing=json.loads((ROOT/"fixtures/b_local_inputs.json").read_text(encoding="utf-8"))
    truth={r["sample_id"]:r["class_id"] for r in existing["items"]}
    samples=[]
    for row in existing["items"]:
        sid=row["sample_id"]
        # These images and labels belong to the small B/A demo contract only;
        # they are not a subset of SyntheticProvider's full mock split source.
        image=np.full((32,32,3),int(row["class_id"])*25,dtype=np.uint8)
        path=ROOT/"fixtures/images"/(sid+".png")
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(image).save(path)
        samples.append({"sample_id":sid,"dataset_id":"cifar10","dataset_version":"v1",
                        "label":row["class_id"],"role":row["role"],
                        "input_path":path.relative_to(ROOT).as_posix(),"sha256":file_hash(path)})
    scope="20-record shared B/A synthetic contract; not official images or full mock-source subset"
    write_json(ROOT/"fixtures/samples.json",{"schema_version":"1.1","run_mode":"mock","scope":scope,
                                            "class_names":existing["class_names"],"items":samples})
    write_json(ROOT/"fixtures/datasets.json",{"schema_version":"1.1","run_mode":"mock","items":[
        {"dataset_id":dataset,"dataset_version":"v1","class_names":SyntheticProvider(dataset).class_names,
         "modality":"image","image_shape":[3,32,32]} for dataset in ("cifar10","svhn")]})
    metrics=[]
    for filename in ("predictions_before.json","predictions_after_m1.json"):
        path=ROOT/"fixtures"/filename
        predictions=json.loads(path.read_text(encoding="utf-8"))
        assert {r["sample_id"] for r in predictions["items"]}==set(truth)
        for kind in ("model","knn","combined"):
            arrays=[r[kind+"_probs"] for r in predictions["items"]]
            correct=sum(int(np.argmax(probs))==truth[row["sample_id"]] for row,probs in zip(predictions["items"],arrays))
            ce=float(np.mean([-np.log(max(float(probs[truth[row["sample_id"]]]),1e-12)) for row,probs in zip(predictions["items"],arrays)]))
            metrics.append({"prediction_file":filename,"prediction_sha256":file_hash(path),
                            "prediction_type":kind,"count":len(arrays),"correct":correct,
                            "accuracy":correct/len(arrays),"cross_entropy":ce})
    write_json(ROOT/"fixtures/metrics.json",{"schema_version":"1.1","run_mode":"mock","scope":scope,
                                           "labels_sha256":file_hash(ROOT/"fixtures/samples.json"),"items":metrics})
    print("A mock fixtures: 20 images, ten classes x two; 6 metrics recomputed from existing B probabilities")

if __name__=="__main__":
    main()
