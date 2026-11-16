import sys, random, hashlib, json
code = sys.argv[1]; sys.path.insert(0, code)
from m4_data import M4Dataset, CueGT, UnitCueGT
class TK:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text]}
M4="/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"
random.seed(123)
ds = M4Dataset(M4+"/improve/data_unit_v2/train.jsonl", TK(), use_image=False, limit=3000,
               cue_gt=CueGT(M4+"/cue/cue_gt.json", 0.3, "sample", unclear="oof"),
               unit_cue=UnitCueGT(M4+"/improve/probe/unit_cue.json", 0.3))
h = hashlib.md5()
for i in range(len(ds)):
    it = ds[i]; h.update(bytes(str(it["prompt_ids"]) + str(it["labels"]), "utf8"))
print(sys.argv[1].split("/")[-1], h.hexdigest())
