"""old-vs-new code check through the real dataset code: md5 of every train item (prompt + labels) that
M4Dataset.__getitem__ builds for one arm config (CueGT + UnitCueGT, fixed seed per row, character-level tokenizer).
usage: python dsmd5.py <code_dir> <data_dir> <unit_cue_json> <grades 0/1>"""
import hashlib, random, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from m4_data import CueGT, M4Dataset, UnitCueGT
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"


class CharTok:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, **kw):
        return {"input_ids": [ord(c) for c in text]}


g = bool(int(sys.argv[4]))
ds = M4Dataset(sys.argv[2] + "/train.jsonl", CharTok(), use_image=False, max_len=10 ** 9,
               cue_gt=CueGT(f"{M4}/cue/cue_gt.json", 0.3, "sample", unclear="oof"),
               unit_cue=UnitCueGT(sys.argv[3], 0.3, g) if g else UnitCueGT(sys.argv[3], 0.3))
h = hashlib.md5()
for i in range(len(ds)):
    random.seed(1000 + i)
    it = ds[i]
    h.update(("".join(map(chr, it["input_ids"])) + "|" + str(len(it["prompt_ids"]))).encode())
print(len(ds), h.hexdigest())
