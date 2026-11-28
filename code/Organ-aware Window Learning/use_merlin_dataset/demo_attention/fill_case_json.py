"""(Mac, stdlib only) Pull the small viewer files from CT-rate out_cases/<id>/ into OWL_Workflow/cases/<id>/ and fill
ONLY the "attention" field of every finding in case.json ({file, hotspot_ras, units[{id,name_zh,contrib}]}).
Findings whose units are absent in the case (e.g. gallbladder after cholecystectomy) get attention = null and their
all-zero att file is not copied.  usage: python3 fill_case_json.py /Users/tony.tu/Desktop/OWL_Workflow/cases"""
import json
import subprocess
import sys
from pathlib import Path

REMOTE = "CT-rate:/media/daikso/Tony/OWL/merlin_demo_attention/out_cases"
cases = Path(sys.argv[1])
for cid in [c["case_id"] for c in json.load(open(cases / "selection.json"))["cases"]]:
    d = cases / cid
    subprocess.run(["rsync", "-a", "--include=*.nii.gz", "--include=attention_meta.json", "--include=labels.json",
                    "--exclude=*", f"{REMOTE}/{cid}/", f"{d}/"], check=True)
    meta = json.load(open(d / "attention_meta.json"))
    raw = (d / "case.json").read_text()
    cs = json.loads(raw)
    nulls = []
    for f in cs["findings"]:
        m = meta.get(f["key"])
        if m and m.get("hotspot_ras"):
            f["attention"] = {"file": m["file"], "hotspot_ras": m["hotspot_ras"],
                              "units": [{"id": u["id"], "name_zh": u["name_zh"], "contrib": u["contrib"]} for u in m["units"]]}
        else:
            f["attention"] = None
            nulls.append(f["key"])
            if m:
                (d / m["file"]).unlink(missing_ok=True)
                m["file"] = None
                m["note"] = "此項相關器官在本例未被分割到（如膽囊切除術後）：head 只靠「器官缺席」常數項判讀，無體素可歸因，故無注意力圖"
    json.dump(meta, open(d / "attention_meta.json", "w"), ensure_ascii=False, indent=1)
    ind = 1 if raw.startswith('{\n "') else 2
    (d / "case.json").write_text(json.dumps(cs, ensure_ascii=False, indent=ind))
    print(cid, "filled", len(cs["findings"]) - len(nulls), "null", nulls)
