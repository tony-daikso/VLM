import pandas as pd, json, re, sys
L = pd.read_csv("out/change_log.csv", keep_default_na=False)
fnd, src, v6s, n, seed = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]), int(sys.argv[5])
t = L[(L.role == "train") & (L.finding == fnd) & (L.source == src) & (L.v6_status.isin(v6s))]
t = t.sample(min(n, len(t)), random_state=seed)
rep = json.load(open("work/open_reports.json"))
KW = r"opacit|ground|frosted|infiltrat|consolid|condolid|densit|crazy|budd|tree|nodul|mosaic|haz|patch|pneumon|lesion|bronchogram"
for i, (_, r) in enumerate(t.iterrows()):
    s = [x for x in re.split(r"(?<=[.;])\s+|\n+", rep[r.text_id]["report"]) if re.search(KW, x, re.I)]
    why = r.note.split("; ", 1)[-1][:170]
    print(f"#{i} {r.text_id[:8]} {r.v6_status}->{r.v6_1_status} | {why}")
    print("   TEXT:", " / ".join(s)[:600]); print()
