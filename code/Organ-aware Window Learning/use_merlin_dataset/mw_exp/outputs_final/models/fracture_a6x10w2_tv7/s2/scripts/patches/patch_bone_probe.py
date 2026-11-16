# bone_probe.py copy: labels from the train/val-only csv (same fields as load_labels on the jsonl)
import re, sys
p = sys.argv[1]; t = open(p).read()
old_lab = 'LABELS = Path.home() / "Desktop/Tony/VLM/OWL/data/labels_disease14_all.jsonl"'
assert old_lab in t
t = t.replace(old_lab, 'LABELS = Path.home() / "Tony/s2/data/merlin/labels_trval.csv"   # S2: train/val-only label table')
i0 = t.index("def load_labels(path, ids):"); i1 = t.index("def trval_ids():")
t = t[:i0] + '''def load_labels(path, ids):
    """S2 patch: fracture labels for the given (train/val) ids from labels_trval.csv, which was built from
    labels_disease14_all.jsonl with exactly the original field logic (y / compression / sites / acute) for train/val
    ids only (split.csv filtered first; test lines never parsed)."""
    want = set(str(i) for i in ids)
    df = pd.read_csv(path, index_col=0, keep_default_na=False, dtype={"sites": str, "acute": str})
    assert set(df.split) <= {"train", "val"}
    df = df[df.index.isin(want)]
    return pd.DataFrame({"y": pd.to_numeric(df["y"], errors="coerce").astype(float),
                         "compression": df["compression"].astype(str).eq("True"),
                         "sites": [[s for s in v.split(";") if s] for v in df["sites"]],
                         "acute": df["acute"]}, index=df.index)


''' + t[i1:]
open(p, "w").write(t); print("patched", p)
