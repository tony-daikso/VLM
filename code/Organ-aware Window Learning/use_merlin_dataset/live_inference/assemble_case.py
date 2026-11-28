"""Stage 6 (CPU): JOB/work/{scores,measurements.json,meta.json} + JOB/out/attention_meta.json -> JOB/out/case.json (site contract
of OWL_Workflow/cases/<id>/case.json). No GT fields. Report fields are left pending for the report stage.

finding = {key, name_zh, prob (production model + calibration; null if the model is not available), t_neg, t_pos, t_f1,
           status (positive >= t_f1 / suspicious t_neg..t_f1 / negative < t_neg; "pending" when prob is null),
           pending_reason ("model_pending" ...), spec95_flag, calibration {kind, source, a, b},
           attention {file, hotspot_ras, units[{id, name_zh, contrib}], source_model, note_zh} | null,
           sentence/sentence_zh/sentences_all: null (report stage)}
usage: python assemble_case.py JOB_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_live import DIS_ZH, DISEASES, Job, write_json  # noqa: E402

ATT_NOTE_ZH = "注意力圖來自輔助模型"
ATT_SOURCE = ("E3_late auxiliary OWL linear probe (exact voxel CAM); the finding prob comes from the production "
              "classifier, so heat map and prob can disagree")
ABSENT_NOTE = "此項相關器官在本例未被分割到（如膽囊切除術後）：無體素可歸因，故無注意力圖"


def attention_for(job: Job, key: str, am: dict):
    m = am.get(key)
    if not m or not m.get("hotspot_ras"):
        if m and m.get("file"):
            (job.out / m["file"]).unlink(missing_ok=True)
            m["file"] = None
            m["note"] = ABSENT_NOTE
        return None
    return {"file": m["file"], "hotspot_ras": m["hotspot_ras"],
            "units": [{"id": u["id"], "name_zh": u["name_zh"], "contrib": u["contrib"]} for u in m["units"]],
            "source_model": "E3_late (auxiliary)", "note_zh": ATT_NOTE_ZH}


def run(job: Job):
    t0 = time.time()
    meta = job.meta
    amp = job.out / "attention_meta.json"
    am = json.loads(amp.read_text()) if amp.exists() else {}
    findings = []
    for d in DISEASES:
        sp = job.work / "scores" / f"{d}.json"
        s = json.loads(sp.read_text()) if sp.exists() else {"prob": None, "reason": "not_scored"}
        prob = s.get("prob")
        f = {"key": d, "name_zh": DIS_ZH[d], "prob": None if prob is None else round(float(prob), 4),
             "t_neg": s.get("t_neg"), "t_pos": s.get("t_pos"), "t_f1": s.get("t_f1"),
             "status": s.get("status") if prob is not None else "pending",
             "spec95_flag": s.get("spec95_flag")}
        f["threshold_set"] = s.get("threshold_set")
        if prob is None:
            f["pending_reason"] = s.get("reason") or "model_pending"
        else:
            f["calibration"] = s.get("calibration")
            f["model"] = s.get("model")
        f["attention"] = attention_for(job, d, am)
        f.update(sentence=None, sentence_zh=None, sentences_all=[])
        findings.append(f)
    json.dump(am, open(amp, "w"), ensure_ascii=False, indent=1) if am else None
    mp = job.work / "measurements.json"
    meas = json.loads(mp.read_text()) if mp.exists() else {"_notes": {}, "_status": "pending"}
    src = meta.get("source_detect") or {}
    case = {
        "case_id": job.dir.name,                       # = backend job id (the site addresses live cases by job id)
        "source_case_id": meta.get("cid") or job.cid,
        "job_id": job.dir.name,
        "mock": False,
        "split": "live",
        "findings": findings,
        "report": {"status": "pending", "generated_findings": {}, "generated_findings_zh": {},
                   "generated_text": None, "generated_text_en": None, "impression": None, "impression_en": None},
        "measurements": meas,
        "status_rule": "positive: prob >= t_f1；suspicious: t_neg <= prob < t_f1；negative: prob < t_neg；"
                       "pending: 該疾病的 production 模型尚未上線（prob = null，不以其他數字代替）。"
                       "spec95_flag = prob > t_pos（train OOF 特異度 95% 門檻，僅供參考）。門檻來源見各 finding 的 threshold_set："
                       "一般為 Merlin method-1（train OOF）；骨折若影像來自外部來源，改用 CG phase-1 dev 擬合的外部門檻（同一規則）",
        "prob_source": "production 各疾病最佳模型 + Platt 校正（Merlin train OOF）；骨折依來源校正："
                       + ("Merlin 原校正" if src.get("source") == "merlin" else "外部來源校正（CG 10k phase-1 dev 擬合）"),
        "attention_source": "注意力圖來自輔助模型（E3_late OWL 線性探針的體素 CAM），與 prob 的 production 模型不同，兩者可能不一致",
        "attention_note_zh": ATT_NOTE_ZH,
        "label_source": None,
        "gt_positive_keys": None,
        "pred_positive_keys": [f["key"] for f in findings if f["status"] == "positive"],
        "pending_keys": [f["key"] for f in findings if f["status"] == "pending"],
        "meta": {k: meta.get(k) for k in ("source", "input_kind", "dataset", "phase", "manufacturer", "model", "institution",
                                          "age", "sex", "series_description", "slice_thickness", "raw_spacing", "flags")}
                | {"source_detect": src},
    }
    write_json(job.out / "case.json", case)
    job.timing("assemble_case", time.time() - t0)
    fmt = lambda f: "pend" if f["prob"] is None else f"{f['prob']:.3f}"  # noqa: E731
    print(f"case.json {case['case_id']}: " + " ".join(f"{f['key'][:6]}={fmt(f)}" for f in findings), flush=True)
    return case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    run(Job(ap.parse_args().job_dir))


if __name__ == "__main__":
    main()
