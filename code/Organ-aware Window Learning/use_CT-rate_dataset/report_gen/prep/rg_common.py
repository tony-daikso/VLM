"""Shared constants / helpers for CT-RATE report generation (port of Merlin report_gen). Standard library only."""
import re

FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
            "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion",
            "mosaic_attenuation_pattern", "peribronchial_thickening", "consolidation", "bronchiectasis",
            "interlobular_septal_thickening"]
ZH = {"medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
      "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化",
      "hiatal_hernia": "食道裂孔疝氣", "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫", "atelectasis": "肺塌陷",
      "lung_nodule": "肺結節", "lung_opacity": "肺浸潤", "pulmonary_fibrotic_sequela": "纖維化後遺症",
      "pleural_effusion": "肋膜積液", "mosaic_attenuation_pattern": "馬賽克衰減", "peribronchial_thickening": "支氣管周圍增厚",
      "consolidation": "實質化", "bronchiectasis": "支氣管擴張", "interlobular_septal_thickening": "小葉間隔增厚"}
POS = {"present", "probable"}          # v6 binarisation (run_disease18.binarise): uncertain -> masked
STATUSES = ["present", "probable", "uncertain", "absent", "unmentioned"]

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])|\s{2,}")


def parse_report(rep):
    """reports_ctrate.json report -> (findings, impression); "(none)" -> ""."""
    f, _, i = rep.partition("\n\nIMPRESSION:\n")
    f = f[len("FINDINGS:\n"):] if f.startswith("FINDINGS:\n") else f
    f, i = f.strip(), i.strip()
    return ("" if f == "(none)" else f), ("" if i == "(none)" else i)


def sentences(text):
    out = []
    for s in _SPLIT.split(text or ""):
        s = " ".join(s.split())
        if len(re.sub(r"[^A-Za-z]", "", s)) >= 3:
            out.append(s)
    return out


def skey(s):
    s = " ".join(s.lower().split())
    s = re.sub(r"^[\-•*\d]+[.)]?\s+", "", s)
    return s.rstrip(" .")


def norm_sent(s):
    s = " ".join(s.split())
    return s if s.endswith((".", "?", "!")) else s + "."


def map_quote(q, sents):
    """quote -> indices of report sentences it comes from (quote inside a sentence, or sentences inside the quote)."""
    qk = skey(q)
    if len(qk) < 3:
        return []
    keys = [skey(s) for s in sents]
    hit = [i for i, k in enumerate(keys) if qk in k]
    if hit:
        return hit[:1]
    return [i for i, k in enumerate(keys) if len(k) >= 10 and k in qk]
