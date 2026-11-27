"""Prompt building, yes/no token lookup and small pure helpers for the HoloCT
zero-shot CT-RATE evaluation.  No torch / GPU dependency, so it can be unit
tested anywhere.

Sources (HoloCT repo, github.com/alibaba-damo-academy/HoloCT @ 0d3b0a1):
  * system prompt + conversation layout:  inference/dataset/demo_dataset.py:61-82
      system  = "You are an AI medical assistant specialized in radiology."
      user    = [{"type": "video", ...}, {"type": "text", "text": prompt}]
  * chat template: checkpoint chat_template.jinja (Qwen3-VL), rendered with
      add_generation_prompt=True (inference/dataset/demo_dataset.py:113-115)
      -> "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n
          <|vision_start|><|video_pad|><|vision_end|>{prompt}<|im_end|>\n
          <|im_start|>assistant\n"
  * closed-ended VQA template: utils/corpus/prompt_templates.py:1382-1388
      VQA_templates["binary"][0] = "{q} (Yes/No)"            (line 1383)
      VQA_templates["binary"][2] = "Please answer with Yes or No: {q}" (1386)
  * screening/VQA decoding: greedy (README "Inference settings";
      inference/demo_utils.py:386 do_sample=False, num_beams=1).
  * CT-RATE VQA question wording (the data HoloCT trained on as
      "CT-RATE-long&short"/"CT-RATE-option"; HoloCT ships only file ids, the
      text comes from CT-RATE dataset/vqa/*_vqa.json): short_answer presence
      questions look like "Is there any evidence of X in the lung?" and are
      answered "Yes." / "No."
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Sequence, Tuple

SYSTEM_PROMPT = "You are an AI medical assistant specialized in radiology."

# (label key used in our label files, English phrase used inside the question).
# Lung nodule FIRST (requested); the rest in CT-RATE's official column order.
DISEASES: List[Tuple[str, str]] = [
    ("lung_nodule", "a lung nodule"),
    ("medical_material", "medical material"),
    ("arterial_wall_calcification", "arterial wall calcification"),
    ("cardiomegaly", "cardiomegaly"),
    ("pericardial_effusion", "pericardial effusion"),
    ("coronary_artery_wall_calcification", "coronary artery wall calcification"),
    ("hiatal_hernia", "a hiatal hernia"),
    ("lymphadenopathy", "lymphadenopathy"),
    ("emphysema", "emphysema"),
    ("atelectasis", "atelectasis"),
    ("lung_opacity", "lung opacity"),
    ("pulmonary_fibrotic_sequela", "pulmonary fibrotic sequela"),
    ("pleural_effusion", "pleural effusion"),
    ("mosaic_attenuation_pattern", "a mosaic attenuation pattern"),
    ("peribronchial_thickening", "peribronchial thickening"),
    ("consolidation", "consolidation"),
    ("bronchiectasis", "bronchiectasis"),
    ("interlobular_septal_thickening", "interlobular septal thickening"),
]
DISEASE_KEYS = [k for k, _ in DISEASES]

DISEASE_ZH = {
    "lung_nodule": "肺結節",
    "medical_material": "醫療器材",
    "arterial_wall_calcification": "動脈壁鈣化",
    "cardiomegaly": "心臟肥大",
    "pericardial_effusion": "心包膜積液",
    "coronary_artery_wall_calcification": "冠狀動脈壁鈣化",
    "hiatal_hernia": "食道裂孔疝氣",
    "lymphadenopathy": "淋巴結腫大",
    "emphysema": "肺氣腫",
    "atelectasis": "肺擴張不全",
    "lung_opacity": "肺部混濁",
    "pulmonary_fibrotic_sequela": "肺纖維化後遺症",
    "pleural_effusion": "肋膜積液",
    "mosaic_attenuation_pattern": "馬賽克狀衰減",
    "peribronchial_thickening": "支氣管周圍增厚",
    "consolidation": "實質化",
    "bronchiectasis": "支氣管擴張",
    "interlobular_septal_thickening": "小葉間隔增厚",
}

# Question templates.  {q} = "Is there {term} in this Chest CT image?"
# ("this Chest CT image" is CT-RATE VQA wording).
TEMPLATES: Dict[str, dict] = {
    # HoloCT VQA_templates["binary"][0] (prompt_templates.py:1383)  -- PRIMARY
    "holo_binary": {
        "fmt": "{q} (Yes/No)",
        "source": "HoloCT utils/corpus/prompt_templates.py:1383 VQA_templates['binary'][0]",
    },
    # HoloCT VQA_templates["binary"][2] (prompt_templates.py:1386)
    "holo_binary_please": {
        "fmt": "Please answer with Yes or No: {q}",
        "source": "HoloCT utils/corpus/prompt_templates.py:1386 VQA_templates['binary'][2]",
    },
    # Free-form phrasing validated on nano5 by the env agent (job 492084):
    # first token Yes/No with P(yes)+P(no) >= 0.99.
    "ask_yn": {
        "fmt": "Is there {term} in this CT scan? Answer yes or no.",
        "source": "nano5 smoke bench (READY_ENV.json), not a HoloCT template",
    },
}
DEFAULT_TEMPLATES = ["holo_binary", "ask_yn"]
PRIMARY_TEMPLATE = "holo_binary"


def base_question(term: str) -> str:
    return f"Is there {term} in this Chest CT image?"


def build_question(template: str, term: str) -> str:
    fmt = TEMPLATES[template]["fmt"]
    return fmt.format(q=base_question(term), term=term)


def build_prompt_list(templates: Sequence[str]) -> List[dict]:
    """Ordered list of all (template, disease) questions for one CT.
    Within each template the lung-nodule question comes first."""
    out = []
    for t in templates:
        if t not in TEMPLATES:
            raise KeyError(f"unknown template {t!r}; choose from {list(TEMPLATES)}")
        for qi, (key, term) in enumerate(DISEASES):
            out.append({"template": t, "disease": key, "q_idx": qi,
                        "question": build_question(t, term)})
    return out


def build_conv(question: str, ct_path: str) -> list:
    """Identical layout to HoloCT DemoDataset.sample (demo_dataset.py:61-82)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "video", "video": str(ct_path)},
            {"type": "text", "text": question},
        ]},
    ]


# ---------------------------------------------------------------- tokens
YES_VARIANTS = ["Yes", "yes", " Yes", " yes", "YES"]
NO_VARIANTS = ["No", "no", " No", " no", "NO"]


def resolve_yes_no_ids(tokenizer) -> dict:
    """Map each surface variant to its single token id.  Variants that do not
    encode to exactly one token are dropped (reported in 'skipped')."""
    res = {"yes": {}, "no": {}, "skipped": []}
    for side, variants in (("yes", YES_VARIANTS), ("no", NO_VARIANTS)):
        for v in variants:
            ids = tokenizer(v, add_special_tokens=False).input_ids
            if len(ids) == 1 and ids[0] != getattr(tokenizer, "unk_token_id", None):
                res[side][v] = int(ids[0])
            else:
                res["skipped"].append((v, list(ids)))
    for side, strict in (("yes", "Yes"), ("no", "No")):
        if strict not in res[side]:
            raise ValueError(f"'{strict}' is not a single token in this tokenizer")
    yes_ids = sorted(set(res["yes"].values()))
    no_ids = sorted(set(res["no"].values()))
    if set(yes_ids) & set(no_ids):
        raise ValueError("yes/no token ids overlap")
    res["yes_ids"], res["no_ids"] = yes_ids, no_ids
    res["strict_yes"], res["strict_no"] = res["yes"]["Yes"], res["no"]["No"]
    return res


def _logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def yes_no_from_logprobs(logprobs: Sequence[float], tok: dict) -> dict:
    """logprobs: full-vocab log-softmax for the answer position (list/array).
    score        = P(any yes variant) / (P(any yes) + P(any no))
                 = softmax(lse(yes logits), lse(no logits))[yes]
    score_strict = softmax(logit_Yes, logit_No)[Yes] (exact tokens only)."""
    ly = [float(logprobs[i]) for i in tok["yes_ids"]]
    ln = [float(logprobs[i]) for i in tok["no_ids"]]
    lse_y, lse_n = _logsumexp(ly), _logsumexp(ln)
    score = 1.0 / (1.0 + math.exp(lse_n - lse_y))
    lys, lns = float(logprobs[tok["strict_yes"]]), float(logprobs[tok["strict_no"]])
    score_strict = 1.0 / (1.0 + math.exp(lns - lys))
    return {
        "score": score,
        "score_strict": score_strict,
        "logp_Yes": lys, "logp_No": lns,
        "p_yes": math.exp(lse_y), "p_no": math.exp(lse_n),
        "yes_no_mass": math.exp(lse_y) + math.exp(lse_n),
    }


# ---------------------------------------------------------------- misc
def longest_common_prefix(seqs: Sequence[Sequence[int]]) -> int:
    if not seqs:
        return 0
    n = min(len(s) for s in seqs)
    first = seqs[0]
    for i in range(n):
        x = first[i]
        for s in seqs[1:]:
            if s[i] != x:
                return i
    return n


def sanity_selected(case_id: str, frac: float) -> bool:
    """Deterministic ~frac selection (stable across reruns / shards)."""
    if frac <= 0:
        return False
    h = int(hashlib.md5(case_id.encode()).hexdigest()[:8], 16)
    return (h % 10000) < round(frac * 10000)


_SUFFIX = re.compile(r"(\.nii\.gz|\.nii|\.nrrd|\.mha|\.npz)$", re.I)


def norm_case_id(x: str) -> str:
    x = str(x).strip().rsplit("/", 1)[-1]
    return _SUFFIX.sub("", x)
