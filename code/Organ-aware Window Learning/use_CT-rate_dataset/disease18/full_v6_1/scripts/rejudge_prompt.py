"""Prompts for the v6.1 targeted Qwen re-judgement (one finding of one report per request).

System prompt = the v6 prompt's shared sections, copied verbatim from prompt_CT-rate_v6.md ("About these reports",
"The five statuses", "Reading rules" incl. "Machine-translation wording"), then the v6 definition of the finding
being judged and of its neighbours (verbatim, detail lines dropped), then a task block written for v6.1.
The v6 answer is NOT shown to the model (independent second reading). Only text is used.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = open(os.path.join(HERE, "prompt_CT-rate_v6.md"), encoding="utf-8").read()
STATUSES = ["present", "probable", "uncertain", "absent", "unmentioned"]
EXAM_LINE = "Exam: chest CT, non-contrast unless the report says otherwise."


def _section(title, level="#"):
    m = re.search(rf"^{level} {re.escape(title)}\n(.*?)(?=^#{{1,{len(level)}}} )", V6, re.S | re.M)
    return m.group(1).strip()


def _definition(f):
    body = _section(f, "##")
    body = "\n".join(l for l in body.splitlines() if not l.startswith("- detail:"))
    return f"## {f}\n\n{body}"


STATUS_BLOCK = _section("The five statuses", "##")
READING_BLOCK = _section("Reading rules", "##")
ABOUT_BLOCK = _section("About these reports")

NEIGHBOURS = {
    "lung_opacity": ["lung_opacity", "lung_nodule", "consolidation"],
    "consolidation": ["consolidation", "lung_opacity"],
    "lung_nodule": ["lung_nodule", "lung_opacity"],
    "pleural_effusion": ["pleural_effusion"],
    "pericardial_effusion": ["pericardial_effusion"],
    "lymphadenopathy": ["lymphadenopathy"],
}

FOCUS = {
    "lung_opacity": """This report was set aside for a second reading of lung_opacity because its wording sits on the border of the definition (nodular or centrilobular patterns, scar-type or mosaic densities, measured ground-glass lesions). Apply the definition exactly. In particular:
- Ground-glass lesions described as nodular, as "ground-glass nodules", or as measured ground-glass areas of 30 mm or less: decide by how many there are.
  - `present` when the report describes them as multiple or uses a plural with no small count ("nodular ground glass densities are observed in the right lung lower lobe", "ground-glass nodules in the upper lobes of both lungs"), or calls them bilateral, diffuse, widespread, patchy, scattered, peripheral-subpleural, in several segments or in more than one lobe. This applies to "ground-glass nodules" too.
  - `uncertain` when the report describes one such lesion, or a small count confined to one lobe ("a nodular ground-glass density", "an 11 mm ground glass opacity area", "two ground-glass nodules in the left lower lobe", "a few millimetric nodular ground-glass densities in the left lower lobe superior segment").
- A solid or part-solid nodule, or a nodule of unstated density, does not count here.
- Crazy paving, tree-in-bud ("budding tree"), consolidation of any kind, infiltration or infiltrate (including "nodular infiltrates"), dependent or patchy or nonspecific density increase, haziness: `present`.
- Centrilobular or centriacinar nodules (including centriacinar or centrilobular ground-glass nodules) with no tree-in-bud word, mosaic attenuation or "mosaic density differences", septal or interstitial thickening, reticular or reticulonodular densities, and any density called sequela, fibrotic, scar, linear, band-like or strand-like do not count.
- Ground glass described around a nodule or mass ("halo") is a ground-glass opacity that is not nodular: `present`.""",
    "consolidation": """This report was set aside for a second reading of consolidation because the earlier reading called it positive or uncertain without a consolidation word in its evidence. Apply the definition exactly. In particular:
- `present` needs the word consolidation (or consolidated / consolidative) applied to the lung at this exam, in any spelling ("condolidation" counts), including "nodular consolidation", "pneumonic consolidation" and "ground glass consolidations".
- Infiltration, infiltrate, "pneumonic infiltration", pneumonia, ground-glass density, "density increase", "areas that tend to coalesce", atelectasis on its own: do not count. With nothing else bearing on consolidation they leave it `unmentioned`; a general denial elsewhere ("no active infiltration or mass lesion", "both lungs are natural") makes it `absent`.
- Air bronchogram without a consolidation word, "atelectasis or consolidation", "consolidation-atelectasis", and a consolidation word that is itself hedged ("consolidation cannot be excluded", "consolidation?"): `uncertain`.""",
    "lung_nodule": """This report was set aside for a second reading of lung_nodule because the earlier reading called it positive on a consolidation phrase. Apply the definition exactly. In particular:
- "nodular" used as the shape of consolidations or infiltrates ("nodular consolidation", "nodular-patchy consolidations", "patchy-nodular ground glass consolidations", "nodular ground glass consolidations", "nodular infiltrates") is the "nodular consolidation / nodular infiltration" wording of the definition: `uncertain`, unless a nodule, mass, granuloma or "nodular ground-glass density/opacity/area" is described elsewhere in the lung, which makes it `present`.
- "nodular ground-glass density", "nodular ground-glass areas", "nodular opacity", "nodular density", a ground-glass nodule, a measured focal ground-glass lesion of 30 mm or less, a lung mass or a parenchymal tumour lesion: `present`.
- Nodules of other organs, lymph nodes, pleural lesions and reticulonodular patterns do not count.""",
}

MT_BLOCK = """# Lost negation

The reports were machine-translated from Turkish, and the translation sometimes drops the Turkish negative ending (-madi / -medi). A routine template denial then reads as a positive finding: "Active infiltration or mass lesion was not detected" comes out as "Active infiltration or mass lesion was detected", "Pericardial effusion-thickening was not observed" comes out as "Pericardial effusion-thickening is observed", and "No lymph nodes of pathological size and appearance were observed in both axillary regions and the mediastinum" comes out as "Lymph nodes in pathological size and appearance were observed in both axillary regions and the mediastinum".

A text rule has checked the sentence(s) listed in the user message under "Lost denials" and found that each is such a template denial whose negation was lost (it has the template's shape and none of the details a real finding would carry). Read each listed sentence as its denial:
- "Active infiltration or mass lesion is/was detected" (and "mass or infiltrative lesion", "nodular or infiltrative lesion", "mass-nodule-infiltration"): read "No active infiltration or mass lesion was detected". It is the general denial of the reading rules, which makes lung_opacity, consolidation and lung_nodule `absent` unless something else in the report describes them. When the sentence goes on with a second clause ("..., and there are millimetric nonspecific nodules", "..., there are sequelae changes"), only the template clause is negated; the second clause is a real statement.
- Effusion templates ("pericardial-pleural effusion or increased thickness", "pleural effusion-thickening", "contusion, pleural effusion or pneumothorax", "pericardial and pleural effusion were observed"): read them as denying every effusion they name.
- Lymph node templates ("lymph nodes in pathological size and appearance were observed in <regions>"): read "no lymph nodes of pathological size and appearance were observed in <regions>".
Then judge the finding from the whole report read that way. Other statements about the finding elsewhere in the report keep their normal weight: a lesion, effusion or node described elsewhere still counts (a described finding outranks a general denial). Answer `lost_negation` with "yes"."""

OUTPUT_BLOCK = """# Output

Fill the JSON schema, in this order:
1. `why`: one or two short sentences in English naming the rule you applied.
2. `lost_negation`: "yes" when the user message lists lost denials, otherwise "not_flagged".
3. `quotes`: up to three exact substrings of the report that the status rests on (empty only for `unmentioned`). Copy them character for character.
4. `status`: one of present / probable / uncertain / absent / unmentioned for the one finding named in the user message."""


def system_prompt(finding, mt):
    parts = ["You will read one chest CT report from CT-RATE (a university hospital in Turkey) and record what it says "
             f"about ONE chest finding: `{finding}`. An earlier reading of this report was flagged for review; read the "
             "report yourself from scratch.",
             "# About these reports\n\n" + ABOUT_BLOCK,
             "# Statuses\n\n" + STATUS_BLOCK,
             "# Reading rules\n\n" + READING_BLOCK,
             "# Definitions\n\nEach definition lists what gets each status. A finding counts at any size or severity "
             "unless the definition sets a cut. You judge only `" + finding + "`; the other definitions are given so "
             "you can tell where it ends.\n\n" + "\n\n".join(_definition(f) for f in NEIGHBOURS[finding])]
    if finding in FOCUS:
        parts.append("# Focus for this reading\n\n" + FOCUS[finding])
    if mt:
        parts.append(MT_BLOCK)
    parts.append(OUTPUT_BLOCK)
    return "\n\n".join(parts)


def user_message(report, finding, mt_sentences):
    s = f"{EXAM_LINE}\n\n# Report\n\n{report}\n\n# Task\n\nFinding to judge: `{finding}`."
    if mt_sentences:
        s += "\n\nLost denials (read each as its denial):\n" + "\n".join(f"- {x}" for x in mt_sentences)
    return s


SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["why", "lost_negation", "quotes", "status"],
          "properties": {"why": {"type": "string"},
                         "lost_negation": {"type": "string", "enum": ["yes", "no", "unclear", "not_flagged"]},
                         "quotes": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                         "status": {"type": "string", "enum": STATUSES}}}


def body(report, finding, mt_sentences, model="qwen", max_tokens=1500):
    return {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system_prompt(finding, bool(mt_sentences))},
                         {"role": "user", "content": user_message(report, finding, mt_sentences)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "rejudge", "schema": SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False}}


if __name__ == "__main__":  # write the prompt pieces once each, plus how they are assembled
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "prompts_v6_1.md")
    H = lambda t: f"\n\n{'=' * 100}\n# {t}\n{'=' * 100}\n\n"
    with open(out, "w", encoding="utf-8") as fo:
        fo.write("# v6.1 targeted re-judge prompt (Qwen, guided JSON, temperature 0, thinking off)\n\n"
                 "System prompt = [opening line] + [About] + [Statuses] + [Reading rules] + [Definitions of the finding "
                 "and its neighbours, verbatim from prompt_CT-rate_v6.md, detail lines dropped] + [Focus block, if any] "
                 "+ [Lost-negation block, only when the rule found lost denials] + [Output block]. The v6 answer is not "
                 "shown. Neighbours: " + json.dumps(NEIGHBOURS) + "\n")
        fo.write(H("OPENING LINE (finding = lung_opacity as example)"))
        fo.write(system_prompt("lung_opacity", False).split("\n\n")[0])
        fo.write(H("ABOUT / STATUSES / READING RULES (verbatim from prompt_CT-rate_v6.md)"))
        fo.write("# About these reports\n\n" + ABOUT_BLOCK + "\n\n# Statuses\n\n" + STATUS_BLOCK +
                 "\n\n# Reading rules\n\n" + READING_BLOCK)
        fo.write(H("DEFINITIONS (verbatim from prompt_CT-rate_v6.md, detail lines dropped)"))
        fo.write("\n\n".join(_definition(f) for f in NEIGHBOURS))
        for f, t in FOCUS.items():
            fo.write(H(f"FOCUS BLOCK: {f} (written for v6.1)"))
            fo.write(t)
        fo.write(H("LOST-NEGATION BLOCK (written for v6.1)"))
        fo.write(MT_BLOCK)
        fo.write(H("OUTPUT BLOCK"))
        fo.write(OUTPUT_BLOCK)
        fo.write(H("USER MESSAGE TEMPLATE"))
        fo.write(user_message("<FINDINGS / IMPRESSION text>", "<finding>", ["<lost-denial sentence>"]))
        fo.write(H("JSON SCHEMA"))
        fo.write(json.dumps(SCHEMA, indent=2) + "\n")
    print("wrote", out)
