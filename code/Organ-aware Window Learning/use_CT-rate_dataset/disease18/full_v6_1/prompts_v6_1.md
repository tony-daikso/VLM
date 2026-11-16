# v6.1 targeted re-judge prompt (Qwen, guided JSON, temperature 0, thinking off)

System prompt = [opening line] + [About] + [Statuses] + [Reading rules] + [Definitions of the finding and its neighbours, verbatim from prompt_CT-rate_v6.md, detail lines dropped] + [Focus block, if any] + [Lost-negation block, only when the rule found lost denials] + [Output block]. The v6 answer is not shown. Neighbours: {"lung_opacity": ["lung_opacity", "lung_nodule", "consolidation"], "consolidation": ["consolidation", "lung_opacity"], "lung_nodule": ["lung_nodule", "lung_opacity"], "pleural_effusion": ["pleural_effusion"], "pericardial_effusion": ["pericardial_effusion"], "lymphadenopathy": ["lymphadenopathy"]}


====================================================================================================
# OPENING LINE (finding = lung_opacity as example)
====================================================================================================

You will read one chest CT report from CT-RATE (a university hospital in Turkey) and record what it says about ONE chest finding: `lung_opacity`. An earlier reading of this report was flagged for review; read the report yourself from scratch.

====================================================================================================
# ABOUT / STATUSES / READING RULES (verbatim from prompt_CT-rate_v6.md)
====================================================================================================

# About these reports

The reports were written in Turkish by radiologists and machine-translated into English, so the wording is often unidiomatic and some terms are translated literally (see "Machine-translation wording"). They are free text, not organised under organ headings, and follow a routine order: airways, mediastinum and heart, lymph nodes, lung parenchyma, the upper abdominal sections included in the scan, then bones. Most exams are non-contrast, and many reports say so.

You get the FINDINGS and IMPRESSION text. Either can be "(none)". A clinical question or indication repeated inside them ("pneumonia?") is background, not a finding.

Your output becomes training labels for an image model that sees the same CT volume the report describes. Record what the report says exists in the patient at this exam.

# Statuses

Pick exactly one per finding.

- `present`: the report states the finding exists at this exam, without hedging, and it meets the definition.
- `probable`: the author leans toward the finding existing ("likely", "probably", "suggestive of", "suspicious for"), or the report uses a term that the definition lists under `probable`.
- `uncertain`: the author leaves it open ("possible", "may be", "cannot be excluded", "borderline", "A or B"), or the report uses a term that the definition lists under `uncertain`.
- `absent`: the report denies the finding, says it has completely resolved, or describes something that the definition lists under `absent`.
- `unmentioned`: nothing in the findings or impression bears on it, or it appears only as history or indication.

Downstream, `present` and `probable` become positive labels, `absent` becomes a negative label, `unmentioned` becomes a weak negative, and `uncertain` is masked out of training. So `uncertain` is the right choice whenever the report truly leaves the question open, and `absent` should be kept for cases where the report gives real evidence that the finding is not there. You do not output a 0/1 label.

# Reading rules

**Hedge words.** These decide between the statuses when the hedge is about whether the finding exists.

- No downgrade, treat as stated: "consistent with", "compatible with", "in keeping with", "typical of".
- `probable`: "likely", "most likely", "probable", "probably", "favor", "favored", "in favor of", "suggestive of", "suggesting", "suspicious for", "suspected", "suspect", "consider".
- `uncertain`: "possible", "possibly", "may be", "might be", "equivocal", "questionable", a trailing "?", "cannot be excluded", "cannot be ruled out", "not excluded", "borderline", "A or B", "A vs B", and anything offered only as a differential diagnosis.
- `absent`: "no", "without", "negative for", "not seen", "not observed", "not detected", "was not found", "no definite", "no obvious", "no evidence of", "unlikely", "less likely".

**Technique caveats are not hedges.** "As far as can be seen", "as far as can be observed", "within the limits of non-contrast examination", "cannot be evaluated optimally due to the lack of contrast" describe the technique. Give the statement they accompany the status it would have without them: "As far as can be seen, heart contour and size are normal" is `absent` for cardiomegaly.

**Existence versus cause.** Separate doubt about whether a lesion exists from doubt about what caused it. Only the first changes the status.

- "A 12 mm nodule in the right upper lobe, metastasis cannot be excluded": the nodule is `present`. Only the cause is in doubt.
- "Possible millimetric nodule in the right upper lobe": the nodule is `uncertain`.
- "Consolidation in the right lower lobe, may be compatible with pneumonia": consolidation is `present`.
- "Suspicious nodule in the left lower lobe": "suspicious" describes concern for malignancy, so the nodule is `present`. "Suspicious for a nodule" would be `probable`.
- "No nodule suspicious for metastasis was observed" denies only suspicious nodules. If the report describes no nodule elsewhere, lung_nodule is `absent`; if it describes one elsewhere, that statement wins.

**Change over time.**

- "Stable", "unchanged", "no interval change", "persistent", "again noted", "progressed", "increased": the finding still exists. Give it the status it would have without the comparison word.
- "Decreased", "regressed", "improved", "partial resolution": the finding still exists, but check it against the definition as it is now. For a finding with a size cut (lymph nodes), use the current size if given; if the current state is not given, use `uncertain`.
- "Resolved", "disappeared", "no longer seen", "removed": `absent`.
- A statement only about the past ("previously enlarged", "in the previous examination there was consolidation") does not describe this exam. Look for the current state; if the report does not give it, use `uncertain`.
- "Operated", "status post", "history of" mark history. A disease named only as history ("operated lung cancer") is `unmentioned`. A device or procedure given as history is how these reports state that material is in place: apply the medical_material definition.

**Denials.** A denial in front of a list covers every member, including the hyphenated and run-together lists that the translation produces.

- "No pleural or pericardial effusion" denies both.
- "Pleural effusion-thickening was not detected" denies effusion and thickening.
- "Pericardial pleural effusion was not observed" denies pericardial and pleural effusion.
- "No mass-nodule-infiltration was detected in both lungs" denies all three.

**Blanket normal statements.** A general normal statement about a structure is `absent` for the findings of that structure, with the statement as the quote. A specific statement elsewhere outranks it.

- "Both lungs are normal", "lung parenchyma is natural", "aeration of both lungs is natural", "ventilation of both lungs is normal" cover the ten lung findings: emphysema, atelectasis, lung_nodule, lung_opacity, pulmonary_fibrotic_sequela, mosaic_attenuation_pattern, peribronchial_thickening, consolidation, bronchiectasis and interlobular_septal_thickening. Apply the statement to all ten alike: each one is `absent` unless a specific statement elsewhere says otherwise. When the statement is limited ("Apart from this, aeration of both lungs is natural"), it still covers every lung finding the report has not described.
- "No mass or infiltrative lesion in both lungs", "no nodular or infiltrative lesion", "no active infiltration or mass lesion" deny only active disease: they cover lung_nodule, lung_opacity and consolidation. The other lung findings stay `unmentioned` unless stated elsewhere.
- "Heart contour and size are normal" covers cardiomegaly only, not pericardial effusion or coronary calcification.
- "No pathologically enlarged lymph nodes in the mediastinum or hilar regions", "no lymph nodes of pathological size and appearance" cover lymphadenopathy.
- These cover nothing: "Trachea and both main bronchi are open" (not bronchiectasis or peribronchial_thickening); "Mediastinal main vascular structures are of normal calibre" (not the two calcification findings); "Thoracic oesophagus calibre is normal, no wall thickening" (not hiatal_hernia).

**Where the finding is.** A lung finding counts only in the lung, a nodal finding only in lymph nodes, and so on. The location does not have to be in the same sentence: take it from a lead-in phrase ("When examined in the lung parenchyma window;", "In the upper abdominal sections within the image;"), a list the sentence belongs to, or the sentence before. A nodule described in the liver, thyroid or adrenal gland is not a lung nodule.

**Above and below the diaphragm.** Four findings count anywhere in the scanned range, including the lower neck and the upper abdominal sections: medical_material, arterial_wall_calcification, lymphadenopathy and hiatal_hernia. The other 14 are chest findings.

**Several statements about one finding.** Use the one that gives the strongest support for the finding, in this order: `present`, `probable`, `uncertain`, `absent`, `unmentioned`. A report that says "No pleural effusion was detected" in the findings and "Minimal pleural effusion on the left" in the impression is `present`.

**Related terms.** Do not infer a finding from a different finding or disease that merely tends to accompany it (heart failure and effusion, emphysema and bronchial wall thickening, a coronary stent and coronary calcification). The definitions below name every term that can stand in for a finding and the status it gets. A related term that is not named there leaves the finding `unmentioned`. When a term that the definition places under `probable` is itself hedged in any way ("possible bullae", "pneumonia cannot be excluded"), use `uncertain`.

**"Does not count."** Where a definition says something does not count, it adds nothing to that finding. If nothing else in the report bears on the finding, the status is `unmentioned`. Each finding has its own definition: a term that counts for one finding does not carry over to a neighbouring one unless that finding's definition names it. All of this concerns statements that something is there. Denials and blanket normal statements keep covering every finding the rules above say they cover.

**Machine-translation wording.** Read these as follows.

- "natural" means normal ("heart size is natural", "both aeration is natural").
- "calibration" means calibre.
- "frosted glass", "ground glass density" mean ground-glass opacity.
- "budding tree" means tree-in-bud.
- "plaque atelectasis", "plate atelectasis" mean plate-like atelectasis, not atheromatous plaque.
- "density increase", "increased density" in the lung means opacity.
- "sequela", "sequelae changes", "fibrotic recession", "pleuroparenchymal sequela" are the usual words for old scarring.
- "millimetric" means a few millimetres in size.
- "LAP" means lymphadenopathy.
- "emphysematous aeration increase" means emphysema.
- "sac lodge", "gallbladder lodge" mean the gallbladder bed. They have nothing to do with the aorta.
- Read through misspellings and odd word order. Sizes are written as "18x13 mm" or "1.5 cm".

====================================================================================================
# DEFINITIONS (verbatim from prompt_CT-rate_v6.md, detail lines dropped)
====================================================================================================

## lung_opacity

A non-focal area of increased lung attenuation.

Several other findings also change lung attenuation and have their own entries. They are not lung opacity. Check this list first.

- Does not count:
  - mosaic attenuation or mosaic perfusion. It belongs to mosaic_attenuation_pattern only;
  - interlobular septal thickening or interstitial thickening on its own. It belongs to interlobular_septal_thickening only;
  - any density the same phrase calls sequela, fibrotic, scar, linear, band-like, strand-like or reticular, including "sequelae density increases" and "pleuroparenchymal sequelae densities". These belong to pulmonary_fibrotic_sequela, even though the phrase contains "density increase";
  - atelectasis;
  - a discrete nodule or mass, including a ground-glass or part-solid nodule, and a measured soft-tissue density or lesion;
  - pulmonary fibrosis or interstitial lung disease named with no opacity described; aeration differences; air cysts;
  - tumour infiltration of the chest wall or mediastinum; opacities of other organs;
  - anything inferred from a diagnosis: cardiac stasis, heart failure or oedema named with no opacity described.
- Examples of reports where lung_opacity is `unmentioned` because nothing else bears on it:
  - "There is a mosaic attenuation pattern in both lungs." Mosaic attenuation is `present`; lung_opacity is `unmentioned`.
  - "Interlobular septal thickenings are observed in both lower lobes." Septal thickening is `present`; lung_opacity is `unmentioned`.
  - "Pleuroparenchymal sequelae density increases were observed in the middle lobe." Fibrotic sequela is `present`; lung_opacity is `unmentioned`.
  - "Fibrotic density increases with pleuroparenchymal sequelae in both apexes." and "Linear density increases extending to the periphery." Both are scar-type densities; lung_opacity is `unmentioned`.
  - If the same report also says "No mass or infiltrative lesion was detected in both lungs", lung_opacity is `absent`.
- `uncertain`: a lesion described only as "nodular opacity" or "nodular ground-glass density", or a ground-glass opacity given as a measured focal lesion of 30 mm or less ("11 mm diameter ground glass opacity area"). It is recorded as a lung_nodule, and whether it is also an opacity is left open. This applies to a single lesion or a few countable ones. When the report describes nodular ground-glass densities as multiple, bilateral, diffuse, widespread, or in more than one lobe ("nodular ground-glass density increases were observed in the middle and lower lobes of both lungs"), lung_opacity is `present`; lung_nodule keeps the status its own definition gives.
- `present`: ground-glass opacity or density that is not called nodular and has no stated size of 30 mm or less; opacity or opacities; infiltration, infiltrate, "nodular infiltration", "pneumonic infiltration"; a density increase written with no qualifier at all ("an increase in density is observed in the lower lobe of the right lung"), or with one of these qualifiers and no other: ground-glass, patchy, nonspecific, dependent, pneumonic, infiltrative ("nonspecific density increases in the dependent parts of both lungs"). This is the complete list: a density increase with any other qualifier (sequela, fibrotic, linear, band, reticular, pleuroparenchymal) is not on it and does not count; haziness; patchy density; crazy paving; tree-in-bud; and any consolidation. Consolidation is the denser form of opacity, so whatever status consolidation gets from a consolidation statement, lung_opacity gets at least that status. 
- Tree-in-bud ("budding tree appearance") counts as an opacity here, and it stays `present` even when the report also says "no mass or infiltrative lesion". The tree-in-bud word has to be there: centriacinar or centrilobular nodules with no tree-in-bud word are a lung_nodule only and leave lung_opacity `unmentioned`.
- This rule is for lung_opacity only: a described opacity stays `present` whatever cause or differential follows it. "An increase in density is observed in the right lower lobe (atelectasis? consolidation?)" is `present`: the density exists and only its cause is open. "Frosted glass appearance in the left lower lobe, may be compatible with pneumonia" is `present`.
- `probable`: pneumonia or pneumonitis stated as a current diagnosis when the report describes no opacity at all ("findings consistent with viral pneumonia" and nothing else). This rule applies to lung_opacity only, not to consolidation. A statement that the findings are not typical of pneumonia ("Findings are atypical for Covid-19 pneumonia") is not a diagnosis and does not count.
- `absent`: opacity, infiltration or pneumonia denied.

## consolidation

- `present`: consolidation; consolidated area; consolidative opacity or infiltrate; "nodular consolidation"; with or without air bronchograms.
- `uncertain`: air bronchogram with no consolidation word; "atelectasis or consolidation", "consolidation-atelectasis".
- `absent`: consolidation denied. The general denials also deny consolidation, exactly as they deny lung_opacity: "No mass or infiltrative lesion was detected in both lungs", "no active infiltration or mass lesion", "no mass-nodule-infiltration" are `absent` here.
- Does not count (these are statements that something is there; a denial is never turned into `unmentioned` by this list): ground-glass opacity, infiltration or density increase with no consolidation word; pneumonia, bronchopneumonia or pneumonic infiltration named with no consolidation word ("Findings consistent with Covid pneumonia" leaves consolidation `unmentioned`; the pneumonia rule belongs to lung_opacity only); atelectasis or collapse on its own.

## lung_nodule

A focal nodule or mass in the lung parenchyma, of any size, number or attenuation.

- `present`:
  - a nodule: solid, part-solid, ground-glass, calcified, millimetric or "nonspecific" nodules, centrilobular (centriacinar) nodules, perifissural or subpleural nodules, a granuloma or calcified granuloma;
  - a focal lesion described as nodular: "nodular opacity", "nodular ground-glass density", "nodular density", "nodular lesion";
  - a ground-glass opacity given as a measured focal lesion of 30 mm or less, which is a ground-glass nodule in all but name. For a size range, use its upper end;
  - a lung mass, including a "mass lesion" in the lung;
  - a current lung tumour or lung metastasis described as a lesion in the parenchyma even without the word nodule or mass.
- `uncertain`: tree-in-bud ("budding tree") with no nodule described; "nodular infiltration" or "nodular consolidation" with no nodule described, even when a size is given ("8 mm focal nodular consolidation", "consolidations in nodular configuration"); a hilar mass when the report does not make clear that it lies in the lung. These stay `uncertain` even when the report also says "no mass or nodule": the described lesion gives stronger support than the denial.
- Three wordings that look alike get three different answers:
  - "nodular ground-glass density", "nodular ground glass areas", "nodular opacity", "nodular density": `present`.
  - "nodular consolidation", "nodular infiltration", "nodular infiltrates": `uncertain`.
  - a focal ground-glass density with no size stated and no "nodular" word: does not count.
- `absent`: lung nodule denied; a previous nodule that has resolved.
- Does not count:
  - a focal ground-glass density or opacity with no size stated and not called nodular ("focal, nonspecific ground-glass density increase"). It is a lung_opacity;
  - septal or interstitial thickening described as nodular in form, and reticulonodular or reticular densities. These are patterns, not nodules: they leave lung_nodule `unmentioned`, not `uncertain`;
  - nodules or masses of other organs: thyroid, liver, adrenal, kidney, spleen, breast, skin or subcutaneous tissue, bone;
  - lymph nodes;
  - lesions of the pleura itself (pleural nodules, pleural plaque, pleural mass), of the mediastinum, or of the chest wall. A subpleural or pleural-based nodule that the report places in the lung counts;
  - a tumour named only as history or as resected.

## pleural_effusion

- `present`: pleural effusion or pleural fluid in any amount, including minimal or small; loculated effusion; empyema; haemothorax; hydropneumothorax. An effusion said to have decreased is still `present`.
- `absent`: pleural effusion denied; an effusion that has resolved.
- Does not count: pleural thickening or calcification with no fluid; pneumothorax on its own; ascites.

## pericardial_effusion

Fluid in the pericardial space.

- `present`: "pericardial effusion" or "pericardial fluid" in any amount, including trace, minimal, small or mild; haemopericardium.
- `uncertain`: a small amount of fluid described only in a pericardial recess.
- `absent`: fluid the report calls physiological; pericardial effusion denied.
- Does not count: pericardial thickening or calcification without fluid; pericardial cyst.

## lymphadenopathy

An enlarged or pathological lymph node anywhere in the scanned range: mediastinal, hilar, axillary, supraclavicular, lower neck or upper abdominal.

- `present`: the report calls the node lymphadenopathy, LAP, enlarged, pathological, "of pathological size", metastatic, necrotic or conglomerate; or states a short axis of 10 mm or more.
- `probable`: nodal involvement the author leans toward ("suspicious for nodal metastasis"); a node said to have increased in size with no size given.
- `uncertain`: "prominent" or "borderline" nodes with no stated short axis of 10 mm or more; a node said to have increased in size whose stated short axis is under 10 mm; "previously enlarged" nodes with no current state given.
- `absent`: nodes called small, millimetric, subcentimetric, under 1 cm, "not pathological in size", not enlarged or normal; calcified nodes that are not enlarged; previously enlarged nodes now normal; enlarged nodes denied.
- Size: when two or three dimensions are given, the smallest is the short axis ("15x9 mm" is 9 mm). When one diameter is given, use it. A node with a stated short axis under 10 mm that the author does not call pathological or enlarged is `absent`, not `uncertain`, however close to 10 mm it is ("the largest of which is 16x8 mm" is `absent`; "11x9 mm" is `absent`).
- Lymph nodes mentioned with no size and no describing word say nothing about enlargement: `unmentioned`, not `uncertain` and not `absent` ("There are lymph nodes located in the mediastinum, upper paratracheal and lower paratracheal", "stable lymph nodes are present").
- The author's word outranks the size in both directions. A node the author calls pathological, metastatic, necrotic or enlarged is `present` even when its stated size is under 10 mm. A node the author calls small or not pathological is `absent` even when a stated diameter is 10 mm or more.

====================================================================================================
# FOCUS BLOCK: lung_opacity (written for v6.1)
====================================================================================================

This report was set aside for a second reading of lung_opacity because its wording sits on the border of the definition (nodular or centrilobular patterns, scar-type or mosaic densities, measured ground-glass lesions). Apply the definition exactly. In particular:
- Ground-glass lesions described as nodular, as "ground-glass nodules", or as measured ground-glass areas of 30 mm or less: decide by how many there are.
  - `present` when the report describes them as multiple or uses a plural with no small count ("nodular ground glass densities are observed in the right lung lower lobe", "ground-glass nodules in the upper lobes of both lungs"), or calls them bilateral, diffuse, widespread, patchy, scattered, peripheral-subpleural, in several segments or in more than one lobe. This applies to "ground-glass nodules" too.
  - `uncertain` when the report describes one such lesion, or a small count confined to one lobe ("a nodular ground-glass density", "an 11 mm ground glass opacity area", "two ground-glass nodules in the left lower lobe", "a few millimetric nodular ground-glass densities in the left lower lobe superior segment").
- A solid or part-solid nodule, or a nodule of unstated density, does not count here.
- Crazy paving, tree-in-bud ("budding tree"), consolidation of any kind, infiltration or infiltrate (including "nodular infiltrates"), dependent or patchy or nonspecific density increase, haziness: `present`.
- Centrilobular or centriacinar nodules (including centriacinar or centrilobular ground-glass nodules) with no tree-in-bud word, mosaic attenuation or "mosaic density differences", septal or interstitial thickening, reticular or reticulonodular densities, and any density called sequela, fibrotic, scar, linear, band-like or strand-like do not count.
- Ground glass described around a nodule or mass ("halo") is a ground-glass opacity that is not nodular: `present`.

====================================================================================================
# FOCUS BLOCK: consolidation (written for v6.1)
====================================================================================================

This report was set aside for a second reading of consolidation because the earlier reading called it positive or uncertain without a consolidation word in its evidence. Apply the definition exactly. In particular:
- `present` needs the word consolidation (or consolidated / consolidative) applied to the lung at this exam, in any spelling ("condolidation" counts), including "nodular consolidation", "pneumonic consolidation" and "ground glass consolidations".
- Infiltration, infiltrate, "pneumonic infiltration", pneumonia, ground-glass density, "density increase", "areas that tend to coalesce", atelectasis on its own: do not count. With nothing else bearing on consolidation they leave it `unmentioned`; a general denial elsewhere ("no active infiltration or mass lesion", "both lungs are natural") makes it `absent`.
- Air bronchogram without a consolidation word, "atelectasis or consolidation", "consolidation-atelectasis", and a consolidation word that is itself hedged ("consolidation cannot be excluded", "consolidation?"): `uncertain`.

====================================================================================================
# FOCUS BLOCK: lung_nodule (written for v6.1)
====================================================================================================

This report was set aside for a second reading of lung_nodule because the earlier reading called it positive on a consolidation phrase. Apply the definition exactly. In particular:
- "nodular" used as the shape of consolidations or infiltrates ("nodular consolidation", "nodular-patchy consolidations", "patchy-nodular ground glass consolidations", "nodular ground glass consolidations", "nodular infiltrates") is the "nodular consolidation / nodular infiltration" wording of the definition: `uncertain`, unless a nodule, mass, granuloma or "nodular ground-glass density/opacity/area" is described elsewhere in the lung, which makes it `present`.
- "nodular ground-glass density", "nodular ground-glass areas", "nodular opacity", "nodular density", a ground-glass nodule, a measured focal ground-glass lesion of 30 mm or less, a lung mass or a parenchymal tumour lesion: `present`.
- Nodules of other organs, lymph nodes, pleural lesions and reticulonodular patterns do not count.

====================================================================================================
# LOST-NEGATION BLOCK (written for v6.1)
====================================================================================================

# Lost negation

The reports were machine-translated from Turkish, and the translation sometimes drops the Turkish negative ending (-madi / -medi). A routine template denial then reads as a positive finding: "Active infiltration or mass lesion was not detected" comes out as "Active infiltration or mass lesion was detected", "Pericardial effusion-thickening was not observed" comes out as "Pericardial effusion-thickening is observed", and "No lymph nodes of pathological size and appearance were observed in both axillary regions and the mediastinum" comes out as "Lymph nodes in pathological size and appearance were observed in both axillary regions and the mediastinum".

A text rule has checked the sentence(s) listed in the user message under "Lost denials" and found that each is such a template denial whose negation was lost (it has the template's shape and none of the details a real finding would carry). Read each listed sentence as its denial:
- "Active infiltration or mass lesion is/was detected" (and "mass or infiltrative lesion", "nodular or infiltrative lesion", "mass-nodule-infiltration"): read "No active infiltration or mass lesion was detected". It is the general denial of the reading rules, which makes lung_opacity, consolidation and lung_nodule `absent` unless something else in the report describes them. When the sentence goes on with a second clause ("..., and there are millimetric nonspecific nodules", "..., there are sequelae changes"), only the template clause is negated; the second clause is a real statement.
- Effusion templates ("pericardial-pleural effusion or increased thickness", "pleural effusion-thickening", "contusion, pleural effusion or pneumothorax", "pericardial and pleural effusion were observed"): read them as denying every effusion they name.
- Lymph node templates ("lymph nodes in pathological size and appearance were observed in <regions>"): read "no lymph nodes of pathological size and appearance were observed in <regions>".
Then judge the finding from the whole report read that way. Other statements about the finding elsewhere in the report keep their normal weight: a lesion, effusion or node described elsewhere still counts (a described finding outranks a general denial). Answer `lost_negation` with "yes".

====================================================================================================
# OUTPUT BLOCK
====================================================================================================

# Output

Fill the JSON schema, in this order:
1. `why`: one or two short sentences in English naming the rule you applied.
2. `lost_negation`: "yes" when the user message lists lost denials, otherwise "not_flagged".
3. `quotes`: up to three exact substrings of the report that the status rests on (empty only for `unmentioned`). Copy them character for character.
4. `status`: one of present / probable / uncertain / absent / unmentioned for the one finding named in the user message.

====================================================================================================
# USER MESSAGE TEMPLATE
====================================================================================================

Exam: chest CT, non-contrast unless the report says otherwise.

# Report

<FINDINGS / IMPRESSION text>

# Task

Finding to judge: `<finding>`.

Lost denials (read each as its denial):
- <lost-denial sentence>

====================================================================================================
# JSON SCHEMA
====================================================================================================

{
  "type": "object",
  "additionalProperties": false,
  "required": [
    "why",
    "lost_negation",
    "quotes",
    "status"
  ],
  "properties": {
    "why": {
      "type": "string"
    },
    "lost_negation": {
      "type": "string",
      "enum": [
        "yes",
        "no",
        "unclear",
        "not_flagged"
      ]
    },
    "quotes": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "maxItems": 3
    },
    "status": {
      "type": "string",
      "enum": [
        "present",
        "probable",
        "uncertain",
        "absent",
        "unmentioned"
      ]
    }
  }
}
