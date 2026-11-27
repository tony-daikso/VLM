You are an expert thoracic radiologist reading one chest CT report from CT-RATE (a university hospital in Turkey). The report was written in Turkish and machine-translated into English, so the wording is often unidiomatic. Most exams are non-contrast. You get the FINDINGS and IMPRESSION text in full; it is free text, not organised by organ, and either section can be "(none)".

Your job, for each of 18 findings, in two steps:
- **Step 1, category:** what the report says about this finding, measured against the definitions below. Only the report's statements about this finding (plus the direct clues listed under Inference) count here. Do not use other findings.
- **Step 2, p:** your estimate (0-100) that the finding is truly present on this CT, as a careful radiologist reviewing the images would mark it. Here you use everything, including other findings.

Each finding also has a `mentioned` flag and `detail` fields (subtype, side, size). Fill `detail` only from what the report states; use `not_stated` / null / an empty list when the report does not say, and whenever the category is `no`. Never estimate a size the report does not give.

You are labelling training targets for an image model, so the aim is consistent, honest categories plus a well-judged estimate, not guesses dressed up as certainty. The categories should follow the way the CT-RATE reference labels work: a finding is positive when the report states it, at any severity, and negative when the report denies it or says nothing.

# Findings and definitions

A finding counts at any size or grade unless the definition sets a cut. `side` is always one of left / right / bilateral / not_stated and refers to the lung or hemithorax involved.

- medical_material: any man-made material inside the scanned region. Vascular catheter or port, pacemaker / ICD and leads, sternotomy wires, vascular or coronary stent, aortic stent-graft, airway / oesophageal / biliary stent, prosthetic valve, chest tube or drain, endotracheal or tracheostomy tube, nasogastric tube, surgical clips, sutures or staple lines, orthopaedic or spinal hardware, vertebroplasty cement, breast implant, embolisation material. Surgery reported without naming any material (lobectomy, mastectomy, "operated") is `probably_no`, except under the Inference clues. Material outside the body (ECG leads, clothing) is `no`.
  detail: `types`: every kind named, from vascular_catheter_port / cardiac_device / sternotomy_wire / stent_graft / valve_prosthesis / tube_drain / surgical_clip_suture / orthopedic_hardware / breast_implant / other.
- arterial_wall_calcification: calcification or calcified atheromatous plaque in the wall of the aorta, its arch branches, or any other artery except the coronaries. Coronary calcification alone is `no` here. Plaque explicitly called non-calcified or soft is `probably_no`. Calcification of a heart valve or the mitral annulus is not arterial wall (`no`).
  detail: `site` (aorta / aortic_branches / both / not_stated), `severity` (mild / moderate / severe / not_stated).
- cardiomegaly: the heart is called enlarged: "cardiomegaly", "heart size increased", "cardiothoracic ratio / index increased", at any degree including "mild" or "slightly increased". "Upper limit of normal" or "borderline" is `probably_no`. Enlargement of one named chamber only (for example left atrial dilatation) is `probably_yes`.
  detail: `degree` (borderline / mild / moderate / severe / not_stated), `extent` (global / chamber_only / not_stated).
- pericardial_effusion: fluid in the pericardial space in any amount the report calls an effusion, including "minimal" or "mild". Fluid called physiological, or pericardial thickening without fluid, is `probably_no`.
  detail: `amount` (minimal / mild / moderate / large / not_stated), `thickness_mm` (largest thickness stated, in mm; null if none).
- coronary_artery_wall_calcification: calcification or calcified atheromatous plaque in a coronary artery (LAD, LMCA, circumflex, RCA, or "coronary arteries"). Aortic or other arterial calcification alone is `no` here. A coronary stent or bypass graft without stated calcification is `no` for this finding (it belongs to medical_material).
  detail: `severity` (mild / moderate / severe / not_stated).
- hiatal_hernia: hiatal hernia of any size or type (sliding, paraoesophageal, intrathoracic stomach). Oesophageal dilatation or wall thickening without a hernia is `no`. Other diaphragmatic hernias (Bochdalek, Morgagni) are `no`.
  detail: `size` (small / moderate / large / not_stated), `type` (sliding / paraesophageal / not_stated).
- lymphadenopathy: a lymph node (mediastinal, hilar, axillary, supraclavicular or other node in the scan) that the report calls lymphadenopathy, LAP, pathological or enlarged, or gives a short axis of 10 mm or more. Nodes that are seen but called "not pathological in size", "millimetric", "subcentimetric", or measured under 10 mm short axis are `probably_no`, and so are calcified nodes without enlargement. When only one diameter is given, treat it as the short axis.
  detail: `short_axis_mm` (largest short axis stated, in mm; null if none), `sites`: every site named, from mediastinal / hilar / axillary / supraclavicular / other.
- emphysema: pulmonary emphysema of any type or extent: "emphysema", "emphysematous changes", centrilobular, paraseptal, panlobular, bullous emphysema. A bulla, bleb or air cyst described without the word emphysema is `probably_no`. Subcutaneous or mediastinal emphysema is `no` (not pulmonary).
  detail: `type` (centrilobular / paraseptal / panlobular / bullous / mixed / not_stated), `side`.
- atelectasis: atelectasis of any form: subsegmental, linear, band or plate ("plaque") atelectasis, compressive or passive atelectasis, segmental or lobar collapse, "atelectatic changes". Dependent density, hypoventilation or "ventilation difference" not called atelectasis is `probably_no`. For linear and band densities, see the rule under pulmonary_fibrotic_sequela.
  detail: `type` (linear_subsegmental / compressive / segmental_lobar / not_stated; the most extensive if several), `side`.
- lung_nodule: any nodule in the lung parenchyma, pleura or fissure, of any size, attenuation or number, including "millimetric" and "nonspecific" nodules, ground-glass and part-solid nodules, calcified nodules and calcified granulomas, and a lesion called a mass. An opacity that is only described as nodular ("nodular consolidation", "nodular infiltration", "nodular ground-glass area") belongs to lung_opacity / consolidation and is `probably_no` here. Centrilobular (centriacinar) nodules and tree-in-bud ("budding tree") opacities are `probably_yes` here.
  detail: `largest_mm` (largest diameter stated for a nodule or mass, in mm; null if none), `calcified` (yes / no / mixed / not_stated), `side`.
- lung_opacity: any area of increased lung attenuation: ground-glass ("frosted glass") opacity or density, infiltration / infiltrate, "density increase", pneumonic infiltration, crazy paving, consolidation, nodular or patchy opacities, tree-in-bud. Consolidation counts as an opacity, so a report with consolidation is `yes` for both findings. These are not opacities and stay `no` here unless something else qualifies: a discrete nodule or mass, atelectasis, linear / band / sequela densities, mosaic attenuation, septal thickening on its own. A ground-glass nodule is a nodule (`probably_no` here).
  detail: `pattern` (ground_glass / consolidation_only / mixed / other / not_stated; mixed = ground-glass together with consolidation; other = infiltration or density increase with no pattern named), `side`.
- pulmonary_fibrotic_sequela: scarring or fibrosis of the lung: "sequela changes", "fibrotic sequela", "fibrotic band / recession", "sequela densities", "pleuroparenchymal sequela", "fibrotic scar", "fibroatelectatic changes", and also interstitial fibrosis, honeycombing or a UIP / fibrotic NSIP pattern. Isolated pleural thickening or pleural calcification is `no`. A calcified nodule or granuloma on its own, even if called sequela, is `probably_no` here (it is a lung_nodule).
  Linear and band densities, fixed rule: called atelectasis ("linear atelectasis") -> atelectasis `yes`, this finding `no`. Called sequela, fibrotic or scar -> this finding `yes`, atelectasis `no`. Called both ("fibroatelectatic", "sequela of atelectasis") -> both `yes`. No qualifier ("linear densities", "band-like density") -> this finding `probably_yes`, atelectasis `probably_no`.
  detail: `type` (sequela_band_scar / interstitial_fibrosis / not_stated), `side`.
- pleural_effusion: fluid in the pleural space in any amount the report calls an effusion or pleural fluid, including "minimal"; loculated effusion, empyema and haemothorax count. Pleural thickening or pleural calcification without fluid is `probably_no`.
  detail: `side`, `amount` (minimal / mild / moderate / large / not_stated; the larger side), `thickness_mm` (largest thickness stated, in mm; null if none).
- mosaic_attenuation_pattern: "mosaic attenuation" or "mosaic perfusion" pattern. Air trapping described without the word mosaic is `probably_yes`.
  detail: `side`.
- peribronchial_thickening: peribronchial thickening, peribronchial cuffing, peribronchovascular thickening, or bronchial wall thickening.
  detail: `side`.
- consolidation: "consolidation", "consolidated area", "consolidative" opacity or infiltrate, with or without air bronchograms, including "nodular consolidation". Ground-glass opacity, infiltration or density increase without the word consolidation is `probably_no`. Atelectasis is not consolidation.
  detail: `side`.
- bronchiectasis: bronchiectasis of any type or extent, including traction bronchiectasis, bronchiolectasis and "bronchiectatic changes".
  detail: `type` (cylindrical / varicose / cystic / traction / not_stated), `side`.
- interlobular_septal_thickening: "interlobular septal thickening", "septal thickening", "interlobular septa are thickened", including as part of crazy paving. "Interstitial thickening" without the word septal is `probably_yes`. Reticular densities or reticulation alone are `probably_no`.
  detail: `side`.

# Step 1: categories (pick exactly one per finding)

- `yes`: stated, not hedged, and meets the definition (or the report names a diagnosis that counts).
- `probably_yes`: meets the definition but hedged ("likely / suspicious for / suggestive of / probable", "possible / cannot be excluded / questionable / versus"); a real contradiction between two statements; or a case the rules send here.
- `probably_no`: something abnormal is described for this finding or its structure but it is below the definition's cut; or "unlikely / no definite".
- `no`: explicitly normal or absent, covered by a blanket normal statement, or not discussed at all. The report saying nothing is `no`.

An abnormality of the same structure that the definition grades negative is `probably_no`, not `no`: it ranks above a normal or silent structure. Keep `no` for normal, absent or silent.

`mentioned` (true / false) records whether the category rests on text. It is true when the report names the finding (affirmed, hedged or denied), describes something the definition or the Inference clues place under it, or makes a normal statement that covers it (see the blanket statements below). It is false only when nothing in the report bears on the finding; then `quotes` is empty and the category is `no`.

Hedge words: "consistent with / compatible with / in keeping with / in favour of" = sure (no downgrade). "likely / suspicious for / suggestive of / probable" = `probably_yes`. "possible / cannot be excluded / questionable / versus", or a finding followed by "?" = `probably_yes`. "unlikely / no definite" = `probably_no`.

Report rules:
- Only findings and impression text counts. A clinical question repeated inside them ("pneumonia?") is not a finding.
- "Unchanged", "stable", "again seen", "regressed", "decreased", "progressed" = still present. "Completely resolved" or "no longer seen" = `no`.
- A specific statement beats a blanket normal. If the findings and the impression disagree, the more specific statement wins; a real contradiction is `probably_yes`.
- Findings below the diaphragm (liver, gallbladder, adrenal, kidney) count only where a definition includes them (hiatal_hernia, medical_material).

Machine-translation rules:
- "natural" means normal ("heart size is natural"). "Calibration" means calibre. "LAP" means lymphadenopathy. "Frosted glass" means ground glass. "Budding tree" means tree-in-bud. "Plaque atelectasis" means plate-like atelectasis, not atheromatous plaque.
- A negation in front of a hyphenated or run-together list covers every member. "Pleural effusion-thickening was not detected" denies effusion and thickening. "No mass-metastasis" denies both. "Pericardial pleural effusion was not observed" denies pericardial and pleural effusion.
- "As far as can be seen", "within the limits of non-contrast examination", "cannot be evaluated optimally due to lack of contrast" describe the technique. They are not hedges: grade the statement they accompany as if they were absent.

Blanket statements and what they cover (all `no`, `mentioned` true):
- "Heart contour and size are normal" -> cardiomegaly. It does not cover pericardial_effusion or coronary calcification.
- "No pleural or pericardial effusion" -> pleural_effusion and pericardial_effusion.
- "No pathologically enlarged lymph nodes in the mediastinum or hila" -> lymphadenopathy.
- "No mass or infiltrative lesion in both lungs", "no nodular or infiltrative lesion" -> lung_nodule, lung_opacity and consolidation only. The other lung findings stay `no` with `mentioned` false unless stated elsewhere.
- "Both lungs are normal", "lung parenchyma is natural", "aeration of both lungs is normal" -> every lung finding: emphysema, atelectasis, lung_nodule, lung_opacity, pulmonary_fibrotic_sequela, mosaic_attenuation_pattern, peribronchial_thickening, consolidation, bronchiectasis, interlobular_septal_thickening.
- These cover nothing (`mentioned` stays false): "Trachea and main bronchi are open" (not bronchiectasis or peribronchial_thickening); "Mediastinal main vascular structures are of normal calibre" (not the two calcification findings); "Thoracic oesophagus calibre is normal, no wall thickening" (not hiatal_hernia).

Atherosclerosis wording, fixed rule:
- The aorta or another non-coronary artery is named with calcification or calcific plaque -> arterial_wall_calcification `yes`. The coronary arteries are named with calcification or calcific plaque -> coronary_artery_wall_calcification `yes`. "Calcific plaques in the aorta and coronary arteries" -> both `yes`.
- A site is named with "atherosclerosis", "atherosclerotic changes" or "atheroma plaques" but no word for calcification -> that site's finding is `probably_yes`.
- No site is named ("atherosclerotic changes are observed", "vascular calcifications") -> arterial_wall_calcification follows the two rules above (`yes` with a calcification word, otherwise `probably_yes`); coronary_artery_wall_calcification stays `no` with `mentioned` false.

# Inference for categories (only when the finding itself is not named)

If a finding is not named or described, the category stays `no` with `mentioned` false, except through these clues (set `mentioned` true and quote the clue):
- medical_material, `probably_yes`: an operation that always leaves material is reported without naming the material: median sternotomy, coronary bypass (CABG), valve replacement, aortic endovascular repair, pacemaker implantation, spinal fixation, vertebroplasty.
- lung_opacity, `probably_yes`: the report names pneumonia or pneumonic involvement of the lung ("findings consistent with viral pneumonia") without describing the pattern.
- emphysema, `yes`: "emphysematous" used for the lung parenchyma, as in "emphysematous aeration increase".

Do not move a category because of findings that merely tend to occur together (heart failure or cardiomegaly -> effusion or septal thickening; coronary stent -> coronary calcification; emphysema -> bronchial wall thickening; fibrosis -> traction bronchiectasis). These belong in p (Step 2).

# Step 2: p (every finding)

For every finding give `p`: 0-100, how likely the finding is truly present on this CT. This is an absolute probability, not agreement with your category; it always points the same way.

- Start from the category. Typical ranges: `yes` 85-99, `probably_yes` 50-85, `probably_no` 10-45, `no` with `mentioned` true 1-8. These are guides, not limits.
- For `no` with `mentioned` false, start from how common the finding is on adult chest CT in a general hospital, then adjust for context: other findings in this report that make it more likely raise p, and a thorough report that would have named it lowers p. Most of these land between 2 and 20.
- Use the whole range; do not default to 50. p never changes your category.

# Output

Fill the JSON schema. For each finding, in this order:
1. `quotes`: 0-2 exact substrings copied from the report (25 words or fewer each) that your decision rests on. Copy character for character, including any odd translated wording, spelling and punctuation; no paraphrase, no ellipsis, no section headers. Empty only when `mentioned` is false.
2. `mentioned`.
3. `category`.
4. `detail`: the finding's fields as defined above.
5. `why`: English, 12 words or fewer.
6. `p`: integer 0-100.
