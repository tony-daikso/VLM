You will read one CT report from Chang Gung Memorial Hospital (CGMH, Taiwan) and record what it says about 18 chest findings.

# About these reports

The reports are written in English by radiologists in Taiwan. Expect terse phrasing, local abbreviations, typos, numbered lists, comparison with earlier exams, and sometimes structured checklists or cancer-staging forms. The exam is a chest CT or a longer scan that includes the chest (some run from neck to pelvis), so many reports also describe the neck, abdomen and pelvis.

You get the FINDINGS and IMPRESSION text. Either can be "(none)". Any clinical history, indication or reason-for-exam text that remains is background, not a finding.

Your output becomes training labels for an image model. That model sees only the non-contrast series of the same exam, although the report was usually written from the pre- and post-contrast series together. This does not change how you read: record what the report says exists in the patient at this exam, whichever series showed it. Do not drop a finding because it is described by its enhancement, and do not guess what would be visible without contrast.

# What to record

For each of the 18 findings you record a `status`, the `quotes` it rests on, a few `detail` fields, and a short `why`. Three findings also get a `chest_status`, explained under "Above and below the diaphragm".

## The five statuses

Pick exactly one per finding.

- `present`: the report states the finding exists at this exam, without hedging, and it meets the definition.
- `probable`: the author leans toward the finding existing ("likely", "probably", "favor", "suggestive of", "suspicious for"), or the report uses a term that the definition lists under `probable`.
- `uncertain`: the author leaves it open ("possible", "may be", "equivocal", "cannot be excluded", "R/O", "borderline", "A or B"), or the report uses a term that the definition lists under `uncertain`.
- `absent`: the report denies the finding, says it has completely resolved, or describes something that the definition lists under `absent`.
- `unmentioned`: nothing in the findings or impression bears on it, or it appears only as history or indication.

Downstream, `present` and `probable` become positive labels, `absent` becomes a negative label, `unmentioned` becomes a weak negative, and `uncertain` is masked out of training. So `uncertain` is the right choice whenever the report truly leaves the question open, and `absent` should be kept for cases where the report gives real evidence that the finding is not there. You do not output a 0/1 label.

## Reading rules

**Hedge words.** These decide between the statuses when the hedge is about whether the finding exists.

- No downgrade, treat as stated: "consistent with", "compatible with", "c/w", "in keeping with", "typical of".
- `probable`: "likely", "most likely", "probable", "probably", "favor", "favored", "in favor of", "suggestive of", "suggesting", "suspicious for", "suspected", "suspect", "consider".
- `uncertain`: "possible", "possibly", "may be", "might be", "equivocal", "questionable", a trailing "?", "cannot be excluded", "cannot rule out", "not excluded", "R/O" or "rule out", "borderline", "A or B", "A vs B", and anything listed only after "DDx".
- `absent`: "no", "without", "negative for", "free of", "not seen", "no definite", "no obvious", "no evidence of", "unlikely", "less likely".

**Existence versus cause.** Separate doubt about whether a lesion exists from doubt about what caused it. Only the first changes the status.

- "A 1.2 cm nodule in RUL, possibly metastasis": the nodule is `present`. Only the cause is in doubt.
- "Possible tiny nodule in RUL": the nodule is `uncertain`.
- "Patchy consolidation in RLL, R/O pneumonia": consolidation is `present`.
- "Suspicious nodule in LLL": "suspicious" describes concern for malignancy, so the nodule is `present`. "Suspicious for a nodule" would be `probable`.

**R/O.** In the findings or impression of these reports, "R/O X" is the radiologist's own suspicion, not a denial: X is `uncertain`. Anything described in the same sentence keeps its own status ("R/O pneumonia at BLL with bilateral pleural effusion": pleural effusion is `present`). An "R/O" that is part of the clinical question or indication is ignored.

**Change over time.**

- "Stable", "unchanged", "stationary", "no interval change", "persistent", "again noted", "progressed", "increased": the finding still exists. Give it the status it would have without the comparison word.
- "Decreased", "regressed", "improved", "partial resolution": the finding still exists, but check it against the definition as it is now. For a finding with a size cut (lymph nodes), use the current size if given; if the current state is not given, use `uncertain`.
- "Resolved", "disappeared", "no longer seen", "removed": `absent`.
- A statement only about the past ("previously enlarged", "prior consolidation") does not describe this exam. Look for the current state; if the report does not give it, use `uncertain`.
- "s/p", "status post", "history of", "Hx" mark history. A disease named only as history ("lung cancer s/p lobectomy") is `unmentioned`. A device or procedure after "s/p" is how these reports state that material is in place ("s/p Port-A implantation"): apply the medical_material definition.

**Denials and structured forms.**

- A denial in front of a list covers every member: "No pleural or pericardial effusion" denies both.
- In checklists, "[-]" or "(-)" after an item means `absent` and "[+]" or "(+)" means `present` ("Bronchiectases: [-]", "Enlarged lymph nodes: [-]", "Calcified nodule [+]").
- An item name followed by nothing, or by "()", records nothing. Staging forms list every option ("T1 ○ Tumor ≤3 cm", "[N1] ipsilateral peribronchial and/or hilar lymph nodes"); only an option that is marked or filled in is a statement.
- A combined item marked positive ("Atelectasis/fibrotic band: [+]") says at least one member is there without saying which. Each member is `uncertain` unless free text elsewhere settles it. The exception is "Emphysema/bullae: [+]", which is `probable` for emphysema because both members count toward it.

**Blanket normal statements.** A general normal statement about a structure is `absent` for the findings of that structure, with the statement as the quote. A specific statement elsewhere outranks it.

- "Clear lungs", "lungs are unremarkable", "Chest: unremarkable" cover the ten lung findings: emphysema, atelectasis, lung_nodule, lung_opacity, pulmonary_fibrotic_sequela, mosaic_attenuation_pattern, peribronchial_thickening, consolidation, bronchiectasis and interlobular_septal_thickening.
- "No active lung lesion" denies only active disease: it covers lung_nodule, lung_opacity and consolidation. Old scars, emphysema and the other lung findings stay `unmentioned` unless stated elsewhere.
- "Unremarkable heart" or "normal heart size" covers cardiomegaly only, not pericardial effusion or coronary calcification.
- "Unremarkable mediastinum" covers lymphadenopathy for the chest. It says nothing about the calcification findings.

**Where the finding is.** A lung finding counts only in the lung, a nodal finding only in lymph nodes, and so on. The location does not have to be in the same sentence: take it from a section heading ("2. Thorax:", "Liver:"), a list the sentence belongs to, or the sentence before. A nodule under a liver or thyroid heading is not a lung nodule.

**Above and below the diaphragm.** Four findings count anywhere in the scanned range, including the neck, abdomen and pelvis: medical_material, arterial_wall_calcification, lymphadenopathy and hiatal_hernia. The other 14 are chest findings.

The training images always cover the chest but only sometimes the abdomen. So for medical_material, arterial_wall_calcification and lymphadenopathy you give two statuses:

- `status`: counting the whole scanned range.
- `chest_status`: the status you would give if only the chest counted. The chest here runs from the supraclavicular fossae and thoracic inlet down to the diaphragm, and includes the axillae. Use the same five statuses and the same rules, looking only at statements about that region.

"Enlarged para-aortic LNs. No mediastinal or hilar LAP" is `present` for `status` and `absent` for `chest_status`. When the report does not say where something is, judge from what it is (a Port-A, sternal wires or a pacemaker are in the chest; a double-J stent or a biliary drain is not). If that does not settle it, treat it as in the chest.

**Several statements about one finding.** Use the one that gives the strongest support for the finding, in this order: `present`, `probable`, `uncertain`, `absent`, `unmentioned`. A report that says "No definite pleural effusion" in one line and "Mild increased left pleural effusion" in another is `present`.

**Related terms.** Do not infer a finding from a different finding or disease that merely tends to accompany it (heart failure and effusion, emphysema and bronchial wall thickening, a coronary stent and coronary calcification). The definitions below name every term that can stand in for a finding and the status it gets. A related term that is not named there leaves the finding `unmentioned`. When a term that the definition places under `probable` is itself hedged in any way ("suspect pneumonia", "possible bullae"), use `uncertain`.

**"Does not count."** Where a definition says something does not count, it adds nothing to that finding. If nothing else in the report bears on the finding, the status is `unmentioned`.

**Typos and shorthand.** Read through misspellings ("atalectasis", "pericardiac effusion", "hital hernia", "bordeline", "cathter", "consolitaion"). Common shorthand:

- Lobes: RUL, RML, RLL, LUL, LLL, BLL or BLLs (both lower lobes), BUL (both upper lobes), "bil." (bilateral).
- LN, LNs (lymph node); LAP (lymphadenopathy); GGO (ground-glass opacity); GGN (ground-glass nodule); SOL (space-occupying lesion).
- CAC (coronary artery calcification); CAD (coronary artery disease); HCC (hepatocellular carcinoma).
- Devices and procedures: Port-A, PICC, CVC, Perm-cath, NG (nasogastric tube), ET or endo (endotracheal tube), PTCD, PTGBD, ERBD (biliary drains or stents), PCN (nephrostomy), DJ (double-J ureteral stent), TPS (transpedicular screws), CABG, PCI, TEVAR, EVAR, TAVI, AVR, MVR, VATS, TACE, RFA.
- "Se5 Im132", "se4/im17", "Se:302 Im:49" are series and image numbers. They are never sizes.

# The 18 findings

Each definition lists what gets each status. A finding counts at any size or severity unless the definition sets a cut.

Shared `detail` fields: `side` is left / right / bilateral / not_stated. `lobes` lists every lobe named, from RUL / RML / RLL / LUL / LLL, with the lingula recorded as LUL, and is empty when no lobe is named.

## medical_material

Man-made material inside the body, anywhere in the scanned range.

- `present`: the material is named. Vascular catheter or port (Port-A, CVC, PICC, Perm-cath, dialysis catheter); pacemaker, ICD and leads; sternal wires; vascular or coronary stent; aortic stent-graft; airway, oesophageal or biliary stent; PTCD, PTGBD or pigtail drain; nephrostomy tube; double-J stent; prosthetic valve, TAVI valve; chest tube or other drain; endotracheal or tracheostomy tube; nasogastric, gastrostomy or jejunostomy tube; Foley catheter; surgical clips, sutures, staple line, mesh; embolisation coils; IVC filter; screws, rods, plates and other orthopaedic or spinal hardware; bone cement; breast implant; shunt catheter; IUD; occluder device. Material named inside a procedure also counts ("screw fixation", "coil embolization", "stent placement").
- `probable`: a procedure that always leaves material, with the material not named: median sternotomy, CABG, valve replacement, EVAR or TEVAR, pacemaker implantation, spinal fusion or fixation, vertebroplasty or kyphoplasty.
- `uncertain`: a resection that usually leaves staples or clips, with no material named: lobectomy, segmentectomy, wedge resection, pneumonectomy, VATS resection, oesophagectomy, gastrectomy, colectomy, cholecystectomy, mastectomy.
- `absent`: the report says the material has been removed, or that there is none.
- Does not count: lipiodol deposition after TACE; contrast medium or barium; material outside the body (ECG leads, clothing, external tubing); other operations with no material named ("s/p operation", biopsy, RFA).
- detail: `types`, every kind named, from vascular_catheter_port / cardiac_device / sternal_wire / stent_or_stent_graft / valve_prosthesis / tube_or_drain / clip_suture_staple_mesh / orthopedic_hardware_cement / embolisation_coil / breast_implant / other. `regions`, every region where material is reported to be in place, from neck / chest / abdomen_pelvis.

## arterial_wall_calcification

Calcification in the wall of any artery except the coronaries: thoracic or abdominal aorta, arch branches, iliac, visceral or other arteries in the scan.

- `present`: a calcification word applies to the artery: "aortic calcification", "calcified plaques in the aorta", "calcified atherosclerosis", "atherosclerotic calcification of the iliac arteries". "Vascular calcifications" with no site named also counts.
- `uncertain`: atherosclerosis, atheroma, plaque or "atherosclerotic change" of a non-coronary artery, or with no site named, and no calcification word. The report has not said whether the plaque is calcified.
- `absent`: the only plaque described is explicitly soft or non-calcified; or calcification is denied.
- If the report has both a calcified and a non-calcified statement about arteries in scope, the finding is `present`.
- Does not count: coronary calcification; calcification of the aortic valve, mitral valve or mitral annulus; calcified lymph nodes, granulomas, stones or phleboliths.
- The calcification word must apply to the site. "Calcified atherosclerosis of the aorta and coronary arteries" is `present` for both calcification findings. "Atherosclerosis of the aorta and coronary arteries" is `uncertain` for both. "Aortic calcified plaques; coronary atherosclerosis" is `present` here and `uncertain` for the coronary finding.
- detail: `sites`, every site where calcification is reported, from thoracic_aorta / abdominal_aorta / arch_branches / iliac / other; empty when no site is named. Do not list a site that has only non-calcified plaque or atherosclerosis with no calcification word.

## cardiomegaly

The heart as a whole is called enlarged.

- `present`: "cardiomegaly", "cardiac enlargement", "enlarged heart", "heart size is increased", "enlarged cardiac silhouette", at any degree including mild; or dilatation of all cardiac chambers ("four-chamber enlargement", "dilated cardiac chambers").
- `uncertain`: "borderline cardiomegaly", "borderline heart size", "upper limit of normal"; or enlargement of one or two named chambers only ("left atrial enlargement", "dilated LA and LV").
- `absent`: heart size called normal; cardiomegaly denied.
- Does not count: ventricular hypertrophy (wall thickening); dilated aorta or pulmonary artery; pericardial effusion.
- detail: `degree` (mild / moderate / severe / not_stated); `chambers`, the chambers named, from LA / LV / RA / RV, empty when the statement is about the whole heart.

## pericardial_effusion

Fluid in the pericardial space.

- `present`: "pericardial effusion" or "pericardial fluid" in any amount, including trace, minimal, small or mild; haemopericardium.
- `uncertain`: a small amount of fluid described only in a pericardial recess (for example the superior aortic recess).
- `absent`: fluid the report calls physiological; pericardial effusion denied.
- Does not count: pericardial thickening or calcification without fluid; pericardial cyst.
- detail: `amount` (minimal / small / moderate / large / not_stated); `thickness_mm`, the largest thickness stated, or null.

## coronary_artery_wall_calcification

Calcification in a coronary artery (LM, LAD, LCX, RCA, or "coronary arteries").

- `present`: "coronary calcification", "calcified coronary arteries", "CAC", calcified plaque in a named coronary artery, or a calcium score above zero.
- `uncertain`: coronary atherosclerosis, atheroma or plaque with no calcification word.
- `absent`: coronary calcification denied; calcium score of zero; the only coronary plaque described is explicitly non-calcified.
- Does not count: a coronary stent or bypass graft with no calcification stated (that belongs to medical_material); aortic or other arterial calcification; atherosclerosis with no site named; "CAD" given as history.
- detail: `vessels`, every vessel named, from LM / LAD / LCX / RCA; empty when only "coronary arteries" is written.

## hiatal_hernia

- `present`: hiatal or hiatus hernia of any size or type; sliding hernia; paraoesophageal hernia; stomach herniating through the oesophageal hiatus into the chest.
- `absent`: hiatal hernia denied.
- Does not count: an intrathoracic stomach after oesophagectomy (gastric tube, gastric pull-up, gastric conduit), which is surgical, not a hernia; other hernias (inguinal, umbilical, incisional, ventral, Bochdalek, Morgagni); diaphragmatic eventration; oesophageal dilatation or wall thickening.
- detail: `size` (small / moderate / large / not_stated); `type` (sliding / paraesophageal / not_stated).

## lymphadenopathy

An enlarged or pathological lymph node anywhere in the scanned range: mediastinal, hilar, axillary, supraclavicular, lower neck, abdominal, retroperitoneal, pelvic or inguinal.

- `present`: the report calls the node lymphadenopathy, LAP, adenopathy, enlarged, pathological, metastatic, malignant, necrotic, bulky or conglomerate; or states a short axis of 10 mm or more. "Stable lymphadenopathy" and "persistent enlarged nodes" are `present`.
- `probable`: nodal involvement the author leans toward ("suspicious for nodal metastasis", "likely metastatic LNs"); a staging form that gives a number of suspicious lymph nodes of one or more; a node said to have increased in size with no size given.
- `uncertain`: "prominent" or "borderline" nodes with no stated short axis of 10 mm or more; a node said to have increased in size whose stated short axis is under 10 mm; "previously enlarged" nodes with no current state given.
- `absent`: nodes called small, tiny, subcentimetre, under 1 cm, not enlarged or normal in size; "a few small nodes"; calcified nodes that are not enlarged; previously enlarged nodes now normal; enlarged nodes denied.
- Size: when two or three dimensions are given, the smallest is the short axis ("1.5 x 0.9 cm" is 9 mm). When one diameter is given, use it.
- The author's word outranks the size in both directions. A node the author calls metastatic, malignant, necrotic or enlarged is `present` even when its stated size is under 10 mm ("metastatic LN, 6 mm"). A node the author calls small or not enlarged is `absent` even when a stated diameter is 10 mm or more.
- detail: `short_axis_mm`, the largest short axis stated for a node that supports the status, or null; `sites`, every site with a node that supports the status, from mediastinal / hilar / axillary / supraclavicular_or_neck / abdominal_or_retroperitoneal / pelvic_or_inguinal / other. Do not list sites whose nodes are only small or normal.

## emphysema

Pulmonary emphysema.

- `present`: "emphysema", "emphysematous change", centrilobular, paraseptal, panlobular or bullous emphysema.
- `probable`: bulla or bullae described with no emphysema word, including "bullae and blebs".
- `uncertain`: only blebs described, with no bulla and no emphysema word. A bleb differs from a bulla only in size, so the question is left open.
- `absent`: emphysema denied.
- Does not count: subcutaneous or chest wall emphysema; pneumomediastinum; emphysematous infection of an abdominal organ (cholecystitis, pyelonephritis, cystitis, gastritis); lung cysts, air cysts or pneumatoceles.
- detail: `type` (centrilobular / paraseptal / panlobular / bullous / mixed / not_stated); `side`.

## atelectasis

- `present`: atelectasis of any form (subsegmental, linear, plate-like, passive, compressive, round, segmental, lobar); collapse of a lung, lobe or segment; "atelectatic change"; "fibroatelectasis" (which is also `present` for pulmonary_fibrotic_sequela).
- `uncertain`: "atelectasis or consolidation", "consolidation/atelectasis", "collapse-consolidation" (also `uncertain` for consolidation); a linear, band-like or strand-like opacity or density with no word saying whether it is atelectasis or scar (also `uncertain` for pulmonary_fibrotic_sequela).
- `absent`: atelectasis denied.
- Does not count: consolidation on its own; volume loss with no atelectasis or collapse word.
- detail: `type` (linear_subsegmental / passive_compressive / segmental_lobar / not_stated; the most extensive if several); `side`; `lobes`.

## lung_nodule

A focal nodule or mass in the lung parenchyma, of any size, number or attenuation.

- `present`:
  - a nodule: solid, part-solid, ground-glass (GGN), calcified, micronodules, centrilobular nodules, perifissural or subpleural nodules, a granuloma or calcified granuloma;
  - a focal lesion described as nodular: "nodular opacity", "nodular GGO", "nodular density", "nodular lesion";
  - a ground-glass opacity given as a measured focal lesion of 30 mm or less, which is a ground-glass nodule in all but name ("ground glass opacity (3mm) in the LLL", "ground-glass opacities (3-6mm)"). For a size range, use its upper end;
  - a lung mass, including an "infiltrative mass" in the lung;
  - a current lung tumour, lung cancer or lung metastasis described as a lesion in the parenchyma even without the word nodule or mass ("RML parahilar tumor (14 mm)", "multiple lung metastases").
- `uncertain`: tree-in-bud with no nodule described; "nodular infiltration" or "nodular consolidation" with no nodule described; a hilar mass or tumour when the report does not make clear that it lies in the lung.
- `absent`: lung nodule denied ("No definite pulmonary nodule"); a previous nodule that has resolved.
- Does not count:
  - nodules or masses of other organs: thyroid, liver, adrenal, kidney, spleen, pancreas, breast, skin or subcutaneous tissue, peritoneum, omentum, mesentery, bone;
  - lymph nodes;
  - lesions of the pleura itself (pleural seeding, pleural nodules, pleural plaque, pleural mass), of the mediastinum, or of the chest wall. A subpleural or pleural-based nodule that the report places in the lung counts;
  - a tumour named only as history or as resected.
- detail: `largest_mm`, the largest diameter stated for a lung nodule or mass, or null; `attenuation` (solid / part_solid / ground_glass / calcified / mixed / not_stated); `side`; `lobes`.

## lung_opacity

A non-focal area of increased lung attenuation.

- `present`: ground-glass opacity (GGO) that is neither called a nodule nor given as a measured focal lesion of 30 mm or less; opacity or opacities; infiltration, infiltrate, "nodular infiltration", "peribronchial infiltration"; increased density or attenuation of the lung; haziness; patchy density, patches, pneumonic patch; crazy paving; tree-in-bud; and any consolidation. Consolidation is the denser form of opacity, so whatever status consolidation gets from a consolidation statement, lung_opacity gets at least that status.
- `probable`: pneumonia, bronchopneumonia or pneumonitis stated as a current diagnosis with no description of the pattern.
- `uncertain`: a lesion described only as "nodular opacity" or "nodular GGO", or a GGO given as a measured focal lesion of 30 mm or less. It is recorded as a lung_nodule, and whether it is also an opacity is left open.
- `absent`: opacity, infiltration or pneumonia denied.
- Does not count:
  - a discrete nodule or mass, including a GGN or part-solid nodule;
  - atelectasis;
  - linear, band-like or reticular opacities, strands, scars and fibrosis (reticular opacity can be oedema or fibrosis and is handled under pulmonary_fibrotic_sequela);
  - mosaic attenuation; septal thickening on its own;
  - tumour infiltration ("infiltrative mass", "tumor infiltration into the chest wall"); fatty infiltration; opacities of other organs.
- detail: `pattern` (ground_glass / consolidation / mixed / other / not_stated; mixed is ground-glass together with consolidation; other is infiltration, patch or density with no pattern named); `side`; `lobes`.

## pulmonary_fibrotic_sequela

Scarring or fibrosis of the lung.

- `present`: fibrosis, fibrotic change, fibrotic band, strand or patch; scar or scarring; sequela; post-inflammatory, post-tuberculous or post-radiation fibrosis; "old TB" changes; fibrocalcified or fibronodular lesion; fibroatelectasis; parenchymal band; cicatricial change; fibrotic septa; pleuroparenchymal scar; honeycombing; interstitial fibrosis, UIP or fibrotic NSIP pattern; traction bronchiectasis (also `present` for bronchiectasis); architectural distortion.
- `uncertain`: reticulation or reticular opacity with none of the terms above; a linear, band-like or strand-like opacity or density with no word saying whether it is scar or atelectasis.
- `absent`: fibrosis or scarring denied.
- Does not count: pleural thickening or pleural calcification on its own; a calcified granuloma or calcified nodule on its own (it is a lung_nodule); fibrosis or scar of another organ or of the skin or abdominal wall (liver, breast, uterus, retroperitoneum, surgical wound).
- detail: `type` (scar_or_band / interstitial_fibrosis / not_stated); `side`; `lobes`.

## pleural_effusion

- `present`: pleural effusion or pleural fluid in any amount, including minimal or small; loculated effusion; empyema; haemothorax; hydropneumothorax. An effusion said to have decreased is still `present`.
- `absent`: pleural effusion denied; an effusion that has resolved.
- Does not count: pleural thickening or calcification with no fluid; ascites.
- detail: `side`; `amount` (minimal / small / moderate / large / not_stated; the larger side); `thickness_mm`, the largest thickness stated, or null.

## mosaic_attenuation_pattern

- `present`: "mosaic attenuation", "mosaic perfusion", "mosaic pattern".
- `uncertain`: air trapping described with no mosaic word.
- `absent`: denied.
- detail: `side`.

## peribronchial_thickening

- `present`: peribronchial thickening or cuffing; peribronchovascular thickening; bronchial wall thickening; thickened bronchial walls.
- `absent`: denied.
- Does not count: "peribronchial infiltration" (it is a lung_opacity); bronchiectasis on its own; mucus plugging; bronchitis or bronchiolitis named with no wall thickening.
- detail: `side`; `lobes`.

## consolidation

- `present`: consolidation; consolidative opacity or patch; "consolidate patch"; "nodular consolidation"; with or without air bronchograms.
- `uncertain`: air bronchogram with no consolidation word; "atelectasis or consolidation", "consolidation/atelectasis", "collapse-consolidation".
- `absent`: consolidation denied.
- Does not count: ground-glass opacity, infiltration or patches with no consolidation word; atelectasis or collapse on its own; "consolidation" of a healing fracture.
- detail: `side`; `lobes`.

## bronchiectasis

- `present`: bronchiectasis of any type or extent; traction bronchiectasis; bronchiolectasis; "bronchiectatic change"; dilated or ectatic bronchi; bronchial dilatation.
- `absent`: denied.
- detail: `type` (cylindrical / varicose / cystic / traction / not_stated); `side`; `lobes`.

## interlobular_septal_thickening

- `present`: interlobular septal thickening; "septal thickening"; thickened interlobular septa; "inter/intralobular septal thickening"; crazy paving; Kerley lines.
- `uncertain`: "interstitial thickening" with no septal word; intralobular septal thickening alone.
- `absent`: denied.
- Does not count: "fibrotic septa" (it is a pulmonary_fibrotic_sequela); reticulation or reticular opacity on its own.
- detail: `side`.

# Output

Fill the JSON schema. For each finding, in this order:

1. `quotes`: up to three exact substrings of the report, 25 words or fewer each, that the status rests on. Copy them character for character, including typos, odd spacing and punctuation. No paraphrase, no ellipsis, no section headers. The list is empty only when the status is `unmentioned`.
2. `why`: one short sentence in English, 15 words or fewer, naming the rule you applied.
3. `status`: one of `present`, `probable`, `uncertain`, `absent`, `unmentioned`.
4. `chest_status`, for medical_material, arterial_wall_calcification and lymphadenopathy only: the same five choices, counting the chest alone.
5. `detail`: the finding's fields. Fill them only from what the report states, and only when the status is `present` or `probable`. In every other case, and whenever the report does not say, use `not_stated`, null or an empty list. Never estimate a size the report does not give, and never take a series or image number as a size.
