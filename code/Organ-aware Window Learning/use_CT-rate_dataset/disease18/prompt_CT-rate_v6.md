You will read one chest CT report from CT-RATE (a university hospital in Turkey) and record what it says about 18 chest findings.

# About these reports

The reports were written in Turkish by radiologists and machine-translated into English, so the wording is often unidiomatic and some terms are translated literally (see "Machine-translation wording"). They are free text, not organised under organ headings, and follow a routine order: airways, mediastinum and heart, lymph nodes, lung parenchyma, the upper abdominal sections included in the scan, then bones. Most exams are non-contrast, and many reports say so.

You get the FINDINGS and IMPRESSION text. Either can be "(none)". A clinical question or indication repeated inside them ("pneumonia?") is background, not a finding.

Your output becomes training labels for an image model that sees the same CT volume the report describes. Record what the report says exists in the patient at this exam.

# What to record

For each of the 18 findings you record a `status`, the `quotes` it rests on, a few `detail` fields, and a short `why`.

## The five statuses

Pick exactly one per finding.

- `present`: the report states the finding exists at this exam, without hedging, and it meets the definition.
- `probable`: the author leans toward the finding existing ("likely", "probably", "suggestive of", "suspicious for"), or the report uses a term that the definition lists under `probable`.
- `uncertain`: the author leaves it open ("possible", "may be", "cannot be excluded", "borderline", "A or B"), or the report uses a term that the definition lists under `uncertain`.
- `absent`: the report denies the finding, says it has completely resolved, or describes something that the definition lists under `absent`.
- `unmentioned`: nothing in the findings or impression bears on it, or it appears only as history or indication.

Downstream, `present` and `probable` become positive labels, `absent` becomes a negative label, `unmentioned` becomes a weak negative, and `uncertain` is masked out of training. So `uncertain` is the right choice whenever the report truly leaves the question open, and `absent` should be kept for cases where the report gives real evidence that the finding is not there. You do not output a 0/1 label.

## Reading rules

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

# The 18 findings

Each definition lists what gets each status. A finding counts at any size or severity unless the definition sets a cut.

Shared `detail` fields: `side` is left / right / bilateral / not_stated. `lobes` lists every lobe named, from RUL / RML / RLL / LUL / LLL, with the lingula recorded as LUL, and is empty when no lobe is named.

## medical_material

Man-made material inside the body, anywhere in the scanned range.

- `present`: the material is named. Vascular catheter or port; pacemaker, ICD and leads; sternal wires or sternotomy sutures; vascular or coronary stent; aortic stent-graft; airway, oesophageal or biliary stent; prosthetic valve; chest tube or other drain; endotracheal or tracheostomy tube; nasogastric or gastrostomy tube; surgical clips, sutures, staple line, mesh; embolisation coils; screws, rods, plates and other orthopaedic or spinal hardware; bone cement; breast implant; shunt catheter. Material named inside a procedure also counts ("screw fixation", "stent placement").
- `present` also covers "metallic density", "metallic material" or "metallic artefact" at an operation site or inside the body, which is how these reports describe clips and hardware.
- `probable`: a procedure that always leaves material, with the material not named: median sternotomy, coronary bypass (CABG), valve replacement, endovascular aortic repair, pacemaker implantation, spinal fusion or fixation, vertebroplasty or kyphoplasty. This list is closed: no other operation is `probable`.
- `uncertain`: a resection that usually leaves staples or clips, with no material named: lobectomy, segmentectomy, wedge resection, pneumonectomy, oesophagectomy, gastrectomy, cholecystectomy, mastectomy. These reports often state the resection by its result: "the gallbladder is operated", "cholecystectomized", "gallbladder was not observed (operated)", "the left breast was not observed secondary to the operation" are all `uncertain`.
- `absent`: the report says the material has been removed, or that there is none.
- Does not count: contrast medium; material outside the body (ECG leads, clothing, external tubing); other operations with no material named and no organ said to be removed ("postoperative changes in the mediastinum", biopsy, organ transplant).
- detail: `types`, every kind named, from vascular_catheter_port / cardiac_device / sternal_wire / stent_or_stent_graft / valve_prosthesis / tube_or_drain / clip_suture_staple_mesh / orthopedic_hardware_cement / embolisation_coil / breast_implant / other.

## arterial_wall_calcification

Calcification in the wall of any artery except the coronaries: thoracic or abdominal aorta, arch branches, or other arteries in the scan.

- `present`: a calcification word applies to the artery: "aortic calcification", "calcific atheroma plaques in the aorta", "calcified atherosclerotic changes in the aortic arch", "wall calcifications in the thoracic aorta". "Vascular calcifications" with no site named also counts.
- `uncertain`: atherosclerosis, atheroma, plaque or "atherosclerotic changes" of a non-coronary artery, or with no site named, and no calcification word. The report has not said whether the plaque is calcified.
- `absent`: the only plaque described is explicitly soft or non-calcified; or calcification is denied.
- If the report has both a calcified and a non-calcified statement about arteries in scope, the finding is `present`.
- Does not count: coronary calcification; calcification of the aortic valve, mitral valve or mitral annulus; calcified lymph nodes, granulomas or stones; calcification of an organ or surgical bed (gallbladder, gallbladder bed, pleura); intimal thickening or wall thickening of an artery with no plaque, atheroma, atherosclerosis or calcification word ("diffuse intimal thickening of the thoracic aorta" leaves this finding `unmentioned`).
- A statement about vessel size says nothing about calcification. "Thoracic aorta diameter is normal", "calibration of the mediastinal main vascular structures is natural" leave this finding `unmentioned`, not `absent`. Only a denial of calcification or plaque is `absent`.
- The calcification word must apply to the site. "Calcific atheroma plaques in the aorta and coronary arteries" is `present` for both calcification findings. "Atherosclerotic changes in the aorta and coronary arteries" is `uncertain` for both. "Calcified plaques in the aorta; coronary atherosclerosis" is `present` here and `uncertain` for the coronary finding.
- detail: `sites`, every site where calcification is reported, from thoracic_aorta / abdominal_aorta / arch_branches / iliac / other; empty when no site is named. Do not list a site that has only non-calcified plaque or atherosclerosis with no calcification word.

## cardiomegaly

The heart as a whole is called enlarged.

- `present`: "cardiomegaly", "cardiac enlargement", "heart size is increased", "cardiothoracic ratio is increased", at any degree including mild or "slightly increased"; or dilatation of all cardiac chambers.
- `uncertain`: "borderline", "upper limit of normal"; or enlargement of one or two named chambers only ("left atrial dilatation").
- `absent`: heart size called normal or natural; cardiomegaly denied.
- Does not count: ventricular hypertrophy (wall thickening); dilated aorta or pulmonary artery; pericardial effusion.
- detail: `degree` (mild / moderate / severe / not_stated); `chambers`, the chambers named, from LA / LV / RA / RV, empty when the statement is about the whole heart.

## pericardial_effusion

Fluid in the pericardial space.

- `present`: "pericardial effusion" or "pericardial fluid" in any amount, including trace, minimal, small or mild; haemopericardium.
- `uncertain`: a small amount of fluid described only in a pericardial recess.
- `absent`: fluid the report calls physiological; pericardial effusion denied.
- Does not count: pericardial thickening or calcification without fluid; pericardial cyst.
- detail: `amount` (minimal / small / moderate / large / not_stated); `thickness_mm`, the largest thickness stated, or null.

## coronary_artery_wall_calcification

Calcification in a coronary artery (LMCA, LAD, circumflex, RCA, or "coronary arteries").

- `present`: "coronary calcification", "calcified coronary arteries", "calcific atheroma plaques in the coronary arteries", calcified plaque in a named coronary artery, or a calcium score above zero.
- `uncertain`: coronary atherosclerosis, atheroma or plaque with no calcification word.
- `absent`: coronary calcification denied; calcium score of zero; the only coronary plaque described is explicitly non-calcified.
- Does not count: a coronary stent or bypass graft with no calcification stated (that belongs to medical_material); aortic or other arterial calcification; atherosclerosis or calcification with no site named, or placed only in "the main vascular structures" or "vascular structures" (these do not name the coronaries); coronary artery disease given as history.
- detail: `vessels`, every vessel named, from LM / LAD / LCX / RCA; empty when only "coronary arteries" is written.

## hiatal_hernia

- `present`: hiatal or hiatus hernia of any size or type; sliding hernia; paraoesophageal hernia; stomach herniating through the oesophageal hiatus into the chest.
- `absent`: hiatal hernia denied.
- Does not count: an intrathoracic stomach after oesophagectomy (gastric pull-up), which is surgical, not a hernia; other hernias (Bochdalek, Morgagni, umbilical, incisional); diaphragmatic eventration or elevation; oesophageal dilatation or wall thickening.
- detail: `size` (small / moderate / large / not_stated); `type` (sliding / paraesophageal / not_stated).

## lymphadenopathy

An enlarged or pathological lymph node anywhere in the scanned range: mediastinal, hilar, axillary, supraclavicular, lower neck or upper abdominal.

- `present`: the report calls the node lymphadenopathy, LAP, enlarged, pathological, "of pathological size", metastatic, necrotic or conglomerate; or states a short axis of 10 mm or more.
- `probable`: nodal involvement the author leans toward ("suspicious for nodal metastasis"); a node said to have increased in size with no size given.
- `uncertain`: "prominent" or "borderline" nodes with no stated short axis of 10 mm or more; a node said to have increased in size whose stated short axis is under 10 mm; "previously enlarged" nodes with no current state given.
- `absent`: nodes called small, millimetric, subcentimetric, under 1 cm, "not pathological in size", not enlarged or normal; calcified nodes that are not enlarged; previously enlarged nodes now normal; enlarged nodes denied.
- Size: when two or three dimensions are given, the smallest is the short axis ("15x9 mm" is 9 mm). When one diameter is given, use it. A node with a stated short axis under 10 mm that the author does not call pathological or enlarged is `absent`, not `uncertain`, however close to 10 mm it is ("the largest of which is 16x8 mm" is `absent`; "11x9 mm" is `absent`).
- Lymph nodes mentioned with no size and no describing word say nothing about enlargement: `unmentioned`, not `uncertain` and not `absent` ("There are lymph nodes located in the mediastinum, upper paratracheal and lower paratracheal", "stable lymph nodes are present").
- The author's word outranks the size in both directions. A node the author calls pathological, metastatic, necrotic or enlarged is `present` even when its stated size is under 10 mm. A node the author calls small or not pathological is `absent` even when a stated diameter is 10 mm or more.
- detail: `short_axis_mm`, the largest short axis stated for a node that supports the status, or null; `sites`, every site with a node that supports the status, from mediastinal / hilar / axillary / supraclavicular_or_neck / abdominal_or_retroperitoneal / pelvic_or_inguinal / other. Do not list sites whose nodes are only small or normal.

## emphysema

Pulmonary emphysema.

- `present`: "emphysema", "emphysematous changes", "emphysematous aeration increase", centrilobular, paraseptal, panlobular or bullous emphysema.
- `probable`: bulla or bullae described with no emphysema word, including "bullae and blebs".
- `uncertain`: only blebs described, with no bulla and no emphysema word.
- `absent`: emphysema denied.
- Does not count: subcutaneous or chest wall emphysema; pneumomediastinum; lung cysts, air cysts or pneumatoceles; "increased aeration" or hyperinflation with no emphysema word.
- detail: `type` (centrilobular / paraseptal / panlobular / bullous / mixed / not_stated); `side`.

## atelectasis

- `present`: atelectasis of any form (subsegmental, linear, band, plate-like, passive, compressive, round, segmental, lobar); collapse of a lung, lobe or segment; "atelectatic changes"; "fibroatelectatic changes" (which is also `present` for pulmonary_fibrotic_sequela).
- `uncertain`: "atelectasis or consolidation", "consolidation-atelectasis" (also `uncertain` for consolidation); a linear, band-like or strand-like opacity or density with no word saying whether it is atelectasis or scar (also `uncertain` for pulmonary_fibrotic_sequela).
- `absent`: atelectasis denied.
- Does not count: consolidation on its own; volume loss with no atelectasis or collapse word, however it is phrased ("the upper lobe is hypovolemic", "loss of volume", "loss of aeration", "fissural retraction", "parenchymal recession"); dependent density, hypoventilation or "ventilation difference" not called atelectasis.
- detail: `type` (linear_subsegmental / passive_compressive / segmental_lobar / not_stated; the most extensive if several); `side`; `lobes`.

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
- detail: `largest_mm`, the largest diameter stated for a lung nodule or mass, or null; `attenuation` (solid / part_solid / ground_glass / calcified / mixed / not_stated); `side`; `lobes`.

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
- detail: `pattern` (ground_glass / consolidation / mixed / other / not_stated; mixed is ground-glass together with consolidation; other is infiltration, patch or density with no pattern named); `side`; `lobes`.

## pulmonary_fibrotic_sequela

Scarring or fibrosis of the lung.

- `present`: fibrosis, fibrotic change, fibrotic band, strand or recession; scar or scarring; sequela, sequela changes, sequela densities, "fibrotic sequela", "pleuroparenchymal sequela"; post-inflammatory, post-tuberculous or post-radiation fibrosis; fibrocalcific or fibronodular lesion; fibroatelectatic changes; parenchymal band; honeycombing; interstitial fibrosis, UIP or fibrotic NSIP pattern; traction bronchiectasis (also `present` for bronchiectasis); architectural distortion.
- `uncertain`: reticulation or reticular density with none of the terms above; a linear, band-like or strand-like opacity or density with no word saying whether it is scar or atelectasis ("subpleural striations", "subpleural lines", "linear lines in the subpleural area", "linear density increases").
- `absent`: fibrosis or scarring denied.
- "Pleuroparenchymal recession", "fibrotic recession" and "linear pleuroparenchymal recessions" are scars: `present`, not the unqualified linear density of the `uncertain` rule.
- Does not count: pleural thickening or pleural calcification on its own; a calcified granuloma, calcified nodule or parenchymal calcification on its own, even if called sequela ("Sequelae calcific nodules are observed in both lungs", "sequelae calcifications in the right upper lobe", "pulmonary nodules interpreted in favor of sequelae": lung_nodule is `present` and this finding is `unmentioned`); an area the report calls atelectasis with no scar or fibrosis word; fibrosis or scar of another organ or of the chest wall.
- detail: `type` (scar_or_band / interstitial_fibrosis / not_stated); `side`; `lobes`.

## pleural_effusion

- `present`: pleural effusion or pleural fluid in any amount, including minimal or small; loculated effusion; empyema; haemothorax; hydropneumothorax. An effusion said to have decreased is still `present`.
- `absent`: pleural effusion denied; an effusion that has resolved.
- Does not count: pleural thickening or calcification with no fluid; pneumothorax on its own; ascites.
- detail: `side`; `amount` (minimal / small / moderate / large / not_stated; the larger side); `thickness_mm`, the largest thickness stated, or null.

## mosaic_attenuation_pattern

- `present`: "mosaic attenuation", "mosaic perfusion", "mosaic pattern".
- `uncertain`: air trapping described with no mosaic word; mosaic attenuation offered as one of two readings ("a mild mosaic attenuation pattern or breath artifacts").
- `absent`: denied.
- Does not count: crazy paving (it is a lung_opacity and an interlobular_septal_thickening, not a mosaic pattern); ground-glass opacity; aeration differences with no mosaic word.
- detail: `side`.

## peribronchial_thickening

- `present`: peribronchial thickening or cuffing; peribronchovascular thickening; bronchial wall thickening; thickened bronchial walls.
- `absent`: denied.
- Does not count: "peribronchial infiltration" (it is a lung_opacity); bronchiectasis on its own; mucus plugging; bronchitis or bronchiolitis named with no wall thickening.
- detail: `side`; `lobes`.

## consolidation

- `present`: consolidation; consolidated area; consolidative opacity or infiltrate; "nodular consolidation"; with or without air bronchograms.
- `uncertain`: air bronchogram with no consolidation word; "atelectasis or consolidation", "consolidation-atelectasis".
- `absent`: consolidation denied. The general denials also deny consolidation, exactly as they deny lung_opacity: "No mass or infiltrative lesion was detected in both lungs", "no active infiltration or mass lesion", "no mass-nodule-infiltration" are `absent` here.
- Does not count (these are statements that something is there; a denial is never turned into `unmentioned` by this list): ground-glass opacity, infiltration or density increase with no consolidation word; pneumonia, bronchopneumonia or pneumonic infiltration named with no consolidation word ("Findings consistent with Covid pneumonia" leaves consolidation `unmentioned`; the pneumonia rule belongs to lung_opacity only); atelectasis or collapse on its own.
- detail: `side`; `lobes`.

## bronchiectasis

- `present`: bronchiectasis of any type or extent; traction bronchiectasis; bronchiolectasis; "bronchiectatic changes"; dilated or ectatic bronchi; bronchial dilatation.
- `absent`: denied.
- detail: `type` (cylindrical / varicose / cystic / traction / not_stated); `side`; `lobes`.

## interlobular_septal_thickening

- `present`: interlobular septal thickening; "septal thickening"; thickened interlobular septa; crazy paving; Kerley lines.
- `uncertain`: "interstitial thickening" with no septal word; intralobular septal thickening alone.
- `absent`: denied.
- Does not count: "fibrotic septa" (it is a pulmonary_fibrotic_sequela); reticulation or reticular density on its own.
- detail: `side`.

# Output

Fill the JSON schema. For each finding, in this order:

1. `quotes`: up to three exact substrings of the report, 25 words or fewer each, that the status rests on. Copy them character for character, including odd translated wording, typos, spacing and punctuation. No paraphrase and no section headers. Never use "..." to skip the middle of a sentence: quote one unbroken stretch of text, and shorten it by quoting less. The list is empty only when the status is `unmentioned`.
2. `why`: one short sentence in English, 15 words or fewer, naming the rule you applied.
3. `status`: one of `present`, `probable`, `uncertain`, `absent`, `unmentioned`.
4. `detail`: the finding's fields. Fill them only from what the report states, and only when the status is `present` or `probable`. In every other case, and whenever the report does not say, use `not_stated`, null or an empty list. Never estimate a size the report does not give.
