# CT-RATE 方法一樣板：dev 範例（oracle＝v6 標籤真值套樣板；1B＝organ_gate 暫定 t_f1 決策）

只供檢視樣板寫法，沒有跑 Qwen 評估。test_locked 未讀。

## train_5627_a_1

- v6 陽性：肺結節；uncertain：無
- 1B 決策陽性：食道裂孔疝氣、肺氣腫、肺結節、纖維化後遺症

**原報告 Findings**

> Trachea and both main bronchi are open. No occlusive pathology was detected in the trachea and both main bronchi. There are millimetric nonspecific nodules in both lungs. No mass or infiltrative lesion was detected in both lungs. Mediastinal structures cannot be evaluated optimally because contrast material is not given. As far as can be observed: Heart contour and size are normal. No pleural or pericardial effusion was detected. The widths of the mediastinal main vascular structures are normal. No pathologically enlarged lymph nodes were detected in the mediastinum and hilar regions. No pathological wall thickness increase was observed in the esophagus within the sections. No upper abdominal free fluid-collection was detected in the sections. No enlarged lymph nodes in pathological dimensions were detected. In the upper abdominal organs within the sections, there is no mass with distinguishable borders as far as it can be observed within the borders of non-enhanced CT. Thoracic vertebral corpus heights, alignments and densities are normal. Intervertebral disc distances are preserved. The neural foramina are open. No fractures or lytic-destructive lesions were detected in the bone structures within the sections.

**oracle 樣板**

> Mediastinal main vascular structures, heart contour, size are normal. Pericardial effusion-thickening was not observed. There are millimetric nonspecific nodules in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. There was no finding compatible with bilateral pleural effusion, pneumothorax or pneumonia.

**1B 樣板（分類器決策）**

> Mediastinal main vascular structures, heart contour, size are normal. There are minimal pleuroparenchymal sequelae changes in both lung apexes. Pericardial effusion-thickening was not observed. There are minimal emphysematous changes in both lungs. There are millimetric nonspecific nodules in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. Sliding type hiatal hernia was observed. There was no finding compatible with bilateral pleural effusion, pneumothorax or pneumonia.

## train_712_a_1

- v6 陽性：肺結節；uncertain：無
- 1B 決策陽性：肺結節

**原報告 Findings**

> Trachea and main bronchi are open. No pathological lymph node was detected in the mediastinum. The heart and mediastinal vascular structures have a natural appearance. Esophagus is within normal limits. Pleural effusion-thickening was not detected in both hemithorax. In the evaluation of both lung parenchyma; No suspicious mass, nodule or infiltration was detected in both lungs. There are millimetric non-specific nodules in the bilateral lung. In the sections passing through the upper part of the abdomen, the bilateral adrenal glands appear natural. No significant pathology was detected in the abdominal sections. No obvious pathology was detected in bone structures.

**oracle 樣板**

> Mediastinal main vascular structures, heart contour, size are normal. Pericardial effusion-thickening was not observed. There are millimetric nonspecific nodules in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. There was no finding compatible with bilateral pleural effusion, pneumothorax or pneumonia.

**1B 樣板（分類器決策）**

> Mediastinal main vascular structures, heart contour, size are normal. Pericardial effusion-thickening was not observed. There are millimetric nonspecific nodules in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. There was no finding compatible with bilateral pleural effusion, pneumothorax or pneumonia.

## train_3369_a_1

- v6 陽性：肺浸潤、實質化；uncertain：無
- 1B 決策陽性：肺浸潤、實質化、小葉間隔增厚

**原報告 Findings**

> Trachea and both main bronchi are open. There is no obstructive pathology in the trachea and both main bronchi. Peripheral and central consolidation and ground-glass appearances are observed in both lungs, more prominently in the lower lobes and peripheral areas. Many of the findings described are round in shape. Although the appearances are not specific, the appearances described during the pandemic process were evaluated in favor of Covid-19 pneumonia. No mass was detected in both lungs. Mediastinal structures cannot be evaluated optimally because contrast material is not given. As far as can be observed: Heart contour and size are normal. No pleural or pericardial effusion was detected. The widths of the mediastinal main vascular structures are normal. There are no pathologically enlarged lymph nodes in the mediastinum and hilar regions. No pathological wall thickness increase was observed in the esophagus within the sections. No upper abdominal free fluid-collection was detected in the sections. No enlarged lymph nodes in pathological dimensions were detected. In the upper abdominal organs within the sections, there is no mass with distinguishable borders as far as it can be observed within the borders of non-enhanced CT. Thoracic vertebral corpus heights, alignments and densities are normal. Intervertebral disc distances are preserved. The neural foramina are open. No fractures or lytic-destructive lesions were detected in the bone structures within the sections.

**oracle 樣板**

> Mediastinal main vascular structures, heart contour, size are normal. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No mass was detected in both lungs. No pleural or pericardial effusion was detected. Ground glass opacities in both lungs. Consolidation in both lungs.

**1B 樣板（分類器決策）**

> Mediastinal main vascular structures, heart contour, size are normal. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No mass was detected in both lungs. No pleural or pericardial effusion was detected. Ground glass opacities in both lungs. Consolidation in both lungs. Interlobular septal thickening in both lungs.

## train_9895_a_1

- v6 陽性：肺浸潤、實質化；uncertain：無
- 1B 決策陽性：肺浸潤、實質化、小葉間隔增厚

**原報告 Findings**

> Trachea and main bronchi are open. Right upper-bilateral lower paratracheal lymph nodes in millimetric size are observed. No pathological LAP was detected in the mediastinum. The heart and mediastinal vascular structures have a natural appearance. Pleural effusion-thickening was not detected in both hemithorax. In the evaluation of both lung parenchyma; Peripherally located consolidation areas are observed in both lungs, where peripherally located ground glass densities that involve all segments except the right lung lower lobe become more consolidated. Air bronchogram is observed within the consolidation areas in the left lung lower lobe lateobasal segment. An inverted halo sign is formed in the consolidations in the upper lobe of the right lung and the lower lobe of the left lung in the superior segment and basal segment, and its central is of lower density. In the sections passing through the upper part of the abdomen, the bilateral adrenal glands appear natural. No significant pathology was detected in the abdominal sections. No lytic-destructive lesions were detected in bone structures.

**oracle 樣板**

> Mediastinal main vascular structures, heart contour, size are normal. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No mass was detected in both lungs. No pleural or pericardial effusion was detected. Ground glass opacities in both lungs. Consolidation in both lungs.

**1B 樣板（分類器決策）**

> Mediastinal main vascular structures, heart contour, size are normal. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No mass was detected in both lungs. No pleural or pericardial effusion was detected. Ground glass opacities in both lungs. Consolidation in both lungs. Interlobular septal thickening in both lungs.

## train_18978_a_1

- v6 陽性：肺塌陷、肺浸潤、實質化、小葉間隔增厚；uncertain：無
- 1B 決策陽性：肺浸潤、實質化、小葉間隔增厚

**原報告 Findings**

> Trachea, both main bronchi are open. No occlusive pathology was observed in the lumen. The mediastinum could not be evaluated optimally in the non-contrast examination. As far as can be seen; mediastinal main vascular structures, heart contour, size are normal. Pericardial effusion-thickening was not observed. Thoracic esophagus calibration was normal and no significant pathological wall thickening was detected. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. When examined in the lung parenchyma window; Patchy ground-glass consolidations with a crazy paving pattern and vascular enlargement, more common in multilobar, multisegmentary lower lobe basal segments in both lungs, were observed. Linear atelectatic changes accompany the consolidations in the basal segments of the lower lobes of both lungs and the inferior lingular segment of the left lung upper lobe. No mass lesion with distinguishable borders was detected in both lungs. The upper abdominal organs are normal as far as can be seen in the sections. No space-occupying lesion was detected in the liver that entered the cross-sectional area. Bilateral adrenal glands were normal and no space-occupying lesion was detected. Bone structures in the study area are natural. Vertebral corpus heights are preserved.

**oracle 樣板**

> Mediastinal main vascular structures, heart contour, size are normal. There are sometimes linear atelectasis in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No mass was detected in both lungs. No pleural or pericardial effusion was detected. Ground glass opacities in both lungs. Consolidation in both lungs. Interlobular septal thickening in both lungs.

**1B 樣板（分類器決策）**

> Mediastinal main vascular structures, heart contour, size are normal. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No mass was detected in both lungs. No pleural or pericardial effusion was detected. Ground glass opacities in both lungs. Consolidation in both lungs. Interlobular septal thickening in both lungs.

## train_12599_a_1

- v6 陽性：醫療器材、動脈壁鈣化、冠狀動脈鈣化、肺塌陷；uncertain：無
- 1B 決策陽性：醫療器材、動脈壁鈣化、心臟肥大、冠狀動脈鈣化、肺氣腫、肺塌陷、肺結節、肺浸潤、纖維化後遺症、馬賽克衰減、支氣管周圍增厚、實質化、支氣管擴張、小葉間隔增厚

**原報告 Findings**

> Heart sizes are of normal width. Diffuse calcific atherosclerotic plaques are observed in the coronary arteries. A nasogastric tube is available. Pericardial effusion was not detected. Wall calcifications of the ascending aorta, aortic arch and thoracic aorta are observed. A fusiform slight increase in diameter is observed in the aortic arch and thoracic aorta. Thoracic aorta diameter was measured 35 mm at its widest point. No lymph node was observed in the mediastinum in pathological size and appearance. Trachea, both main bronchi, lobar and segmental bronchi, air passages are open. No pneumonia was detected in the lung parenchyma. Not enough inspiration. Subsegmental atelectasis areas are observed in both lung lower lobes. No pneumonia was detected. No pleural effusion was observed. No suspicious mass or nodular space-occupying lesion was detected in the aerated lung parenchyma. No pleural effusion was detected. No lytic-destructive space-occupying lesion was detected in bone structures.

**oracle 樣板**

> Mediastinal main vascular structures, heart contour, size are normal. A central venous catheter is observed. Calcific atheroma plaques are observed in the coronary arteries. There are sometimes linear atelectasis in both lungs. No mass or infiltrative lesion was detected in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No pleural or pericardial effusion was detected. Calcified atherosclerotic changes were observed in the wall of the abdominal aorta.

**1B 樣板（分類器決策）**

> There is minimal bronchiectasis in the central parts of both lungs. There is minimal peribronchial thickening in both lungs. There are minimal pleuroparenchymal sequelae changes in both lung apexes. A central venous catheter is observed. Heart size increased. Calcific atheroma plaques are observed in the coronary arteries. There are sometimes linear atelectasis in both lungs. There are minimal emphysematous changes in both lungs. There are millimetric nonspecific nodules in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No pleural or pericardial effusion was detected. Ground glass opacities in both lungs. Consolidation in both lungs. There is a mosaic attenuation pattern in both lungs. Interlobular septal thickening in both lungs. Calcified atherosclerotic changes were observed in the wall of the abdominal aorta.

## train_19123_b_1

- v6 陽性：動脈壁鈣化、冠狀動脈鈣化、食道裂孔疝氣、肺浸潤、纖維化後遺症、肋膜積液、實質化；uncertain：無
- 1B 決策陽性：醫療器材、動脈壁鈣化、冠狀動脈鈣化、肺氣腫、肺塌陷、肺結節、纖維化後遺症、肋膜積液、馬賽克衰減、支氣管周圍增厚、支氣管擴張

**原報告 Findings**

> Mediastinal main vascular structures and cardiac examination were not evaluated optimally because of the lack of IV contrast. As far as can be observed, the calibration of the mediastinal vascular structures and the heart contour size are normal. Calcified atheroma plaques were observed on the wall of the thoracic aorta and coronary vascular structures. Severely prominent rotoscoliosis was observed. Secondary mediastinal vascular structures and heart are deviated to the left. Trachea, both main bronchi are open and no obstructive pathology is observed. No pathological increase in wall thickness was detected in the thoracic esophagus. Mixed type hiatal hernia was observed at the lower end of the esophagus. No lymph node was detected in the mediastinum in pathological size and appearance. When examined in the lung parenchyma window; In the right lung lower lobe mediobasal, laterobasal and posterobasal segments, there is an area of increase in density consistent with consolidation in which air bronchograms are observed, and the sequela was evaluated in favor of parenchymal change. No active infiltration or mass lesion was observed in both lungs. Findings evaluated in favor of pneumonic infiltration described in the previous CT examination show total regression in the current examination. In the current examination, a newly developed free effusion up to a depth of approximately 25 mm is observed in the right pleural space. Pericardial, left pleural effusion was not detected. In the upper abdominal sections within the image, no pathology was detected as far as can be observed within the borders of non-contrast CT.

**oracle 樣板**

> Mediastinal main vascular structures, heart contour, size are normal. There are minimal pleuroparenchymal sequelae changes in both lung apexes. Calcific atheroma plaques are observed in the coronary arteries. Pericardial effusion-thickening was not observed. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No mass was detected in both lungs. Sliding type hiatal hernia was observed. Ground glass opacities in both lungs. Consolidation in both lungs. Bilateral pleural effusion. Calcified atherosclerotic changes were observed in the wall of the abdominal aorta.

**1B 樣板（分類器決策）**

> Mediastinal main vascular structures, heart contour, size are normal. There is minimal bronchiectasis in the central parts of both lungs. There is minimal peribronchial thickening in both lungs. There are minimal pleuroparenchymal sequelae changes in both lung apexes. A central venous catheter is observed. Calcific atheroma plaques are observed in the coronary arteries. Pericardial effusion-thickening was not observed. There are sometimes linear atelectasis in both lungs. There are minimal emphysematous changes in both lungs. There are millimetric nonspecific nodules in both lungs. No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. No pneumonic infiltration or consolidation area was detected in the lung parenchyma. There is a mosaic attenuation pattern in both lungs. Bilateral pleural effusion. Calcified atherosclerotic changes were observed in the wall of the abdominal aorta.

## train_266_a_1

- v6 陽性：醫療器材、動脈壁鈣化、心臟肥大、冠狀動脈鈣化、食道裂孔疝氣、淋巴結腫大、肺結節、肺浸潤、肋膜積液、支氣管周圍增厚、實質化、小葉間隔增厚；uncertain：無
- 1B 決策陽性：醫療器材、心臟肥大、心包膜積液、冠狀動脈鈣化、淋巴結腫大、肺塌陷、肺結節、肺浸潤、肋膜積液、馬賽克衰減、小葉間隔增厚

**原報告 Findings**

> Bilateral gynecomastia was observed. The trachea was in the midline of both main bronchi and no obstructive pathology was detected in the lumen. Both thyroid parenchyma are heterogeneous and hypodense nodules are observed. Correlation with USG is recommended. Mediastinal and vascular structures could not be evaluated optimally in the non-contrast examination. As far as can be observed, the thoracic aorta calibration is normal. The pulmonary trunk, both pulmonary arteries, and the heart have increased in size. Surgical suture materials secondary to previous bypass surgery were observed in the sternum and anterior mediastinum. Pericardial effusion-thickening was not observed. Stent is observed in LAD, and there are atherosclerotic wall calcifications in the coronary arteries and aortic arch. Thoracic esophageal calibration was normal and no significant tumoral wall thickening was detected. Type 1 hiatal hernia was observed in the lower end of the esophagus. Prevascular right upper, bilateral lower paratracheal, aorto pulmonary lymph nodes reaching pathological dimensions with the largest 17x14mm were observed. Effusion reaching a thickness of 28 mm in the right pleural space and 12 mm in the left pleural space is observed, and the effusion extends to both major fissures. No enlarged lymph nodes in subcarinal or bilateral hilar-axillary pathological dimensions were detected. When examined in the lung parenchyma window; Thickening and diffuse ground glass densities were observed in the peribronchovascular interstitium of both lungs. Interlobar-intralobular septal thickenings were observed in both lungs, and focal ground glass density and focal nodular consolidation area were observed in the anterior segment of the left lung upper lobe. Ground glass densities were concentrated in the posterobasal segment of the lower lobe of the right lung, and centriacinar nodular infiltrates were also noted in places. Findings were initially evaluated in favor of infective processes. It is recommended to be evaluated together with clinical and laboratory. No mass lesion with distinguishable borders was detected in both lungs. No pleural effusion was detected. In the evaluation of upper abdominal organs including sections; liver, spleen, pancreas and both kidneys are natural. The right adrenal gland locus is normal, and no space-occupying lesion was detected. Diffuse thickening was observed in the left adrenal gland. Millimetric calculus was observed in the gallbladder lumen. No intra-abdominal free fluid or pathological lymph nodes were detected. Bone structures in the study area are natural. Vertebral corpus heights are preserved.

**oracle 樣板**

> There is minimal peribronchial thickening in both lungs. A central venous catheter is observed. Heart size increased. Calcific atheroma plaques are observed in the coronary arteries. Pericardial effusion-thickening was not observed. There are millimetric nonspecific nodules in both lungs. Sliding type hiatal hernia was observed. Mediastinal lymphadenopathy. Ground glass opacities in both lungs. Consolidation in both lungs. Bilateral pleural effusion. Interlobular septal thickening in both lungs. Calcified atherosclerotic changes were observed in the wall of the abdominal aorta.

**1B 樣板（分類器決策）**

> A central venous catheter is observed. Heart size increased. Calcific atheroma plaques are observed in the coronary arteries. There are sometimes linear atelectasis in both lungs. There are millimetric nonspecific nodules in both lungs. There is minimal pericardial effusion. Mediastinal lymphadenopathy. Ground glass opacities in both lungs. No consolidation was detected. There is a mosaic attenuation pattern in both lungs. Bilateral pleural effusion. Interlobular septal thickening in both lungs.

