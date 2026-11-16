# CT-RATE 方法一句庫草稿（train 句子自動挑選）

參數：{'MIN_POS': 20, 'MIN_NEG': 20, 'SILENT_RATE': 0.2, 'DENY_SHARE': 0.2}；陰性句 214 種；填充句（18 類都不引用的高頻正常句）12 種。

## 每類陽性句與陰性處理

| 疾病 | 陰性不寫（silent） | 陽性樣板句 | 使用次數（0＝通用句） | 陰性時最常用的覆蓋句 |
|---|---|---|---|---|
| 醫療器材 | 是 | A central venous catheter is observed. | 50 | — |
| 動脈壁鈣化 | 是 | Calcified atherosclerotic changes were observed in the wall of the abdominal aorta. | 73 | The heart and mediastinal vascular structures have a natural appearance.（760） |
| 心臟肥大 | 否 | Heart size increased. | 705 | Mediastinal main vascular structures, heart contour, size are normal.（4252） |
| 心包膜積液 | 否 | There is minimal pericardial effusion. | 187 | Pericardial effusion-thickening was not observed.（7638） |
| 冠狀動脈鈣化 | 是 | Calcific atheroma plaques are observed in the coronary arteries. | 103 | The heart and mediastinal vascular structures have a natural appearance.（760） |
| 食道裂孔疝氣 | 是 | Sliding type hiatal hernia was observed. | 196 | — |
| 淋巴結腫大 | 否 | Mediastinal lymphadenopathy. | 0 | No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected.（5759） |
| 肺氣腫 | 是 | There are minimal emphysematous changes in both lungs. | 436 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma.（767） |
| 肺塌陷 | 是 | There are sometimes linear atelectasis in both lungs. | 94 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma.（767） |
| 肺結節 | 否 | There are millimetric nonspecific nodules in both lungs. | 358 | No mass or infiltrative lesion was detected in both lungs.（1406） |
| 肺浸潤 | 否 | Ground glass opacities in both lungs. | 0 | No mass or infiltrative lesion was detected in both lungs.（1406） |
| 纖維化後遺症 | 是 | There are minimal pleuroparenchymal sequelae changes in both lung apexes. | 37 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma.（767） |
| 肋膜積液 | 否 | Bilateral pleural effusion. | 0 | Pleural effusion-thickening was not detected.（2682） |
| 馬賽克衰減 | 是 | There is a mosaic attenuation pattern in both lungs. | 38 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma.（767） |
| 支氣管周圍增厚 | 是 | There is minimal peribronchial thickening in both lungs. | 50 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma.（767） |
| 實質化 | 否 | Consolidation in both lungs. | 0 | No mass or infiltrative lesion was detected in both lungs.（1406） |
| 支氣管擴張 | 是 | There is minimal bronchiectasis in the central parts of both lungs. | 112 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma.（767） |
| 小葉間隔增厚 | 是 | Interlobular septal thickening in both lungs. | 0 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma.（767） |

## 陰性句（前 25 種，依次數）

| 次數 | 否定的類別 | 句子 |
|---|---|---|
| 7638 | 心包膜積液 | Pericardial effusion-thickening was not observed. |
| 5759 | 淋巴結腫大 | No enlarged lymph nodes in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions were detected. |
| 4252 | 心臟肥大 | Mediastinal main vascular structures, heart contour, size are normal. |
| 2682 | 肋膜積液 | Pleural effusion-thickening was not detected. |
| 2489 | 心臟肥大 | As far as can be observed: Heart contour and size are normal. |
| 2015 | 心包膜積液、肋膜積液 | No pleural or pericardial effusion was detected. |
| 1673 | 心包膜積液 | Pericardial thickening-effusion was not detected. |
| 1632 | 心臟肥大 | Heart contour size is natural. |
| 1456 | 淋巴結腫大 | No pathologically enlarged lymph nodes were detected in the mediastinum and hilar regions. |
| 1406 | 實質化、肺結節、肺浸潤 | No mass or infiltrative lesion was detected in both lungs. |
| 1361 | 淋巴結腫大 | No lymph node was detected in mediastinal and bilateral hilar pathological size and appearance. |
| 1330 | 肋膜積液 | Pleural effusion-thickening was not detected in both hemithorax. |
| 1273 | 心包膜積液 | Pericardial effusion was not detected. |
| 1256 | 心臟肥大 | As far as can be seen; mediastinal main vascular structures, heart contour, size are normal. |
| 1020 | 淋巴結腫大 | No pathological LAP was detected in the mediastinum. |
| 903 | 淋巴結腫大 | No enlarged lymph nodes in pathological dimensions were detected. |
| 767 | 肺塌陷、支氣管擴張、實質化、肺氣腫、小葉間隔增厚、肺結節、肺浸潤、馬賽克衰減、支氣管周圍增厚、纖維化後遺症 | When examined in the lung parenchyma window; Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma. |
| 760 | 動脈壁鈣化、心臟肥大、冠狀動脈鈣化 | The heart and mediastinal vascular structures have a natural appearance. |
| 738 | 肋膜積液 | Bilateral pleural thickening-effusion was not detected. |
| 687 | 淋巴結腫大 | There are no pathologically enlarged lymph nodes in the mediastinum and hilar regions. |
| 645 | 淋巴結腫大 | No enlarged lymph nodes were detected in prevascular, pre-paratracheal, subcarinal or bilateral hilar-axillary pathological dimensions. |
| 590 | 心臟肥大 | Heart contour and size are normal. |
| 519 | 肺結節 | No mass was detected in both lungs. |
| 512 | 肋膜積液 | No pleural effusion was detected. |
| 454 | 淋巴結腫大 | No lymph node was observed in the supraclavicular fossa, axilla and mediastinum in pathological size and appearance. |

## 填充句（可選）

| 次數 | 平均位置 | 句子 |
|---|---|---|
| 6840 | 0.86 | Bilateral adrenal glands were normal and no space-occupying lesion was detected. |
| 5843 | 1.00 | Vertebral corpus heights are preserved. |
| 5835 | 0.78 | No space-occupying lesion was detected in the liver that entered the cross-sectional area. |
| 5706 | 0.03 | Trachea, both main bronchi are open. |
| 5487 | 0.93 | Bone structures in the study area are natural. |
| 4984 | 0.71 | Upper abdominal organs included in the sections are normal. |
| 4663 | 0.34 | Thoracic esophagus calibration was normal and no significant tumoral wall thickening was detected. |
| 4037 | 0.38 | Thoracic esophagus calibration was normal and no significant pathological wall thickening was detected. |
| 3885 | 0.19 | Thoracic aorta diameter is normal. |
| 2868 | 0.14 | No occlusive pathology was detected in the trachea and both main bronchi. |
| 2822 | 0.09 | Trachea and both main bronchi are open. |
| 2676 | 0.33 | Mediastinal structures cannot be evaluated optimally because contrast material is not given. |

## 暫定門檻（organ_gate OOF）與分類器在 dev 的參考線

| 疾病 | t_neg | t_pos | t_f1 | train OOF F1 | dev 敏感度 | dev 特異度 | dev F1 |
|---|---|---|---|---|---|---|---|
| 醫療器材 | 0.173 | 0.784 | 0.637 | 0.613 | 0.673 | 0.909 | 0.614 |
| 動脈壁鈣化 | 0.247 | 0.838 | 0.626 | 0.780 | 0.828 | 0.912 | 0.774 |
| 心臟肥大 | 0.324 | 0.810 | 0.782 | 0.643 | 0.662 | 0.938 | 0.620 |
| 心包膜積液 | 0.164 | 0.787 | 0.766 | 0.418 | 0.559 | 0.940 | 0.477 |
| 冠狀動脈鈣化 | 0.248 | 0.847 | 0.584 | 0.729 | 0.812 | 0.892 | 0.735 |
| 食道裂孔疝氣 | 0.206 | 0.775 | 0.624 | 0.448 | 0.555 | 0.861 | 0.472 |
| 淋巴結腫大 | 0.156 | 0.809 | 0.745 | 0.418 | 0.538 | 0.920 | 0.430 |
| 肺氣腫 | 0.206 | 0.771 | 0.540 | 0.487 | 0.639 | 0.748 | 0.491 |
| 肺塌陷 | 0.226 | 0.765 | 0.512 | 0.544 | 0.627 | 0.729 | 0.541 |
| 肺結節 | 0.268 | 0.732 | 0.307 | 0.685 | 0.911 | 0.225 | 0.695 |
| 肺浸潤 | 0.161 | 0.778 | 0.484 | 0.750 | 0.761 | 0.812 | 0.754 |
| 纖維化後遺症 | 0.261 | 0.733 | 0.445 | 0.501 | 0.734 | 0.529 | 0.519 |
| 肋膜積液 | 0.370 | 0.503 | 0.786 | 0.854 | 0.854 | 0.979 | 0.851 |
| 馬賽克衰減 | 0.161 | 0.810 | 0.679 | 0.379 | 0.491 | 0.888 | 0.334 |
| 支氣管周圍增厚 | 0.208 | 0.787 | 0.608 | 0.368 | 0.512 | 0.800 | 0.352 |
| 實質化 | 0.196 | 0.849 | 0.651 | 0.620 | 0.701 | 0.875 | 0.630 |
| 支氣管擴張 | 0.211 | 0.768 | 0.598 | 0.324 | 0.545 | 0.802 | 0.359 |
| 小葉間隔增厚 | 0.172 | 0.840 | 0.670 | 0.441 | 0.656 | 0.856 | 0.455 |

- 分類器單獨（organ_gate、t_f1）dev macro F1 = **0.561**（v6 標籤、uncertain 排除；這是方法一 1B 與方法四疾病有無的參考線，不經 Qwen）。
- oracle 樣板：dev 2384 例，平均 61.0 字、7.1 句（原 Findings 平均 196.3 字）。
