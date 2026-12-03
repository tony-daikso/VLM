# final_v2：把 MIL 增益併入最終分數（2026-12-03）

使用者已同意「併入最終分數」。只用 5 mm；未碰 test_locked／官方 valid；inputs/ 與 mil_5dz/ 既有檔案未修改。dev 僅做「套用已凍結參數 + 重算已讀過的數字」，沒有用於任何選擇。

## 檔案
- scores_train_oof_prob_v2.csv（21,484 列）、scores_dev_prob_v2.csv（2,384 列）：欄位、順序、volume 與原檔完全相同，格式 %.6f。
- stacker_platt_params.json / .pkl：每病 Platt（coef, intercept, n_fit）、最終堆疊器（mean/scale/coef/intercept，等同 mil_5dz/results/frozen_arm.json）、每折堆疊器（5 折）。
- fallback_ids.json：各病各 part 沒有 MIL 分數、沿用原機率的 volume 清單（key = 疾病|oof/dev）。
- verification.json、build.log：驗證結果；src/build_v2.py：建檔程式（python3 -I；套件 ../pylib）。

## 建立方式
1. 5 個疾病：淋巴結腫大(M)、心包膜積液(P)、實質化(L)、冠狀動脈鈣化(C)、動脈壁鈣化(C)。堆疊分數取自 mil_5dz/results/{oof,dev}_scores_<病>.csv 的 stack 欄（MIL logit + 現行最終 logit(機率截斷 1e-6)；StandardScaler + LR(C=1, balanced)；依 fold 巢狀 OOF；dev 用全 train OOF 擬合的最終堆疊器）。
2. Platt：與現行最終分數（ctrate_xres/src/final.py：LogisticRegression(C=1e6) 以 logit 為單一特徵，在 train OOF 有標籤列上擬合）同法；這裡的特徵是 stack logit，擬合只用 train OOF（labels_traindev.csv），再原樣套用到 dev（dev 沒有用於擬合）。p = sigmoid(coef*z + intercept)。
3. 其餘 13 類欄位由原檔直接複製，驗證為逐位元相同。
4. 沒有 MIL 分數的列保留現行最終機率（不刪列）：train_5174_a_1、train_9792_a_1（5 mm 心臟 mask 不足、無 patch）；另外，train 中該病標籤為 NaN 的列也沒有 MIL 分數（MIL index 只含該組有標籤者），同樣保留原機率。這些列評估時本來就被排除（標籤 NaN）或僅為兩例排除 id，不影響任何 AUROC。dev 無 fallback 列。各病 train fallback 列數：淋巴結 60、心包 27、實質化 193、冠狀 886、動脈壁 886（含 2 個排除 id；明細見 fallback_ids.json）。
5. 限制：fallback 列的機率沒有經過 Platt 重校正（與 v2 其他列的校正來源不同）；若單例推論遇到無 MIL 分數的病例，沿用舊最終機率。

## Platt 參數（train OOF 擬合）
| 疾病 | coef | intercept | n_fit |
|---|---|---|---|
| 淋巴結腫大 | 0.99331 | -2.48001 | 21,424 |
| 心包膜積液 | 0.84548 | -2.54414 | 21,457 |
| 實質化 | 0.99174 | -1.51264 | 21,291 |
| 冠狀動脈鈣化 | 0.99370 | -1.35690 | 20,433 |
| 動脈壁鈣化 | 0.98149 | -1.26401 | 20,268 |

## MD5
- 23d44ec6323b447ee71c6def98c7c537  scores_dev_prob_v2.csv
- b5dc9355f8fa4a70c685cf0e652e58c0  scores_train_oof_prob_v2.csv
- 616b2ab95a0f3dc2c99cbd91643c90fc  stacker_platt_params.json
- da37aea0d4cc0c8fe7ecd4f151d0549f  stacker_platt_params.pkl
- b7aacf8dd907e5e991852e9b339dd56e  fallback_ids.json
- 6e267677b810265de106912c5de12c1f  src/build_v2.py
- 原檔（未動）：inputs/scores_dev_prob.csv 6cf9453c9ee4a987c5b206433213d79a；inputs/scores_train_oof_prob.csv 9ce18fc8c44031bfa6256671f8174387；mil_5dz/results/frozen_arm.json e6d1df04796a6a8edd548ef91412d1d8
- verification.json 與 build.log 因為記錄執行輸出，md5 見目錄實際檔案。

## 單例推論所需元件（未改動 OWL_Workflow／production）
對新病例輸出這 5 病的 v2 分數需要：
1. MIL 模型：/mnt/shared/p01/Tony/ctrate_5mm_retest/mil_5dz/models/{M,P,L,C}/final.pt（M=淋巴結、P=心包、L=實質化、C=冠狀＋動脈壁 2 輸出；args_final.json 為訓練設定，md5 見 mil_5dz/results/models_md5.txt）。骨幹預訓練權重 mil_5dz/resnet18-f37072fd.pth。patch 擷取：mil_5dz/src/mil_extract.py（每例 96 個 patch，需 5 mm TS mask 的心臟等器官）；推論：mil_5dz/src/mil_train.py 的模型類別，輸出 logit_<病>。
2. 現行最終 logit：該病例的 opt6 最終機率（18 類管線），轉 logit（截斷 1e-6）。
3. 堆疊器：stacker_platt_params.json 中 <病>.stacker_final（mean, scale, coef, intercept；輸入順序 [mil_logit, base_logit]）。
4. Platt：同檔 <病>.platt_coef / platt_intercept，p = sigmoid(coef*z+intercept)，z = 堆疊 logit。
5. 其餘 13 類沿用現行最終分數；心臟 mask 不足（無 patch）的病例退回舊最終機率。
