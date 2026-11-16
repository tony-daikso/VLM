# CT-RATE owl18 split report

seed=42, dev_frac=0.1 of official-train patients, 5 folds by patient (numpy default_rng(42).permutation of the sorted patient ids; first 2000 -> dev, rest -> fold = rank % 5).

## scans / patients / texts per split

| split | scans | patients | text_ids |
|---|---|---|---|
| train | 21484 | 17807 | 20466 |
| dev | 2384 | 1980 | 2325 |
| test_locked | 1552 | 1295 | 1504 |
| exclude | 272 | 270 | 272 |
| all | 25692 | 21304 | 24446 |

train folds (scans / patients): fold0: 4296 / 3561, fold1: 4252 / 3560, fold2: 4291 / 3559, fold3: 4318 / 3564, fold4: 4327 / 3563

## exclusions

| reason | scans | base_split train | dev | test_locked |
|---|---|---|---|---|
| ct_missing | 1 | 1 | 0 | 0 |
| head_only | 264 | 230 | 22 | 12 |
| non_chest_series | 7 | 5 | 2 | 0 |
ct_missing scans: train_9510_a_1

## leakage checks

- patients in more than one of train/dev/test_locked (base_split): 0
- train patients in more than one fold: 0
- text_ids shared between splits (identical report text on different scans; used scans only): dev+train: 45, dev+test_locked+train: 25, test_locked+train: 20, dev+test_locked: 1
- text_ids present in official train AND valid: 46; scans carrying them: 865 ({'train': 696, 'test_locked': 93, 'dev': 73, 'exclude': 3}); patients: 861
  - of these 46 texts, a train-side and a valid-side scan agree on: age: 16, sex: 39, study_date: 14, age+sex+study_date: 1, age+sex+date+model+nslice: 0; texts with all 18 v6 labels negative: 39
  - CT-RATE has no patient key shared between official train and valid (ids are train_N / valid_N), so a same-patient overlap can only be screened through metadata (line above), not proven.
- text_ids used by more than one patient (template reports): 176 texts, max 124 patients for one text

## v6 labels: positive rate (masked excluded) and mask rate per split, used scans only

| 疾病 | train 陽性數 | train 陽性率 | train 遮罩率 | dev 陽性數 | dev 陽性率 | dev 遮罩率 | test_locked 陽性數 | test_locked 陽性率 | test_locked 遮罩率 |
|---|---|---|---|---|---|---|---|---|---|
| 醫療器材 | 2953 | 0.142 | 0.0298 | 343 | 0.148 | 0.0268 | 178 | 0.118 | 0.0284 |
| 動脈壁鈣化 | 4442 | 0.219 | 0.0565 | 494 | 0.219 | 0.0554 | 339 | 0.228 | 0.0425 |
| 心臟肥大 | 2280 | 0.107 | 0.0074 | 275 | 0.116 | 0.0055 | 164 | 0.106 | 0.0077 |
| 心包膜積液 | 1487 | 0.069 | 0.0012 | 170 | 0.072 | 0.0029 | 106 | 0.068 | 0.0006 |
| 冠狀動脈鈣化 | 4156 | 0.203 | 0.0488 | 484 | 0.214 | 0.0495 | 319 | 0.214 | 0.0399 |
| 食道裂孔疝氣 | 3013 | 0.140 | 0.0000 | 353 | 0.148 | 0.0000 | 220 | 0.142 | 0.0000 |
| 淋巴結腫大 | 1651 | 0.077 | 0.0027 | 182 | 0.077 | 0.0025 | 122 | 0.079 | 0.0013 |
| 肺氣腫 | 4157 | 0.194 | 0.0020 | 493 | 0.207 | 0.0013 | 303 | 0.196 | 0.0019 |
| 肺塌陷 | 6013 | 0.283 | 0.0100 | 663 | 0.281 | 0.0113 | 412 | 0.268 | 0.0090 |
| 肺結節 | 10612 | 0.505 | 0.0211 | 1220 | 0.522 | 0.0197 | 753 | 0.494 | 0.0180 |
| 肺浸潤 | 8873 | 0.420 | 0.0164 | 988 | 0.420 | 0.0143 | 677 | 0.442 | 0.0122 |
| 纖維化後遺症 | 6072 | 0.287 | 0.0148 | 708 | 0.300 | 0.0113 | 445 | 0.291 | 0.0161 |
| 肋膜積液 | 2543 | 0.118 | 0.0000 | 287 | 0.120 | 0.0000 | 188 | 0.121 | 0.0000 |
| 馬賽克衰減 | 1647 | 0.077 | 0.0021 | 171 | 0.072 | 0.0025 | 127 | 0.082 | 0.0045 |
| 支氣管周圍增厚 | 2603 | 0.121 | 0.0001 | 299 | 0.125 | 0.0000 | 199 | 0.128 | 0.0000 |
| 實質化 | 3847 | 0.181 | 0.0089 | 452 | 0.192 | 0.0109 | 296 | 0.192 | 0.0064 |
| 支氣管擴張 | 2279 | 0.106 | 0.0001 | 279 | 0.117 | 0.0000 | 182 | 0.117 | 0.0000 |
| 小葉間隔增厚 | 2229 | 0.104 | 0.0036 | 250 | 0.105 | 0.0025 | 165 | 0.107 | 0.0026 |

## official labels: positive rate per split, used scans only; agreement with v6 where v6 is not masked

| 疾病 | train | dev | test_locked | 與 v6 一致率（全部未遮罩） |
|---|---|---|---|---|
| 醫療器材 | 0.118 | 0.122 | 0.101 | 0.978 |
| 動脈壁鈣化 | 0.276 | 0.277 | 0.278 | 0.978 |
| 心臟肥大 | 0.104 | 0.112 | 0.104 | 0.993 |
| 心包膜積液 | 0.070 | 0.073 | 0.069 | 0.995 |
| 冠狀動脈鈣化 | 0.244 | 0.254 | 0.249 | 0.994 |
| 食道裂孔疝氣 | 0.141 | 0.147 | 0.140 | 0.996 |
| 淋巴結腫大 | 0.252 | 0.258 | 0.253 | 0.819 |
| 肺氣腫 | 0.193 | 0.207 | 0.195 | 0.995 |
| 肺塌陷 | 0.254 | 0.256 | 0.233 | 0.968 |
| 肺結節 | 0.454 | 0.469 | 0.452 | 0.942 |
| 肺浸潤 | 0.366 | 0.369 | 0.389 | 0.901 |
| 纖維化後遺症 | 0.267 | 0.276 | 0.273 | 0.965 |
| 肋膜積液 | 0.118 | 0.121 | 0.120 | 0.993 |
| 馬賽克衰減 | 0.073 | 0.069 | 0.080 | 0.996 |
| 支氣管周圍增厚 | 0.103 | 0.106 | 0.111 | 0.967 |
| 實質化 | 0.175 | 0.185 | 0.191 | 0.986 |
| 支氣管擴張 | 0.100 | 0.108 | 0.108 | 0.992 |
| 小葉間隔增厚 | 0.079 | 0.081 | 0.079 | 0.970 |

age missing: 7 scans; sex missing: 3 scans; official label missing: 0 scans
