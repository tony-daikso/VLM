# CT-RATE 18 類報告標籤：v1 與 v2 比較

- v1 檔：`../pilot500_v1_l40s.jsonl`（parse_ok 500 份）
- v2 檔：`../pilot500_v2_l40s.jsonl`（parse_ok 500 份）
- 兩版都有的報告：500 份（只有 v1：0，只有 v2：0），共 9000 格（報告 × 疾病）
- v2 判為 uncertain（遮罩）的格數：112（1.24%）
- 兩版二元結果不同的格數：87（未遮罩 8888 格中的 0.98%）
- 匯出待檢視案例：199 列（`v1_v2_cases.csv`）

二元化規則：v1 的 yes、probably_yes 為陽性，probably_no、no 為陰性；v2 的 present、probable 為陽性，absent、unmentioned 為陰性，uncertain 遮罩，不納入任何與 v2 有關的一致率與 kappa。官方標籤缺漏或同一報告的多筆掃描互相矛盾的格子，只在與官方比較時排除。

## 各疾病摘要

「v1（同子集）」是把 v1 限制在 v2 未遮罩的格子上再與官方比較，分母與 v2 欄相同，兩欄可以直接比。

| 疾病 | v1 陽性 | v2 陽性 | v2 uncertain | 兩版不同 | 兩版一致率 | v1 對官方 一致率 | v1 對官方 kappa | v2 對官方 n | v2 對官方 一致率 | v2 對官方 kappa | v1（同子集）一致率 | v1（同子集）kappa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 醫療器材 | 99 | 98 | 12 | 2 | 0.996 | 0.970 | 0.900 | 488 | 0.971 | 0.906 | 0.971 | 0.906 |
| 動脈壁鈣化 | 132 | 109 | 26 | 2 | 0.996 | 0.974 | 0.935 | 474 | 0.973 | 0.924 | 0.973 | 0.924 |
| 心臟肥大 | 74 | 71 | 5 | 0 | 1.000 | 0.990 | 0.960 | 495 | 0.996 | 0.984 | 0.996 | 0.984 |
| 心包膜積液 | 56 | 53 | 3 | 0 | 1.000 | 0.994 | 0.970 | 497 | 0.996 | 0.979 | 0.996 | 0.979 |
| 冠狀動脈鈣化 | 130 | 109 | 22 | 1 | 0.998 | 0.998 | 0.995 | 478 | 0.996 | 0.988 | 0.998 | 0.994 |
| 食道裂孔疝氣 | 64 | 64 | 0 | 0 | 1.000 | 0.996 | 0.982 | 500 | 0.996 | 0.982 | 0.996 | 0.982 |
| 淋巴結腫大 | 44 | 39 | 5 | 3 | 0.994 | 0.816 | 0.391 | 495 | 0.814 | 0.362 | 0.820 | 0.390 |
| 肺氣腫 | 88 | 89 | 2 | 3 | 0.994 | 0.992 | 0.973 | 498 | 0.994 | 0.980 | 0.992 | 0.973 |
| 肺塌陷 | 163 | 160 | 8 | 4 | 0.992 | 0.966 | 0.920 | 492 | 0.961 | 0.909 | 0.965 | 0.918 |
| 肺結節 | 241 | 253 | 5 | 22 | 0.956 | 0.958 | 0.916 | 495 | 0.927 | 0.855 | 0.960 | 0.919 |
| 肺浸潤 | 227 | 247 | 2 | 32 | 0.936 | 0.870 | 0.734 | 498 | 0.829 | 0.658 | 0.869 | 0.732 |
| 纖維化後遺症 | 154 | 151 | 13 | 9 | 0.982 | 0.950 | 0.881 | 487 | 0.973 | 0.937 | 0.963 | 0.912 |
| 肋膜積液 | 72 | 72 | 0 | 0 | 1.000 | 0.992 | 0.968 | 500 | 0.992 | 0.968 | 0.992 | 0.968 |
| 馬賽克衰減 | 49 | 48 | 1 | 0 | 1.000 | 0.994 | 0.965 | 499 | 0.996 | 0.977 | 0.996 | 0.977 |
| 支氣管周圍增厚 | 67 | 67 | 0 | 2 | 0.996 | 0.970 | 0.859 | 500 | 0.970 | 0.859 | 0.970 | 0.859 |
| 實質化 | 97 | 96 | 8 | 4 | 0.992 | 0.980 | 0.934 | 492 | 0.980 | 0.933 | 0.988 | 0.959 |
| 支氣管擴張 | 68 | 67 | 0 | 1 | 0.998 | 0.986 | 0.938 | 500 | 0.988 | 0.946 | 0.986 | 0.938 |
| 小葉間隔增厚 | 65 | 63 | 0 | 2 | 0.996 | 0.956 | 0.780 | 500 | 0.960 | 0.796 | 0.956 | 0.780 |

## v1 category × v2 status 交叉表（18 類合計）

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 1745 | 4 | 14 | 6 | 1 |
| probably_yes | 33 | 8 | 65 | 0 | 14 |
| probably_no | 31 | 6 | 23 | 69 | 81 |
| no | 28 | 1 | 10 | 2257 | 4604 |

## 各疾病交叉表

### 醫療器材

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 93 | 0 | 1 | 0 | 0 |
| probably_yes | 0 | 4 | 0 | 0 | 1 |
| probably_no | 0 | 0 | 2 | 0 | 1 |
| no | 0 | 1 | 9 | 0 | 388 |

### 動脈壁鈣化

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 107 | 0 | 1 | 0 | 0 |
| probably_yes | 0 | 0 | 24 | 0 | 0 |
| probably_no | 0 | 0 | 1 | 0 | 0 |
| no | 2 | 0 | 0 | 54 | 311 |

### 心臟肥大

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 71 | 0 | 0 | 0 | 0 |
| probably_yes | 0 | 0 | 3 | 0 | 0 |
| probably_no | 0 | 0 | 2 | 1 | 0 |
| no | 0 | 0 | 0 | 393 | 30 |

### 心包膜積液

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 52 | 0 | 3 | 0 | 0 |
| probably_yes | 1 | 0 | 0 | 0 | 0 |
| probably_no | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 361 | 83 |

### 冠狀動脈鈣化

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 108 | 0 | 0 | 0 | 0 |
| probably_yes | 0 | 0 | 22 | 0 | 0 |
| probably_no | 0 | 0 | 0 | 0 | 0 |
| no | 1 | 0 | 0 | 1 | 368 |

### 食道裂孔疝氣

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 64 | 0 | 0 | 0 | 0 |
| probably_yes | 0 | 0 | 0 | 0 | 0 |
| probably_no | 0 | 0 | 0 | 0 | 1 |
| no | 0 | 0 | 0 | 1 | 434 |

### 淋巴結腫大

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 36 | 0 | 2 | 3 | 0 |
| probably_yes | 3 | 0 | 0 | 0 | 0 |
| probably_no | 0 | 0 | 3 | 64 | 2 |
| no | 0 | 0 | 0 | 377 | 10 |

### 肺氣腫

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 87 | 0 | 0 | 0 | 0 |
| probably_yes | 0 | 0 | 0 | 0 | 1 |
| probably_no | 0 | 2 | 2 | 0 | 4 |
| no | 0 | 0 | 0 | 49 | 355 |

### 肺塌陷

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 150 | 4 | 1 | 0 | 0 |
| probably_yes | 2 | 1 | 4 | 0 | 1 |
| probably_no | 3 | 0 | 3 | 1 | 11 |
| no | 0 | 0 | 0 | 45 | 274 |

### 肺結節

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 225 | 0 | 1 | 2 | 0 |
| probably_yes | 10 | 0 | 1 | 0 | 2 |
| probably_no | 14 | 0 | 3 | 0 | 7 |
| no | 4 | 0 | 0 | 147 | 84 |

### 肺浸潤

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 214 | 0 | 2 | 1 | 1 |
| probably_yes | 5 | 1 | 0 | 0 | 3 |
| probably_no | 10 | 0 | 0 | 3 | 7 |
| no | 17 | 0 | 0 | 186 | 50 |

### 纖維化後遺症

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 139 | 0 | 1 | 0 | 0 |
| probably_yes | 5 | 0 | 7 | 0 | 2 |
| probably_no | 3 | 0 | 4 | 0 | 4 |
| no | 4 | 0 | 1 | 43 | 287 |

### 肋膜積液

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 72 | 0 | 0 | 0 | 0 |
| probably_yes | 0 | 0 | 0 | 0 | 0 |
| probably_no | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 287 | 141 |

### 馬賽克衰減

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 46 | 0 | 0 | 0 | 0 |
| probably_yes | 2 | 0 | 1 | 0 | 0 |
| probably_no | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 12 | 439 |

### 支氣管周圍增厚

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 62 | 0 | 0 | 0 | 0 |
| probably_yes | 4 | 0 | 0 | 0 | 1 |
| probably_no | 1 | 0 | 0 | 0 | 2 |
| no | 0 | 0 | 0 | 13 | 417 |

### 實質化

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 90 | 0 | 2 | 0 | 0 |
| probably_yes | 0 | 2 | 3 | 0 | 0 |
| probably_no | 0 | 4 | 3 | 0 | 41 |
| no | 0 | 0 | 0 | 216 | 139 |

### 支氣管擴張

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 67 | 0 | 0 | 0 | 0 |
| probably_yes | 0 | 0 | 0 | 0 | 1 |
| probably_no | 0 | 0 | 0 | 0 | 1 |
| no | 0 | 0 | 0 | 35 | 396 |

### 小葉間隔增厚

| v1 \ v2 | present | probable | uncertain | absent | unmentioned |
|---|---|---|---|---|---|
| yes | 62 | 0 | 0 | 0 | 0 |
| probably_yes | 1 | 0 | 0 | 0 | 2 |
| probably_no | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 37 | 398 |
