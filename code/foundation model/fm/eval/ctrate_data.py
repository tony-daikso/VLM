"""CT-RATE 18 疾病多標籤分類任務表：manifest + 標籤 csv + 快取存在性 + 排除規則。只回 train／val（test／test_locked 永不回傳）。

切分：沿用 manifest 的 split（來自 CT-RATE/labels/split_traindev_full.csv：train->train、dev->val）。
dev 2,384 筆是專案內自官方 CT-RATE train 以 patient 為單位切出的（官方 valid 與 test 不在 vol5_5mm，taipei1 沒有），
所以此處的「val」不是官方 validation。ReXGroundingCT 隱藏 test 病例已被 adapter／別名同步標為 test_locked，這裡一併排除。
標籤：labels_disease18_v6_traindev.csv 的 18 欄 0/1；空白（uncertain）為 NaN -> 該疾病在該病例上被遮罩（訓練與評估皆略過）。
排除：orient_flag != ok、快取不存在、標籤整列缺失。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fm.data.cache import cache_path

DISEASES = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema",
            "atelectasis", "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela",
            "pleural_effusion", "mosaic_attenuation_pattern", "peribronchial_thickening",
            "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
DISEASES_ZH = {"medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
               "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化",
               "hiatal_hernia": "食道裂孔疝氣", "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫",
               "atelectasis": "肺塌陷", "lung_nodule": "肺結節", "lung_opacity": "肺浸潤",
               "pulmonary_fibrotic_sequela": "肺纖維化後遺症", "pleural_effusion": "肋膜積液",
               "mosaic_attenuation_pattern": "馬賽克灌注", "peribronchial_thickening": "支氣管周圍增厚",
               "consolidation": "肺實質化", "bronchiectasis": "支氣管擴張", "interlobular_septal_thickening": "小葉間隔增厚"}
CTRATE_LABELS = "/mnt/shared/p01/Tony/CT-RATE/labels/labels_disease18_v6_traindev.csv"
ALLOWED_SPLITS = ("train", "val")


def build_ctrate_table(index_path: str, cache_root: str, labels_path: str = CTRATE_LABELS,
                       check_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(index_path)
    d = df[df.dataset == "ctrate"].copy()
    st = {"manifest_ctrate": int(len(d)), "split_counts_manifest": {k: int(v) for k, v in d.split.value_counts().items()}}
    d = d[d.split.isin(ALLOWED_SPLITS)]
    st["train_val_rows"] = int(len(d))
    st["orient_not_ok"] = int((d.orient_flag != "ok").sum())
    d = d[d.orient_flag == "ok"]
    lab = pd.read_csv(labels_path, usecols=["volume"] + DISEASES).drop_duplicates("volume")
    d = d.merge(lab, left_on="case_id", right_on="volume", how="left")
    nolab = d[DISEASES].isna().all(axis=1)
    st["no_label_row"] = int(nolab.sum())
    d = d[~nolab]
    d["path"] = [cache_path(cache_root, "ctrate", c) for c in d.case_id]
    if check_cache:
        ex = np.array([os.path.exists(p) for p in d.path])
        st["cache_missing"] = int((~ex).sum())
        d = d[ex]
    d = d.drop_duplicates("case_id")
    d = d[["uid", "case_id", "patient_id", "split", "path"] + DISEASES].reset_index(drop=True)
    for c in DISEASES:
        d[c] = d[c].astype(float)
    for sp in ALLOWED_SPLITS:
        s = d[d.split == sp]
        st[sp] = {"n": int(len(s)), "patients": int(s.patient_id.nunique()),
                  "pos": {c: int(np.nansum(s[c])) for c in DISEASES},
                  "masked": {c: int(s[c].isna().sum()) for c in DISEASES if s[c].isna().any()}}
    assert not (set(d[d.split == "train"].patient_id) & set(d[d.split == "val"].patient_id)), "patient leak"
    assert set(d.split) <= set(ALLOWED_SPLITS)
    return d, st


def audit_pretrain_pool(index_path: str, table: pd.DataFrame) -> dict:
    """table 的影像有多少進了 MAE 預訓練池（train_pool：select_pool(ssl, include_val=False)；val_pool：含 val 但不在 train）。
    回傳 {split: {n, in_train_pool, in_val_pool_only}}。val 影像出現在 train_pool 代表洩漏（MAE 無標籤接觸）。"""
    from fm.data.pool import select_pool
    df = pd.read_parquet(index_path)
    train, _ = select_pool(df, task="ssl", include_val=False)
    both, _ = select_pool(df, task="ssl", include_val=True)
    tr = set(train.uid)
    vo = set(both.uid) - tr
    out = {}
    for sp in ALLOWED_SPLITS:
        u = table.loc[table.split == sp, "uid"]
        out[sp] = {"n": int(len(u)), "in_mae_train_pool": int(u.isin(tr).sum()), "in_mae_val_pool_only": int(u.isin(vo).sum())}
    return out


def masked_auc(y: np.ndarray, s: np.ndarray) -> float:
    """單一疾病 AUC，略過 y 為 NaN 者；只剩單一類別時回 NaN。"""
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(y)
    yy = y[m].astype(int)
    if yy.min() == yy.max():
        return float("nan")
    return float(roc_auc_score(yy, s[m]))
