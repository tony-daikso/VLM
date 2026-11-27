# redo5mm（2026-11-19）

- `atelectasis/`：肺塌陷步驟 A 的肺葉定量特徵，在模擬 5 mm 上重算（`src/lobe_feats_5mm.py`）。
  - 模擬方法：ft_cache C 經 det5mm `thick_slab` 做 5 mm boxcar，再插回 1.5 mm。
  - 肺葉 mask 沿用薄切的 TotalSegmentator 結果。
  - 只用 CPU，**仍在使用**。
- `src/build_native5.py`、`src/owl5_run.py`、`src/radar5_run.py`：**已停用**。
  - 這三支是基礎層（OWL、RADAR）5 mm 萃取的草稿。
  - 和 `owl18/all5mm/`（a5_prep vol5 → U3–U6）重複，所以停用。基礎層請以 all5mm 為準。
  - 先前產生的 native5 測試快取已刪除。
