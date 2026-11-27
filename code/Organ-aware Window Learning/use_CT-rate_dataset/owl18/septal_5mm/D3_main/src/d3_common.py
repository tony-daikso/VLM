"""septal_5mm/D3_main 共用：路徑、薄切路徑防護（audit hook）。
純 5 mm 規則（CT-RATE）：只讀 split.csv、labels_disease18.csv、B_labels 報告衍生標籤、
以及 C_features/src/sc_common.py 已核對的純 5 mm base 分數（all5mm/heads U4_owl_probe/out5mm、U3_radar_base/out5mm、
redo5mm/atelectasis/opt6_5mm/final）。薄切／1.5 mm 衍生的一切（ft_cache、opt6 v6、owl_probe/full、radar_probe、owl18/masks、
舊 septal_thickening_analysis、deprecated、airway_emb_5mm、airway_5mm_restack、pbt_wall5）一律禁止開啟。"""
import os, sys

O = "/media/daikso/Tony/CT-rate/owl18"
D = O + "/septal_5mm/D3_main"
LABELS = D + "/labels_septal_3class.csv"

FORBID = ("/CTDATA", "/owl18/masks", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "/owl18/owl_probe", "/owl18/radar_probe", "radar_probe/", "owl_probe/full",
          "/owl18/opt6/", "opt6/v6", "out_thin", "thinhw", "_thin", "airway_emb_5mm", "airway_5mm_restack", "pbt_wall5",
          "nodule_enc", "/deprecated/", "fibrosis_analysis/work", "septal_thickening_analysis", "repro_thin", "/owl18/emb/",
          "/owl18/patches", "quant_raw.pkl", "stack_radar5_owl3", "valid_reports", "validation_",
          "/septal_5mm/D3_greyvariants", "/septal_5mm/D3_fusion")


def install_guard():
    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if isinstance(p, str):
            for f in FORBID:
                if f in p:
                    raise PermissionError(f"D3_main guard: forbidden path opened: {p}")
    sys.addaudithook(_audit)
