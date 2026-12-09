"""統一類別表（canonical label space）與各資料集標籤映射。

設計重點
- 類別是一棵「節點樹」：葉節點是 softmax 的互斥輸出類（外加 0=背景）；內部節點是葉的聯集
  （如 liver = liver_parenchyma + liver_tumor，lung_left = 各肺葉）。
- 每個節點有 tier：1=核心（預設訓練），2=精細（肝段、胰頭體尾、肝/椎體變異…）。`max_tier=1` 時 tier-2 節點被收合：
  其父節點成為葉；映射到 tier-2 節點的原生標籤在該 tier 下「被丟棄」（視為未標註，由 marginal loss 吸收，不會被誤當背景或父類）。
- 資料集映射：原生標籤（整數值）-> 一組節點（聯集）。同一資料集內各原生標籤的葉集合必須互不相交。
- `host` 機制：病灶/嵌入結構（liver_tumor、hepatic_vessel、lung_nodule…）宣告宿主器官。資料集若標了宿主器官但沒標該病灶
  （`lesion_organs` 不含宿主），且某群組涵蓋『整個宿主器官的非病灶部分』（如 TS/AMOS 的 liver、胰臟），該群組才吸收這些葉；
  單側腎、單一肺葉等局部群組不吸收（否則共享葉會讓網路免於分辨左右）。因此同一資料集的群組彼此互斥（測試強制）。
- 規則（單元測試強制）：不出現未知節點；同資料集群組直接葉集互斥；授權/驗證集政策見 `DATASETS[*]['policy']`。

本檔是單一事實來源；`scripts/m3_build_label_map.py` 產生 `configs/label_map/*.json`（機器可讀，與本檔一致由測試檢查）。
標 `verified: false` 的名稱來自 adapter／文件／記憶，尚未對照 taipei1 實際檔案（待 ssh 可用時以
`scripts/m3_dump_native_labels.py` 核對）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "configs", "label_map")


# ============================================================ 節點樹 ====
@dataclass
class Node:
    name: str
    parent: str | None
    tier: int = 1
    cat: str = "organ"
    host: str | None = None      # 病灶／嵌入結構的宿主器官節點


def _build_nodes() -> list[Node]:
    N: list[Node] = []

    def add(name, parent=None, tier=1, cat="organ", host=None):
        N.append(Node(name, parent, tier, cat, host))

    def lr(base, parent=None, tier=1, cat="organ", host=None):
        add(f"{base}_left", parent, tier, cat, host)
        add(f"{base}_right", parent, tier, cat, host)

    # --- 實質／腹部器官
    add("spleen"); add("gallbladder"); add("stomach"); add("esophagus"); add("trachea"); add("thyroid_gland")
    add("small_bowel"); add("duodenum"); add("urinary_bladder"); add("prostate_uterus"); add("common_bile_duct")
    add("colorectum"); add("colon", "colorectum"); add("rectum", "colorectum")
    add("kidney")
    lr("kidney", "kidney")
    add("kidney_tumor", "kidney", cat="lesion", host="kidney"); add("kidney_cyst", "kidney", cat="lesion", host="kidney")
    lr("kidney_cyst", "kidney_cyst", cat="lesion", host="kidney")
    add("adrenal_gland"); lr("adrenal_gland", "adrenal_gland")
    add("liver")
    add("liver_parenchyma", "liver")
    for i in range(1, 9):
        add(f"liver_segment_{i}", "liver_parenchyma", tier=2)
    add("liver_tumor", "liver", cat="lesion", host="liver")
    add("pancreas")
    add("pancreas_parenchyma", "pancreas")
    for p in ("head", "body", "tail"):
        add(f"pancreas_{p}", "pancreas_parenchyma", tier=2)
    add("pancreas_tumor", "pancreas", cat="lesion", host="pancreas")
    # --- 胸部
    add("lung"); add("lung_left", "lung"); add("lung_right", "lung")
    add("lung_upper_lobe_left", "lung_left"); add("lung_lower_lobe_left", "lung_left")
    add("lung_upper_lobe_right", "lung_right"); add("lung_middle_lobe_right", "lung_right")
    add("lung_lower_lobe_right", "lung_right")
    add("lung_nodule", None, cat="lesion", host="lung")
    add("lung_tumor", None, cat="lesion", host="lung")
    add("colon_tumor", None, cat="lesion", host="colon")
    add("heart")
    for c in ("heart_myocardium", "heart_atrium_left", "heart_ventricle_left", "heart_atrium_right",
              "heart_ventricle_right"):
        add(c, "heart", tier=2)
    # --- 血管
    for v in ("aorta", "inferior_vena_cava", "superior_vena_cava", "portal_vein_and_splenic_vein",
              "pulmonary_vein", "pulmonary_artery", "brachiocephalic_trunk", "celiac_trunk", "superior_mesenteric_artery", "atrial_appendage_left"):
        add(v, cat="vessel")
    add("hepatic_vessel", None, cat="vessel", host="liver")
    for v in ("subclavian_artery", "common_carotid_artery", "brachiocephalic_vein", "iliac_artery", "iliac_vena"):
        add(v, cat="vessel"); lr(v, v, cat="vessel")
    # --- 骨骼
    add("vertebrae", None, cat="bone")
    for seg, labs in (("cervical", [f"C{i}" for i in range(1, 8)]), ("thoracic", [f"T{i}" for i in range(1, 13)]),
                      ("lumbar", [f"L{i}" for i in range(1, 6)])):
        add(f"vertebrae_{seg}", "vertebrae", cat="bone")
        for l in labs:
            add(f"vertebra_{l}", f"vertebrae_{seg}", cat="bone")
    add("sacrum_complex", "vertebrae", cat="bone")
    add("vertebra_S1", "sacrum_complex", cat="bone"); add("sacrum", "sacrum_complex", cat="bone")
    add("vertebra_L6", "vertebrae", tier=2, cat="bone"); add("vertebra_T13", "vertebrae", tier=2, cat="bone")
    add("coccyx", "vertebrae", tier=2, cat="bone")
    add("rib", None, cat="bone")
    for s in ("left", "right"):
        add(f"rib_{s}", "rib", cat="bone")
        for i in range(1, 13):
            add(f"rib_{s}_{i}", f"rib_{s}", cat="bone")
    add("rib_fracture", None, cat="lesion", host="rib")
    add("sternum", cat="bone"); add("costal_cartilages", cat="bone"); add("skull", cat="bone")
    for b in ("humerus", "scapula", "clavicula", "femur", "hip"):
        lr(b, None, cat="bone")
    # --- 中樞神經、肌肉
    add("brain", cat="cns"); add("spinal_cord", cat="cns"); add("face", cat="cns")
    for m in ("gluteus_maximus", "gluteus_medius", "gluteus_minimus", "autochthon", "iliopsoas"):
        lr(m, None, cat="muscle")
    # --- 通用病灶
    add("lesion_unspecified", None, cat="lesion")
    for nm, host in (("adrenal", "adrenal_gland"), ("bladder", "urinary_bladder"), ("duodenum", "duodenum"),
                     ("esophagus", "esophagus"), ("gallbladder", "gallbladder"), ("prostate", "prostate_uterus"),
                     ("uterus", "prostate_uterus"), ("spleen", "spleen"), ("stomach", "stomach")):
        add(f"{nm}_lesion", None, cat="lesion", host=host)
    return N


NODES: list[Node] = _build_nodes()
LESION_ANY = "lesion_any"   # 虛擬節點：所有 cat=lesion 的葉聯集（二元腫瘤標註用）


class LabelSpace:
    def __init__(self, nodes: list[Node] | None = None, max_tier: int = 1):
        self.nodes = {n.name: n for n in (nodes or NODES)}
        assert len(self.nodes) == len(nodes or NODES), "節點名稱重複"
        self.order = [n.name for n in (nodes or NODES)]
        self.children: dict[str, list[str]] = {k: [] for k in self.nodes}
        for n in self.nodes.values():
            if n.parent is not None:
                assert n.parent in self.nodes, f"{n.name} 的父節點 {n.parent} 不存在"
                self.children[n.parent].append(n.name)
        for n in self.nodes.values():
            if n.host is not None:
                assert n.host in self.nodes, f"{n.name} 的 host {n.host} 不存在"
        self.max_tier = max_tier
        self.leaf_names = [k for k in self.order if self.nodes[k].tier <= max_tier and self.is_leaf(k)]
        self.leaf_index = {k: i + 1 for i, k in enumerate(self.leaf_names)}   # 0 = 背景
        self.n_classes = len(self.leaf_names) + 1

    def is_leaf(self, name: str) -> bool:
        return not any(self.nodes[c].tier <= self.max_tier for c in self.children[name])

    def leaves(self, name: str) -> list[str] | None:
        """節點下的 active 葉；節點 tier 超過 max_tier（被收合）回傳 None。"""
        if name == LESION_ANY:
            return [k for k in self.leaf_names if self.nodes[k].cat == "lesion"]
        n = self.nodes[name]
        if n.tier > self.max_tier:
            return None
        if self.is_leaf(name):
            return [name]
        out: list[str] = []
        for c in self.children[name]:
            if self.nodes[c].tier <= self.max_tier:
                out += self.leaves(c)
        return out

    def ancestors(self, name: str) -> list[str]:
        out = []
        p = self.nodes[name].parent
        while p:
            out.append(p); p = self.nodes[p].parent
        return out

    def to_dict(self) -> dict:
        return {"max_tier_default": 1, "n_nodes": len(self.nodes),
                "n_leaves_tier1": len(LabelSpace(NODES, 1).leaf_names),
                "n_leaves_tier2": len(LabelSpace(NODES, 2).leaf_names),
                "nodes": [{"name": n.name, "parent": n.parent, "tier": n.tier, "cat": n.cat,
                           **({"host": n.host} if n.host else {})} for n in map(self.nodes.get, self.order)],
                "leaf_order_tier1": LabelSpace(NODES, 1).leaf_names,
                "leaf_order_tier2": LabelSpace(NODES, 2).leaf_names}


# ====================================================== 資料集映射 ====
def _ts_names(version: int) -> list[str]:
    n = ["spleen", "kidney_right", "kidney_left", "gallbladder", "liver", "stomach", "pancreas", "adrenal_gland_right",
         "adrenal_gland_left", "lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
         "lung_middle_lobe_right", "lung_lower_lobe_right", "esophagus", "trachea"]
    if version == 2:
        n += ["thyroid_gland"]
    n += ["small_bowel", "duodenum", "colon", "urinary_bladder"]
    if version == 2:
        n += ["prostate", "kidney_cyst_left", "kidney_cyst_right", "sacrum", "vertebrae_S1"]
    n += [f"vertebrae_{x}" for x in [f"L{i}" for i in range(5, 0, -1)] + [f"T{i}" for i in range(12, 0, -1)]
          + [f"C{i}" for i in range(7, 0, -1)]]
    if version == 2:
        n += ["heart", "aorta", "pulmonary_vein", "brachiocephalic_trunk", "subclavian_artery_right",
              "subclavian_artery_left", "common_carotid_artery_right", "common_carotid_artery_left",
              "brachiocephalic_vein_left", "brachiocephalic_vein_right", "atrial_appendage_left",
              "superior_vena_cava", "inferior_vena_cava", "portal_vein_and_splenic_vein", "iliac_artery_left",
              "iliac_artery_right", "iliac_vena_left", "iliac_vena_right"]
    else:
        n += ["aorta", "inferior_vena_cava", "portal_vein_and_splenic_vein", "heart_myocardium", "heart_atrium_left",
              "heart_ventricle_left", "heart_atrium_right", "heart_ventricle_right", "pulmonary_artery", "brain",
              "iliac_artery_left", "iliac_artery_right", "iliac_vena_left", "iliac_vena_right"]
    n += ["humerus_left", "humerus_right", "scapula_left", "scapula_right", "clavicula_left", "clavicula_right",
          "femur_left", "femur_right", "hip_left", "hip_right"]
    if version == 2:
        n += ["spinal_cord"]
    else:
        n += ["sacrum", "face"]
    n += ["gluteus_maximus_left", "gluteus_maximus_right", "gluteus_medius_left", "gluteus_medius_right",
          "gluteus_minimus_left", "gluteus_minimus_right", "autochthon_left", "autochthon_right",
          "iliopsoas_left", "iliopsoas_right"]
    if version == 2:
        n += ["brain", "skull"]
    n += [f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)]
    if version == 2:
        n += ["sternum", "costal_cartilages"]
    return n


# TS 類名 -> 節點清單（多數同名；例外在此）。TS 的 kidney/liver 類含病灶（吸收由 host 機制處理）。
_TS_NODE_OVERRIDE = {
    "colon": ["colorectum"],                      # TS colon 含直腸（無獨立 rectum 類）
    "liver": ["liver"],                           # 含腫瘤、肝內血管
    "kidney_right": ["kidney_right"], "kidney_left": ["kidney_left"],
    "pancreas": ["pancreas"],
    "prostate": ["prostate_uterus"],
    "heart": ["heart"],
    "sacrum": ["sacrum"],
}


def _ts_node(cls: str) -> list[str]:
    if cls in _TS_NODE_OVERRIDE:
        return _TS_NODE_OVERRIDE[cls]
    if cls.startswith("vertebrae_"):
        return ["vertebra_" + cls.split("_", 1)[1]]
    return [cls]


def _ts_dataset(version: int, note: str) -> dict:
    names = _ts_names(version)
    assert len(names) == (117 if version == 2 else 104), (version, len(names))
    return {
        "labels": [{"id": i, "name": n, "nodes": _ts_node(n)} for i, n in enumerate(names, 1)],
        "id_scheme": "class_index_in_listed_order(per-class nii.gz composed)",
        "verified": True,   # 2026-12-09 對 taipei1 zip 內 segmentations/*.nii.gz 檔名核對一致（v1 104、v2 117）
        "notes": note,
    }


def _simple(names_nodes, **extra):
    return {"labels": [{"id": i, "name": n, "nodes": nodes} for i, (n, nodes) in enumerate(names_nodes, 1)], **extra}


# AbdomenAtlas 3.0 Mini：每例 44 個 per-class binary nii.gz（2026-12-09 於 taipei1 實檔列出；數值為 float，需 >0.5；
# axcodes 混合 IPL/RAS，需以 affine 重排）。名稱 -> 節點；None = 不映射（語意不明）。
_AA = [
    ("adrenal_gland_left", ["adrenal_gland_left"]), ("adrenal_gland_right", ["adrenal_gland_right"]), ("aorta", ["aorta"]),
    ("bladder", ["urinary_bladder"]), ("celiac_aa", None), ("celiac_trunk", ["celiac_trunk"]), ("colon", ["colon"]),
    ("common_bile_duct", ["common_bile_duct"]), ("duodenum", ["duodenum"]), ("esophagus", ["esophagus"]),
    ("femur_left", ["femur_left"]), ("femur_right", ["femur_right"]), ("gall_bladder", ["gallbladder"]),
    ("hepatic_vessel", ["hepatic_vessel"]), ("intestine", None), ("kidney_left", ["kidney_left"]),
    ("kidney_lesion", ["kidney_tumor", "kidney_cyst"]), ("kidney_right", ["kidney_right"]), ("liver", ["liver_parenchyma"]),
    ("liver_lesion", ["liver_tumor"]),
] + [(f"liver_segment_{i}", [f"liver_segment_{i}"]) for i in range(1, 9)] + [
    ("lung_left", ["lung_left"]), ("lung_right", ["lung_right"]), ("pancreas", ["pancreas_parenchyma"]),
    ("pancreas_body", ["pancreas_body"]), ("pancreas_head", ["pancreas_head"]), ("pancreas_tail", ["pancreas_tail"]),
    ("pancreatic_lesion", ["pancreas_tumor"]), ("portal_vein_and_splenic_vein", ["portal_vein_and_splenic_vein"]),
    ("postcava", ["inferior_vena_cava"]), ("prostate", ["prostate_uterus"]), ("rectum", ["rectum"]), ("spleen", ["spleen"]),
    ("stomach", ["stomach"]), ("superior_mesenteric_artery", ["superior_mesenteric_artery"]), ("veins", None),
]


def _aa_dataset() -> dict:
    labs = [{"id": i, "name": n, "nodes": nodes or []} for i, (n, nodes) in enumerate(_AA, 1)]
    labs = [l for l in labs if l["nodes"]]
    return {
        "labels": labs, "id_scheme": "per_class_nii.gz(binary,overlapping)->compose_binary_masks（名稱順序給 id）", "verified": True,
        "lesion_organs": ["liver", "kidney", "pancreas"], "provenance": "mixed",
        "compose_priority": ["liver", "pancreas", "kidney_left", "kidney_right", "lung_left", "lung_right", "liver_lesion",
                             "kidney_lesion", "pancreatic_lesion"],
        "compose_skip_tier1": [f"liver_segment_{i}" for i in range(1, 9)] + ["pancreas_head", "pancreas_body", "pancreas_tail"],
        "unmapped_native": ["celiac_aa（語意不明）", "intestine（小腸？範圍不明）", "veins（泛稱）"],
        "policy": {"train": True, "eval": True, "weight": 0.7, "note": "AI 預測+人工修正；內含 AMOS 等來源影像，需排除 AMOS val 重複；肝段/胰部位為 tier 2，tier-1 合成時不可覆蓋 liver/pancreas"},
        "notes": "名稱由實檔列出（2 例 × 44 檔）；tumor/lesion 為病灶合併類（kidney_lesion 含腫瘤與囊腫）"}


def _cads_dataset() -> dict:
    from fm.seg.cads_labelmap import CADS_PARTS
    simple = {
        "Spleen": "spleen", "Kidney R": "kidney_right", "Kidney L": "kidney_left", "Gallbladder": "gallbladder", "Liver": "liver",
        "Stomach": "stomach", "Aorta": "aorta", "Inferior vena cava": "inferior_vena_cava",
        "Portal vein and splenic vein": "portal_vein_and_splenic_vein", "Pancreas": "pancreas",
        "Adrenal gland R": "adrenal_gland_right", "Adrenal gland L": "adrenal_gland_left",
        "Upper lobe of lung L": "lung_upper_lobe_left", "Lower lobe of lung L": "lung_lower_lobe_left",
        "Upper lobe of lung R": "lung_upper_lobe_right", "Middle lobe of lung R": "lung_middle_lobe_right",
        "Lower lobe of lung R": "lung_lower_lobe_right", "Esophagus": "esophagus", "Trachea": "trachea",
        "Myocardium": "heart_myocardium", "Heart atrium L": "heart_atrium_left", "Heart ventricle L": "heart_ventricle_left",
        "Heart atrium R": "heart_atrium_right", "Heart ventricle R": "heart_ventricle_right", "Pulmonary artery": "pulmonary_artery",
        "Brain": "brain", "Common iliac artery L": "iliac_artery_left", "Common iliac artery R": "iliac_artery_right",
        "Common iliac vein L": "iliac_vena_left", "Common iliac vein R": "iliac_vena_right", "Small intestine": "small_bowel",
        "Duodenum": "duodenum", "Colon": "colon", "Urinary bladder": "urinary_bladder", "Face": "face",
        "Humerus L": "humerus_left", "Humerus R": "humerus_right", "Scapula L": "scapula_left", "Scapula R": "scapula_right",
        "Clavicle L": "clavicula_left", "Clavicle R": "clavicula_right", "Femur L": "femur_left", "Femur R": "femur_right",
        "Hip L": "hip_left", "Hip R": "hip_right", "Sacrum": "sacrum_complex",
        "Gluteus maximus muscle L": "gluteus_maximus_left", "Gluteus maximus muscle R": "gluteus_maximus_right",
        "Gluteus medius muscle L": "gluteus_medius_left", "Gluteus medius muscle R": "gluteus_medius_right",
        "Gluteus minimus muscle L": "gluteus_minimus_left", "Gluteus minimus muscle R": "gluteus_minimus_right",
        "Deep muscle of back L": "autochthon_left", "Deep muscle of back R": "autochthon_right",
        "Iliopsoas muscle L": "iliopsoas_left", "Iliopsoas muscle R": "iliopsoas_right",
        "Heart": "heart", "Rectum": "rectum", "Prostate": "prostate_uterus", "Sternum": "sternum", "Thyroid": "thyroid_gland",
        "Spinal cord": "spinal_cord",
    }
    labs, unmapped = [], []
    for part, tab in CADS_PARTS.items():
        for idx, name in tab.items():
            nid = (part - 550) * 100 + idx
            node = simple.get(name)
            if node is None and name.startswith("Vertebra "):
                node = "vertebra_" + name.split()[1]
            if node is None and name.startswith("Rib-"):
                num, side = name[4:].split()
                node = f"rib_{'left' if side == 'L' else 'right'}_{num}"
            if node is None:
                unmapped.append(f"{part}:{idx}:{name}"); continue
            labs.append({"id": nid, "name": f"{part}:{name}", "nodes": [node]})
    return {"labels": labs, "id_scheme": "(part-550)*100+index（9 個 part 檔合成單一體積）", "verified": True,
            "lesion_organs": [], "provenance": "pseudo",
            "unmapped_native_count": len(unmapped), "unmapped_native": unmapped,
            "policy": {"train": True, "eval": False, "weight": 0.3,
                       "note": "偽標註（模型+self-training）；頭頸/組織結構類（557/558/559 大部分、Sigmoid colon、Psoas、Carotid）不映射"},
            "notes": "labelmap 取自 CADS_meta/labelmap_cads.md；Sacrum 映射到 sacrum_complex（是否含 S1 不明）"}



def _merlinplus_organs() -> dict:
    d = _aa_dataset()
    d["provenance"] = "pseudo"
    d["policy"] = {"train": True, "eval": False, "weight": 0.3,
                   "note": "Merlin Plus 器官偽標註（CC BY-NC-ND）；與 AbdomenAtlas 同名類別（實檔列出 2 例）；mask 為 LAI，必須以 affine 重排並用 verify_alignment 驗證；235 個 test_locked 腫瘤對應 CT 不可用"}
    d["unmapped_native"] = d["unmapped_native"] + ["cbd_stent", "pancreatic_duct", "renal_vein_left", "renal_vein_right"]
    d["notes"] = "名稱取自 MerlinPlus_part001 前 130 個 member；AbdomenAtlas 型 per-class binary；只列出的名稱被映射，其餘 member（後半未列出）待補"
    return d


def _pants() -> dict:
    keep = {"adrenal_gland_left", "adrenal_gland_right", "aorta", "bladder", "colon", "common_bile_duct", "duodenum", "femur_left",
            "femur_right", "gall_bladder", "kidney_left", "kidney_right", "liver", "lung_left", "lung_right", "pancreas",
            "pancreas_body", "pancreas_head", "pancreas_tail", "pancreatic_lesion", "postcava", "prostate", "spleen", "stomach",
            "superior_mesenteric_artery"}
    d = _aa_dataset()
    labs = [l for l in d["labels"] if l["name"] in keep]
    n = len(labs)
    labs.append({"id": n + 1, "name": "celiac_artery", "nodes": ["celiac_trunk"]})
    d["labels"] = labs
    d["compose_priority"] = [x for x in d["compose_priority"] if x in keep]
    d["compose_skip_tier1"] = ["pancreas_head", "pancreas_body", "pancreas_tail"]
    d["unmapped_native"] = ["pancreatic_duct", "veins", "（kidney/liver lesion 檔名尚未在實檔確認）"]
    d["lesion_organs"] = ["pancreas"]
    d["policy"] = {"train": True, "eval": False, "weight": 0.7, "note": "PanTS CC BY-NC-ND；early-access 僅 taipei1 內部使用，不得轉傳"}
    d["notes"] = "per-class 檔名由實檔（PanTSMini_Label tar 前 2 例）列出；另有 combined_labels.nii.gz（id 與檔名順序不完全對應，不採用）；axcodes 混合 IPL/LPS"
    return d


def _cancerverse() -> dict:
    names = [("adrenal_gland_lesion", ["adrenal_lesion"]), ("bladder_lesion", ["bladder_lesion"]), ("colon_lesion", ["colon_tumor"]),
             ("duodenum_lesion", ["duodenum_lesion"]), ("esophagus_lesion", ["esophagus_lesion"]),
             ("gallbladder_lesion", ["gallbladder_lesion"]), ("kidney_lesion", ["kidney_tumor", "kidney_cyst"]),
             ("liver_lesion", ["liver_tumor"]), ("pancreatic_lesion", ["pancreas_tumor"]), ("prostate_lesion", ["prostate_lesion"]),
             ("spleen_lesion", ["spleen_lesion"]), ("stomach_lesion", ["stomach_lesion"]), ("uterus_lesion", ["uterus_lesion"])]
    return _simple(names, id_scheme="per_lesion_file(0/1)->compose in listed order", verified=True,
                   lesion_organs=["adrenal_gland", "urinary_bladder", "colon", "duodenum", "esophagus", "gallbladder", "kidney",
                                  "liver", "pancreas", "prostate_uterus", "spleen", "stomach"],
                   provenance="human", compose_priority=[n for n, _ in names],
                   policy={"train": True, "eval": True, "weight": 1.0, "bg_weight": 0.5,
                           "note": "CC BY-NC-ND；只標腫瘤（無器官），其餘器官由別的資料集供給；至少 618 例軸向置換（影像與標註同步，走 affine）"},
                   notes="13 個 *_lesion.nii.gz，實檔列出；多數為全 0 空檔（該例無此病灶），LAI 軸向")


def _build_datasets() -> dict:
    D: dict = {}
    D["totalsegmentator_v2"] = {**_ts_dataset(2, "Zenodo 10047292；117 類；1.5 mm 重採樣；mixed（nnU-Net 迭代+人工審修）"),
                                "lesion_organs": [], "provenance": "mixed",
                                "policy": {"train": True, "eval": True, "weight": 1.0, "note": "官方 split；與 v1 大幅重疊，去重由 dedup 處理"}}
    D["totalsegmentator_v1"] = {**_ts_dataset(1, "Zenodo 6802614；104 類；與 v2 影像重疊，名稱以 v1 版本為準"),
                                "lesion_organs": [], "provenance": "mixed",
                                "policy": {"train": True, "eval": True, "weight": 0.5, "note": "與 v2 重疊；權重減半避免重複"}}
    D["amos22"] = _simple(
        [("spleen", ["spleen"]), ("right kidney", ["kidney_right"]), ("left kidney", ["kidney_left"]),
         ("gallbladder", ["gallbladder"]), ("esophagus", ["esophagus"]), ("liver", ["liver"]), ("stomach", ["stomach"]),
         ("aorta", ["aorta"]), ("postcava", ["inferior_vena_cava"]), ("pancreas", ["pancreas"]),
         ("right adrenal gland", ["adrenal_gland_right"]), ("left adrenal gland", ["adrenal_gland_left"]),
         ("duodenum", ["duodenum"]), ("bladder", ["urinary_bladder"]), ("prostate/uterus", ["prostate_uterus"])],
        id_scheme="native_int(1..15)", verified=True, lesion_organs=[], provenance="human",
        policy={"train": True, "eval": True, "weight": 1.0, "heldout_splits": ["val"],
                "note": "下游驗證集（AMOS22 val 100 例）必須排除於所有訓練；也要排除在 AbdomenAtlas／CADS／FLARE 中同名的 val 影像（以 dup_of_heldout 與 uid 對照）"},
        notes="AMOS 的肝/胰/腎標註含病灶（無獨立病灶類）；Ts 標註不公開")
    D["msd_task03_liver"] = _simple([("liver", ["liver_parenchyma"]), ("tumor", ["liver_tumor"])],
                                    id_scheme="native_int", verified=True, lesion_organs=["liver"], provenance="human",
                                    policy={"train": True, "eval": True, "weight": 1.0}, notes="liver 不含腫瘤；Task03 即 LiTS 訓練集")
    D["msd_task06_lung"] = _simple([("lung_tumor", ["lung_tumor"])], id_scheme="native_int", verified=True,
                                   lesion_organs=["lung"], provenance="human", policy={"train": True, "eval": True, "weight": 1.0})
    D["msd_task07_pancreas"] = _simple([("pancreas", ["pancreas_parenchyma"]), ("tumor", ["pancreas_tumor"])],
                                       id_scheme="native_int", verified=True, lesion_organs=["pancreas"], provenance="human",
                                       policy={"train": True, "eval": True, "weight": 1.0}, notes="tumor 含囊性病灶（PDAC 與 cyst 不分）")
    D["msd_task08_hepatic_vessel"] = _simple([("hepatic_vessel", ["hepatic_vessel"]), ("tumor", ["liver_tumor"])],
                                             id_scheme="native_int", verified=True, lesion_organs=["liver"], provenance="mixed",
                                             policy={"train": True, "eval": True, "weight": 1.0},
                                             notes="tumor 為肝內腫塊（含轉移），與 Task03 的 liver_tumor 語意近似但不同；肝實質未標")
    D["msd_task09_spleen"] = _simple([("spleen", ["spleen"])], id_scheme="native_int", verified=True, lesion_organs=[],
                                     provenance="mixed", policy={"train": True, "eval": True, "weight": 1.0})
    D["msd_task10_colon"] = _simple([("colon_cancer_primaries", ["colon_tumor"])], id_scheme="native_int", verified=True,
                                    lesion_organs=["colon"], provenance="human", policy={"train": True, "eval": True, "weight": 1.0})
    D["kits"] = _simple([("kidney", ["kidney_left", "kidney_right"]), ("tumor", ["kidney_tumor"]), ("cyst", ["kidney_cyst"])],
                        id_scheme="native_int(1..3)", verified=True, lesion_organs=["kidney"], provenance="human",
                        policy={"train": True, "eval": True, "weight": 1.0, "note": "KiTS19/21/23 共用 case id；axcodes IPL（z 在 axis 0）"},
                        notes="kidney 不含腫瘤/囊腫且不分左右；KiTS19 無 cyst 值")
    csp = [(f"vertebra_{x}", [f"vertebra_{x}"]) for x in
           [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]]
    csp.append(("vertebra_25(L6?)", ["vertebra_L6"]))
    D["ctspine1k"] = _simple(csp, id_scheme="native_int(1..25)", verified=True, lesion_organs=[], provenance="mixed",
                             policy={"train": True, "eval": True, "weight": 1.0},
                             notes="實檔抽樣 41 例：各子集出現 id 1–25（COLONOG/MSD-T10 有 25）；1=C1…24=L5，25 推測為 L6（tier 2），未核實")
    verse = [(f"vertebra_{x}", [f"vertebra_{x}"]) for x in
             [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]]
    verse += [("vertebra_L6", ["vertebra_L6"]), ("sacrum_complex(S1+sacrum)", ["sacrum_complex"]),
              ("coccyx", ["coccyx"]), ("vertebra_T13", ["vertebra_T13"])]
    D["verse"] = _simple(verse, id_scheme="native_int(1..28)", verified=True, lesion_organs=[], provenance="mixed",
                         policy={"train": True, "eval": True, "weight": 1.0},
                         notes="26=sacrum 是否含 S1 與 TS 定義不同 -> 映射到 sacrum_complex（兩者聯集）；有矢狀向體積，z 以 axcodes")
    D["ribfrac"] = _simple([("rib_fracture(instance>0)", ["rib_fracture"])], id_scheme="instance_ids->binary(>0)", verified=True,
                           lesion_organs=["rib"], provenance="human", policy={"train": True, "eval": True, "weight": 1.0},
                           notes="mask 值為實例 id（type 在 csv）；-1 ignore 在 csv 不在 mask")
    D["chaos_ct"] = _simple([("liver", ["liver"])], id_scheme="png_sequence(255->1)", verified=False, lesion_organs=[],
                            provenance="human", policy={"train": True, "eval": True, "weight": 1.0}, notes="2D png 序列，需自行堆疊；40 例")
    D["flare22_task2"] = _simple(
        [("liver", ["liver"]), ("right kidney", ["kidney_right"]), ("spleen", ["spleen"]), ("pancreas", ["pancreas"]),
         ("aorta", ["aorta"]), ("IVC", ["inferior_vena_cava"]), ("right adrenal", ["adrenal_gland_right"]),
         ("left adrenal", ["adrenal_gland_left"]), ("gallbladder", ["gallbladder"]), ("esophagus", ["esophagus"]),
         ("stomach", ["stomach"]), ("duodenum", ["duodenum"]), ("left kidney", ["kidney_left"])],
        id_scheme="native_int(1..13)", verified=True, lesion_organs=[], provenance="pseudo",
        policy={"train": True, "eval": False, "weight": 0.5, "note": "Task2 2,000 偽標註；人工標註僅 50 例"})
    D["pancancer_lesion"] = _simple([("lesion(foreground)", [LESION_ANY])], id_scheme="binary", verified=True,
                                    lesion_organs=["kidney", "liver", "pancreas", "lung", "colon"], provenance="human",
                                    policy={"train": True, "eval": False, "weight": 1.0, "bg_weight": 0.3,
                                            "heldout_splits": ["val", "test"],
                                            "note": "公開 Validation-Public-* 不得訓練；各子集授權不同（NC/ND），逐子集 license_flags 過濾；僅標主要病灶，bg_weight 降低避免把未標病灶當背景"},
                                    notes="二元病灶 -> lesion_any（所有病灶葉聯集）")
    D["flare_task4_pubann"] = {"labels": [], "id_scheme": "n/a", "verified": True, "lesion_organs": [], "provenance": "unknown",
                               "policy": {"train": False, "eval": False, "weight": 0.0,
                                          "note": "Task4-CT-FM 禁止以公開標註訓練（只能用 raw images 做 SSL）"},
                               "notes": "僅登記；loader 會拒絕"}
    D["luna16_lungmask"] = _simple([("left_lung", ["lung_left"]), ("right_lung", ["lung_right"]), ("trachea", ["trachea"])],
                                   id_scheme="native_int(3,4,5)->idx", verified=True, lesion_organs=[], provenance="pseudo",
                                   policy={"train": True, "eval": False, "weight": 0.5},
                                   notes="seg-lungs-LUNA16 實檔值域 0/3/4/5（mhd，zraw 壓縮）；3=左肺 4=右肺 5=氣管 的對應未核實，需以 lr_check 驗證；結節只有點座標，不可作 mask")
    # ---------- 已登記但類別名稱尚未取得（pending_names：loader 預設拒絕）
    pend = lambda note, prov, **pol: {"labels": [], "id_scheme": "pending", "verified": False, "status": "pending_names",
                                      "lesion_organs": [], "provenance": prov, "policy": {"train": True, "eval": False, "weight": 0.5, **pol},
                                      "notes": note}
    D["abdomenatlas3"] = _aa_dataset()
    D["cads"] = _cads_dataset()
    D["merlinplus_organs44"] = _merlinplus_organs()
    D["merlinplus_tumor"] = pend("Merlin Plus 腫瘤 mask 1,199 個（886 例）*_lesion.nii.gz；235 個 test_locked 對應 CT 不可用；CC BY-NC-ND", "unknown", weight=0.7, test_locked_excluded=True)
    D["cancerverse"] = _cancerverse()
    D["pants"] = _pants()
    D["radgenome"] = pend("197 區域 mask 對 CT-RATE 薄切格點；header 為占位值（1x1x1、單位矩陣）；偽標註", "pseudo", weight=0.3)
    D["ctrate_rexg"] = pend("ReXGroundingCT 人工 finding mask（F,H,W,D 多通道，F 對應 finding 文字）；需翻 X、Y；面內 2x2 binning 與 z 合併；隱藏 test 401 筆 test_locked", "human", weight=1.0)
    D["han_seg"] = pend("頭頸 OAR（最多 30 個；CC BY-ND 待核）；不在腹/胸 canonical 範圍，先登記", "human", weight=1.0)
    D["lndb"] = pend("結節 mask／質心（1–3 位醫師）；需轉為統一 lung_nodule mask", "human", weight=1.0)
    D["uls23"] = pend("通用病灶 VOI（全標＋弱標）；二元病灶 -> lesion_any，且僅 VOI 內有效", "mixed", weight=0.5)
    D["seg_cq500"] = pend("顱內出血 3D mask；canonical 尚無頭部類別，先登記", "human", weight=1.0)
    return D


DATASETS: dict = _build_datasets()


# ====================================================== 解析 ====
@dataclass
class GroupSpec:
    """某資料集在某個 LabelSpace 下的訓練目標：原生 id -> 群組索引；群組 -> 葉的成員矩陣。"""
    dataset: str
    group_names: list[str]            # 長度 K+1，[0]="background+uncovered"
    lut: np.ndarray                   # int16，原生 id -> 群組 index（未映射/丟棄 -> 0）
    G: np.ndarray                     # float32 [K+1, n_classes]，G[g, c]=1 若葉 c 屬群組 g（col 0=背景）
    weight: float = 1.0
    bg_weight: float = 1.0
    dropped: list[str] = field(default_factory=list)   # 因 tier 收合被丟棄的原生標籤名稱

    @property
    def K(self) -> int:
        return len(self.group_names) - 1


def resolve_dataset(name: str, space: LabelSpace | None = None, datasets: dict | None = None,
                    allow_pending: bool = False, ignore_policy: bool = False) -> GroupSpec:
    space = space or LabelSpace(NODES, 1)
    ds = (datasets or DATASETS)[name]
    if not ignore_policy and not ds["policy"].get("train", False):
        raise PermissionError(f"{name}: 政策禁止訓練（{ds['policy'].get('note', '')}）")
    if ds.get("status") == "pending_names" and not allow_pending:
        raise ValueError(f"{name}: 類別名稱尚未取得（pending_names）")
    C = space.n_classes
    names, rows, direct_all, dropped = ["background+uncovered"], [], set(), []
    lut_max = max([l["id"] for l in ds["labels"]] + [0])
    lut = np.zeros(lut_max + 1, np.int16)
    covered = np.zeros(C, bool)
    lesion_orgs = set(ds.get("lesion_organs", []))
    # 先解析各標籤的葉集合；父子同時標註（如 AbdomenAtlas 的 liver 與 liver_segment_k，tier 2）時，
    # 依「細者優先」（與 compose_binary_masks 的覆蓋一致）把父標籤的葉減去子標籤的葉；部分重疊（非包含關係）則報錯。
    parsed = []
    for lab in ds["labels"]:
        leaf_sets = [space.leaves(n) for n in lab["nodes"]]
        if any(s is None for s in leaf_sets):
            dropped.append(lab["name"]); continue
        parsed.append((lab, {k for s in leaf_sets for k in s}))
    claimed: list[set] = []
    final: dict[int, set] = {}
    for i, (lab, direct) in sorted(enumerate(parsed), key=lambda t: len(t[1][1])):
        for e in claimed:
            if e & direct and not e <= direct:
                raise ValueError(f"{name}: 標籤 {lab['name']} 與其他標籤的葉部分重疊：{sorted(e & direct)}")
        rest = direct - set().union(*claimed) if claimed else set(direct)
        claimed.append(direct)
        final[i] = rest
    directs = []
    for i, (lab, direct) in enumerate(parsed):
        if not final[i]:
            dropped.append(lab["name"] + "(被更細標籤完全涵蓋)"); continue
        direct_all |= final[i]
        directs.append((lab, final[i]))
    for lab, direct in directs:
        # host 吸收：群組若碰到某宿主器官，且資料集未標該宿主的病灶，則吸收宿主的病灶/嵌入葉（已被別的標籤直接標的葉除外）
        absorbed: set[str] = set()
        for k in space.leaf_names:
            h = space.nodes[k].host
            if h is None or h in lesion_orgs or k in direct_all:
                continue
            # 只有群組涵蓋『整個宿主器官的非病灶部分』時才吸收；否則（如單側腎、單一肺葉）病灶葉會同時被多個群組共享，
            # 網路可把機率全放在共享葉上而不必分辨左右（2026-12-09 sanity 實測：left kidney Dice 0 的根因）。
            core = {c for c in (space.leaves(h) or []) if space.nodes[c].host is None}
            if core and core <= direct and space.nodes[k].cat in ("lesion", "vessel"):
                absorbed.add(k)
        row = np.zeros(C, np.float32)
        for k in direct | absorbed:
            row[space.leaf_index[k]] = 1
        rows.append(row); names.append(lab["name"])
        lut[lab["id"]] = len(rows)
        covered |= row > 0
    G0 = (~covered).astype(np.float32)   # 背景＋所有未被任何群組涵蓋的葉
    G = np.stack([G0] + rows) if rows else G0[None]
    pol = ds["policy"]
    return GroupSpec(name, names, lut, G, float(pol.get("weight", 1.0)), float(pol.get("bg_weight", 1.0)), dropped)


def coverage(space: LabelSpace | None = None, datasets: dict | None = None, only_trainable: bool = True) -> dict:
    """每個葉被哪些資料集直接監督（不含吸收）；回傳 {leaf: [dataset...]}，供找缺漏。"""
    space = space or LabelSpace(NODES, 1)
    out = {k: [] for k in space.leaf_names}
    for name, ds in (datasets or DATASETS).items():
        if ds.get("status") == "pending_names" or (only_trainable and not ds["policy"].get("train", False)):
            continue
        seen = set()
        for lab in ds["labels"]:
            ls = [space.leaves(n) for n in lab["nodes"]]
            if any(s is None for s in ls):
                continue
            for s in ls:
                seen |= set(s)
        for k in seen:
            out[k].append(name)
    return out


def export_json(out_dir: str = CONFIG_DIR) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    sp1, sp2 = LabelSpace(NODES, 1), LabelSpace(NODES, 2)
    canon = sp1.to_dict()
    cov = coverage(sp2)
    canon["coverage_tier2_direct"] = cov
    ds = json.loads(json.dumps(DATASETS))
    with open(os.path.join(out_dir, "canonical.json"), "w") as f:
        json.dump(canon, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "datasets.json"), "w") as f:
        json.dump({"lesion_any_node": LESION_ANY, "datasets": ds}, f, ensure_ascii=False, indent=1)
    return {"canonical": canon, "datasets": ds}


def load_json(config_dir: str = CONFIG_DIR) -> tuple[LabelSpace, dict]:
    """從 JSON 還原 LabelSpace（max_tier=1）與資料集映射。"""
    with open(os.path.join(config_dir, "canonical.json")) as f:
        c = json.load(f)
    nodes = [Node(n["name"], n["parent"], n["tier"], n["cat"], n.get("host")) for n in c["nodes"]]
    with open(os.path.join(config_dir, "datasets.json")) as f:
        d = json.load(f)["datasets"]
    return LabelSpace(nodes, 1), d
