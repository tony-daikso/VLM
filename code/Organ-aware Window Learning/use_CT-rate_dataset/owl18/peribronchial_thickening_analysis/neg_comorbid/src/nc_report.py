"""Main table: merge train stats + dev direction + 關聯分層 (rule on age+kernel adjusted OR, then mechanism-based review) + 理由.
Writes tables/nc_main_table.csv and tables/nc_main_table.md"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/neg_comorbid/src")
from pt_common import fmt, md_table
from nc_common import *

T = pd.read_csv(NC + "/tables/nc_findings_train.csv"); D = pd.read_csv(NC + "/tables/nc_findings_dev.csv").set_index("key")
BASE_FP = 0.245  # train target-group false-positive rate at spec .80 (work/nc_stats.json fp_target)

# 機轉判讀（人工）：direct = 與支氣管壁發炎同一病程；indirect = 共同危險因子／間質途徑；none = 無氣道壁機轉
MECH = {
    "bx_any": ("direct", "慢性氣道感染–發炎惡性循環（Cole vicious cycle）：擴張的支氣管壁本身即增厚；報告常只寫 bronchiectasis 不另寫壁增厚 → 標籤 unmentioned 但影像常有增厚"),
    "bx_cyl": ("direct", "感染後／慢性支氣管炎型的輕度支擴，壁增厚幾乎必然伴隨"),
    "bx_cystic": ("direct", "重度支擴（囊狀／曲張），壁增厚＋黏液栓"),
    "bx_traction": ("indirect", "纖維化牽拉造成的擴張，氣道壁本身無發炎；關聯中等，靠纖維化高密度讓模型誤判"),
    "tib": ("direct", "感染性細支氣管炎（細菌、結核／NTM、吸入）：細支氣管壁發炎＋管腔填塞，與近端支氣管壁增厚是同一發炎過程"),
    "bronchiolitis": ("direct", "小氣道發炎（感染性或吸菸相關呼吸性細支氣管炎），與慢性支氣管炎同源"),
    "centrilob_nod": ("direct", "細支氣管周圍發炎（感染性／呼吸性細支氣管炎、過敏性肺炎）"),
    "mucus_plug": ("direct", "黏液高分泌（慢性支氣管炎、支擴、感染）：杯狀細胞增生＋壁發炎"),
    "secretion": ("direct", "氣道內分泌物＝黏液高分泌／急性支氣管炎，壁常同時發炎增厚"),
    "air_trap": ("direct", "小氣道阻塞（細支氣管炎、氣喘、COPD）的功能性表現，和壁增厚同屬氣道疾病表型"),
    "peri_infilt": ("direct", "支氣管中心分佈的浸潤／實質化（支氣管肺炎、支氣管血管周圍間質病變），與「支氣管周圍增厚」字面及影像高度重疊＝標籤灰區"),
    "bronchopneu": ("direct", "細菌沿氣道擴散，支氣管壁發炎增厚是典型影像"),
    "copd": ("direct", "慢性支氣管炎型 COPD 的定義性 CT 表現就是支氣管壁增厚（n 很小）"),
    "aw_wall_kw": ("direct", "陰性報告中明寫支氣管壁增厚＝標籤漏標（v6 判 unmentioned）"),
    "bv_prom": ("direct", "支氣管血管束紋路增加／增厚：支氣管周圍間質增厚的另一種寫法"),
    "aw_narrow": ("indirect", "多為中央型腫瘤或外壓造成的支氣管狹窄／阻塞；腫瘤沿支氣管周圍浸潤時會被寫成 peribronchial，機轉異質"),
    "small_airway": ("indirect", "小氣道疾病（多為馬賽克模板中的存疑字眼），與壁增厚同屬氣道表型但多未確定"),
    "mosaic": ("indirect", "小氣道阻塞→低通氣區血管收縮（或血管病），氣道型馬賽克與壁增厚共現"),
    "emph_sev": ("indirect", "重度吸菸者：肺氣腫（肺泡壁破壞）常合併慢性支氣管炎型氣道病；本身不是氣道壁病變，加上年齡大"),
    "emph_any": ("indirect", "吸菸＋年齡共病；校正後關聯弱"),
    "emph_bulla": ("indirect", "多見於重度吸菸者，經由共同吸菸暴露間接相關"),
    "emph_centri": ("none", "吸菸相關肺泡破壞；校正後與標籤無關，但老年吸菸肺讓模型誤判"),
    "emph_parasep": ("none", "肋膜下肺泡破壞，與氣道壁無關"),
    "emph_panlob": ("none", "全小葉破壞（α1-AT 缺乏、老年），與氣道壁無關；n 小"),
    "emph_mild": ("none", "輕微肺氣腫多為偶見，與氣道壁無關"),
    "pneu_infilt": ("indirect", "感染時支氣管壁可同時發炎，但肺泡型浸潤是肺泡腔填充，與氣道壁只部分相關"),
    "infect": ("indirect", "感染字眼涵蓋支氣管炎到肺泡性肺炎，只部分屬氣道"),
    "tb": ("indirect", "結核／分枝桿菌支氣管內播散造成樹芽與壁增厚；n 小"),
    "fungal": ("indirect", "黴菌（如麴菌）氣道侵犯／ABPA 可致壁增厚；n 小"),
    "organizing": ("indirect", "機化性肺炎常呈支氣管血管周圍分佈；n 很小"),
    "edema": ("indirect", "間質水腫：液體積於支氣管血管周圍間質 → peribronchial cuffing（典型心衰徵象）"),
    "septal": ("indirect", "小葉間隔與支氣管血管周圍間質相連；水腫、淋巴管病變、纖維化會一起增厚"),
    "reticular": ("indirect", "間質纖維化使支氣管血管束周圍間質增厚"),
    "reticulonod": ("indirect", "多為肺尖結核後遺症的網狀結節，伴隨後遺症性支氣管壁增厚"),
    "ild": ("indirect", "間質性肺病的支氣管血管周圍間質增厚＋牽拉"),
    "distortion": ("indirect", "後遺症／纖維化結構扭曲，附近支氣管壁增厚與牽拉"),
    "volume_loss": ("indirect", "後遺症或塌陷造成容積減少，常伴隨聚攏增厚的支氣管"),
    "fibroatel": ("indirect", "後遺症性纖維塌陷，附近支氣管聚攏"),
    "pl_thick": ("indirect", "慢性發炎／感染後遺症（例如結核後）的共病"),
    "pe": ("indirect", "機轉不明確（可能是合併感染或心衰）；n 很小"),
    "ph": ("indirect", "慢性肺病（COPD）或左心衰的共病；主要是年齡"),
    "atel_subseg": ("indirect", "小氣道黏液阻塞造成的亞節段塌陷"),
    "fib_seq": ("indirect", "感染後後遺症，可伴隨後遺症性支擴／壁增厚"),
}
NONE_DEFAULT = "肺泡腔、肋膜、結節或機械性病變，與支氣管壁發炎無直接機轉"


def tier(r):
    mech = MECH.get(r.key, ("none", NONE_DEFAULT))[0]
    o, lo = r["年齡kernel校正OR"], r["年齡kernel校正OR_lo"]
    if not np.isfinite(o):
        return "樣本不足"
    if o >= 3 and lo > 2 and mech == "direct":
        t = "高"
    elif o >= 1.5 and lo > 1 and mech in ("direct", "indirect"):
        t = "中"
    else:
        t = "低"
    return t


T["關聯分層"] = T.apply(tier, axis=1)
T["機轉類型"] = T.key.map(lambda k: {"direct": "直接（同一氣道壁發炎）", "indirect": "間接（共同危險因子／間質途徑）", "none": "無"}[MECH.get(k, ("none",))[0]])
T["病理機轉"] = T.key.map(lambda k: MECH.get(k, ("none", NONE_DEFAULT))[1])
T["模型誤判"] = np.where(T["誤判率_spec80"] >= 1.5 * BASE_FP, "高誤判", np.where(T["誤判率_spec80"] >= 1.2 * BASE_FP, "偏高", "不高"))
T["dev_n"] = T.key.map(D["n_目標陰性"]); T["dev_粗OR"] = T.key.map(D["粗OR"]); T["dev_AUROC"] = T.key.map(D["AUROC_全陽性對此群"])
T["dev方向一致"] = np.where(T.dev_n < 10, "n<10", np.where(np.sign(np.log(T["粗OR"])) == np.sign(np.log(T["dev_粗OR"])), "是", "否"))
order = {"高": 0, "中": 1, "低": 2, "樣本不足": 3}
T = T.sort_values(["關聯分層", "年齡kernel校正OR"], key=lambda s: s.map(order) if s.name == "關聯分層" else -s.fillna(0))
T.to_csv(NC + "/tables/nc_main_table.csv", index=False)
show = pd.DataFrame({
    "發現": T["發現"] + "（" + T.English + "）", "例數": T["n_目標陰性"].astype(int), "佔目標陰性": T["佔目標陰性"].map(lambda x: f"{x:.1%}"),
    "佔陽性": T["佔陽性"].map(lambda x: f"{x:.1%}"), "粗OR": T["粗OR"].map(lambda x: f"{x:.2f}"),
    "校正OR(95%CI)": [f"{o:.2f} ({l:.2f}–{h:.2f})" if np.isfinite(o) else "–" for o, l, h in zip(T["年齡kernel校正OR"], T["年齡kernel校正OR_lo"], T["年齡kernel校正OR_hi"])],
    "AUROC": T["AUROC_全陽性對此群"].map(fmt), "年齡配對AUROC": T["年齡配對AUROC"].map(fmt),
    "誤判率": T["誤判率_spec80"].map(fmt), "誤判O/E(年齡)": T["誤判率O/E_年齡"].map(lambda x: f"{x:.2f}"),
    "佔D0缺口": T["佔D0缺口"].map(lambda x: f"{x:.1%}"), "dev方向": T["dev方向一致"], "分層": T["關聯分層"], "模型誤判": T["模型誤判"]})
open(NC + "/tables/nc_main_table.md", "w").write(md_table(show) + "\n")
print(show.to_string())
