"""septal_5mm/E_MIL 共用：路徑、薄切路徑防護（重用 D3_main/src/d3_common.FORBID）、寫入範圍限制、評估工具。

純 5 mm 規則（CT-RATE）：
  影像 patch = fib5/work/patches（all5mm vol5 5 mm boxcar 影像 + 在 5 mm 影像上跑的 TS total 肺葉 mask 決定 patch 位置；
               fib5_extract.py 逐例 assert mask 與 vol5 同網格，guard 擋 CTDATA / owl18/masks / ft_cache / fibrosis_mil）
  encoder    = torchvision ImageNet ResNet18（sha256 f37072fd）或 fib5/runs/full_c1_5mm fold<k>.pt / final.pt
               （只在 fib5 5 mm patch 上、以報告衍生纖維化標籤訓練）
  標籤        = D3_main/labels_septal_3class.csv（報告衍生，無影像）；fold 取自 split.csv（已 assert 相同）
  比較分數    = D3_main/scores（arm C）、D3_fusion/work/pred_stack.pkl（e1_int_a_ALL）— 兩者都是 D3_main 已核對的純 5 mm 血統
舊 fibrosis_mil（薄切 mask 取 patch 位置）、bronchiectasis_analysis 模型分數等一律不讀。test_locked／官方 valid 不在標籤檔，guard 也擋。
只允許寫入 septal_5mm/E_MIL/。"""
import os, sys
import numpy as np

O = "/media/daikso/Tony/CT-rate/owl18"
SEP = O + "/septal_5mm"
E = SEP + "/E_MIL"
W, EMB, MD, SC, T, LG = E + "/work", E + "/emb", E + "/models", E + "/scores", E + "/tables", E + "/logs"
LABELS = SEP + "/D3_main/labels_septal_3class.csv"
FIB5 = O + "/fib5"
PATCH = FIB5 + "/work/patches"
META = FIB5 + "/work/meta"
FIBRUN = FIB5 + "/runs/full_c1_5mm"
IMNET = FIB5 + "/weights/resnet18-f37072fd.pth"

sys.path.insert(0, SEP + "/D3_main/src")
import d3_common  # noqa: E402

# D3_main 的 FORBID 擋了兩個 sibling 輸出目錄（D3_greyvariants、D3_fusion）只是為了 D3_main 自身的寫入隔離；
# 這裡要讀它們的 gv_common 標籤定義與 e1_int_a_ALL 分數（兩者都已核對純 5 mm），所以只移除這兩項、其餘全部保留，另加舊薄切 MIL。
FORBID = tuple(f for f in d3_common.FORBID if f not in ("/septal_5mm/D3_greyvariants", "/septal_5mm/D3_fusion")) + (
    "/fibrosis_mil/", "/fibrosis_mil_ts", "fibrosis_analysis", "bronchiectasis_analysis/work/master", "/masks_thin",
    "/owl18/masks/")
WRITE_OK = (E, "/tmp", "/dev", "/proc")


def install_guard():
    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if not isinstance(p, str):
            return
        for f in FORBID:
            if f in p:
                raise PermissionError(f"E_MIL guard: forbidden path opened: {p}")
        mode = args[1] if len(args) > 1 else "r"
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(mode, int) and mode & (os.O_WRONLY | os.O_RDWR))
        if writing:
            ap = os.path.abspath(p)
            if ap.startswith(SEP) and not ap.startswith(E):
                raise PermissionError(f"E_MIL guard: write outside E_MIL refused: {p}")
    sys.addaudithook(_audit)


NEG, GREY, POS = 0, 1, 2


def lr(P, a, b, eps=1e-6):
    P = np.clip(np.asarray(P, float), eps, 1)
    return np.log(P[:, a]) - np.log(P[:, b])
