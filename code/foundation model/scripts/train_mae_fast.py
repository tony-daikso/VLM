"""【已併入 scripts/train_mae.py（2026-12-08）】快速資料管線（子取樣前景檢查、LUT 正規化、in_order=False、K／align）
已成為 train_mae.py 的預設行為，請直接使用 scripts/train_mae.py。本檔只是相容包裝，轉呼叫 train_mae.main()，
不再替換 CTCropDataset／make_loader（舊的 FM_FAST_* 環境變數已無作用；K／align 改由設定 data.K／data.align 控制）。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import train_mae  # noqa: E402

if __name__ == "__main__":
    train_mae.main()
