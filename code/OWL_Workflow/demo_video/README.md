# OWL_Workflow 示範影片自動錄製

## 一行重錄（兩支都錄）

```bash
/Users/tony.tu/Desktop/OWL_Workflow/demo_video/rerecord.sh
```

產出：
- `OWL_Workflow_demo_CG.mp4`：CG 10k，EX_REDACTED。注意力圖看 脾腫大、腹水；確認 脾腫大，否決 骨折。
- `OWL_Workflow_demo_Merlin.mp4`：Merlin，AC421364e。注意力圖看 腹主動脈瘤 → 骨折 → 動脈粥狀硬化；確認 腹主動脈瘤，否決 骨質減少。
- `keyframes_CG/`、`keyframes_Merlin/`：每個步驟一張 1920×1080 PNG。

每支約 2.5–3 分鐘，錄一支約 3 分鐘。

## 單支／換病例

```bash
cd /Users/tony.tu/Desktop/OWL_Workflow
demo_video/.venv/bin/python demo_video/record.py --data cases_cg --case EX_REDACTED --confirm splenomegaly --reject fracture
demo_video/.venv/bin/python demo_video/record.py --data cases --case auto     # 自動挑有注意力圖的陽性項最多的病例
```

| 參數 | 用途 |
|---|---|
| `--data` | `cases`（Merlin）或 `cases_cg`（CG 10k） |
| `--case` | 病例編號，或 `auto` |
| `--show k1,k2,k3` | 依序展示哪些 finding 的注意力圖。預設是前 3 個有注意力圖的陽性項。 |
| `--confirm KEY` / `--reject KEY` | 要確認和否決的 finding key |
| `--sub "key=字幕"` | 覆寫該 finding 的注意力字幕（第二行） |
| `--speed 1.3` | 節奏倍率（預設 1.3；調大會更慢） |
| `--headed` | 開出可見的瀏覽器視窗（除錯用） |
| `--out PATH` | 輸出檔名 |

## 運作方式

- `record.py` 會自己用 `python -m http.server` 在 127.0.0.1 的空閒 port 起伺服器，只讀網站，不改任何檔案。
- 每次錄影都用全新的瀏覽器 context，所以 localStorage 判讀狀態是乾淨的。
- 瀏覽器是 Playwright Chromium headless，啟動參數為 `--use-gl=angle --use-angle=metal --ignore-gpu-blocklist`，走 GPU。
  - 開錄前會讀 `UNMASKED_RENDERER_WEBGL`。如果是 SwiftShader（CPU 算圖，3D 只有約 1 fps）就直接中止。
  - 分析動畫結束後會截 canvas，檢查不是空白。
- `overlay.js` 是注入頁面的純顯示層：假游標、點擊漣漪、黃色框選、底部中文字幕列。
- 若目標病例是清單中第一個待判讀病例，「匯入 CT（模擬）」會用拖放假檔案的方式觸發；否則改成點該列的「開始判讀」。
- 錄影用 Playwright recordVideo（webm）錄製，再用 ffmpeg 轉成 libx264 CRF18、yuv420p、30 fps 的 mp4，並加上 faststart。
- 環境放在 `demo_video/.venv`（playwright、pillow）。ffmpeg 用 Homebrew 的版本。
