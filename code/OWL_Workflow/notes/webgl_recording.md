# NiiVue (WebGL) 自動錄影配方 — 2026-11-26 實測

測試對象：`/Users/tony.tu/Desktop/OWL_ITK/viewer/index.html`（NiiVue 0.65.0），例子：脾腫大/EX_REDACTED（ct_hr 13 MB + label + contrib/CAM 熱圖，共 6 個 volume），
四格版面（3 個 2D 切面 + 3D），3D 分別測 mesh 與 volume rendering。
環境：Apple M4，`/Users/tony.tu/Desktop/OWL_Workflow/demo_video/.venv`（Python Playwright 1.65.2，瀏覽器 chromium-1255 / headless-shell-1255，已裝好，不用重裝）。
本機**沒有 node/npx**，Google Chrome 有裝（`channel="chrome"` 可用）。

## 結論（一句話）

**headless Chromium + `--use-gl=angle --use-angle=metal --ignore-gpu-blocklist` + CDP `Page.startScreencast` → ffmpeg（用 frame timestamp 做 concat）→ 30/60 fps H.264。**
畫面空白的問題在這台機器上**沒有發生**（所有組合截圖都非空白）；真正的風險是**不加參數時 headless 會退回 SwiftShader（CPU）**，畫面雖然出得來但 3D volume rendering 只有 **0.9 fps**，影片會變成幻燈片。

## 實測結果

### 1. 畫面是否空白（canvas 截圖，四個象限的灰階標準差；空白會接近 0）

| 設定 | WebGL renderer | ready 時間 (mesh / volume) | 2D 三格 std | 3D 格 std (mesh / volume) |
|---|---|---|---|---|
| headless，無參數 | **SwiftShader (CPU)** | 7.4 s / 10.2 s | 70–77 | 40 / 61 |
| headless + metal 參數 | ANGLE Metal, Apple M4 | 3.9 s / **1.0 s** | 70–77 | 40 / 61 |
| headless(`channel="chromium"`，new headless) + metal | ANGLE Metal | 5.3 s / – | 70–77 | 40 / – |
| headless + `--use-angle=swiftshader --enable-unsafe-swiftshader` | SwiftShader | – / 8.5 s | 70–79 | – / 61 |
| headed，無參數 | ANGLE Metal（headed 預設就用 GPU） | 1.3 s / – | 70–77 | 40 / – |
| headed + metal | ANGLE Metal | – / 2.1 s | 70–79 | – / 61 |
| `channel="chrome"` headless / headed + metal | ANGLE Metal | – / 4.5 s、1.3 s | 70–79 | – / 61 |

→ 每個組合都非空白且畫面一致（熱圖、label、mesh、volume 都在）。差別只在速度。
（ready 時間含首次啟動瀏覽器的冷啟動，波動 1–5 s，不要拿來比 Metal 組合之間的快慢。）

### 2. 動畫流暢度（8 s 3D 旋轉 + 軸狀切面來回捲動，每個 rAF 一次 drawScene）

| 設定 | 頁面內 render fps | CDP screencast 實收 frame 間隔 |
|---|---|---|
| headless 無參數（SwiftShader） | **0.9 fps**（8 s 只畫 7 張） | 7 張 / 10 s → 不能用 |
| headless + metal | **60 fps** | 中位 16.7 ms，p90 16.7 ms（穩定 60 fps） |
| headed + metal | 94–100 fps（120 Hz 螢幕） | 中位 8.3 ms，最大 26 ms |

### 3. 錄影方式比較（1920×1080，headless + metal）

| | Playwright `record_video` | CDP `Page.startScreencast` + ffmpeg |
|---|---|---|
| 輸出 | VP9 webm，**固定 25 fps**，~3.6 Mbps，不能調 | JPEG frames（quality 92）→ 自己決定 fps/CRF；30 fps CRF18 ≈ 5.7 Mbps |
| 有效不重複幀（8 s 動畫） | ~209（上限 25 fps） | 原始 60 fps；輸出 30 fps 時 ~203 |
| 畫質 | 文字清楚，3D 動態稍軟 | 稍銳利 |
| 起訖 | 從 context 建立就開錄（前段是空白/載入畫面，要另外剪） | 準備好才 start，精準控制起訖 |
| 代價 | 無 | 磁碟：10 s ≈ 140 MB JPEG（長片請直接 pipe 進 ffmpeg 或錄完即轉） |

兩種都能用；**要 60 fps 或要精準剪輯 → 用 CDP**。只要 25 fps 示範片、懶得處理 → `record_video` 也 OK，但記得剪掉開頭載入段。

## 推薦程式碼（Python Playwright）

```python
from playwright.sync_api import sync_playwright
import base64, subprocess

W, H = 1920, 1080
LAUNCH = dict(headless=True,
              args=["--use-gl=angle", "--use-angle=metal", "--ignore-gpu-blocklist"])

READY_JS = """() => { const nv = window.nv; if (!nv || !window.S) return false;
  if (!document.getElementById('loading').hidden) return false;   // app 的 busy() 已結束
  if (nv.volumes.length < 3) return false;                          // CT + label + 熱圖都載入
  if (S.mode3d === 'mesh' && nv.meshes.length < (MS.want || 1)) return false;  // mesh 都建好
  return true; }"""

with sync_playwright() as pw:
    br = pw.chromium.launch(**LAUNCH)
    ctx = br.new_context(viewport={"width": W, "height": H}, device_scale_factor=1)
    pg = ctx.new_page()
    pg.goto(url)
    # 1) 確認真的拿到 GPU，拿到 SwiftShader 就直接中止，不要錄一支幻燈片
    r = pg.evaluate("""() => { const gl = nv.gl, e = gl.getExtension('WEBGL_debug_renderer_info');
                        return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER); }""")
    assert "SwiftShader" not in r, r
    # 2) 等 render-ready，再等兩個 rAF 讓最後一次 drawScene 進到 compositor
    pg.wait_for_function(READY_JS, timeout=120000, polling=200)
    pg.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")

    # 3) CDP screencast
    frames = []
    cdp = ctx.new_cdp_session(pg)
    def on_frame(p):
        frames.append((p["metadata"]["timestamp"], p["data"]))
        cdp.send("Page.screencastFrameAck", {"sessionId": p["sessionId"]})   # 一定要 ack，不然只會收到幾張
    cdp.on("Page.screencastFrame", on_frame)
    cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92,
                                      "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
    ...  # 操作 / 動畫
    cdp.send("Page.stopScreencast")
    ctx.close(); br.close()

# 4) 依真實 timestamp 寫 concat list（畫面靜止時 Chromium 不出新 frame，用 duration 補）
lines = []
for i, (ts, data) in enumerate(frames):
    fn = f"frames/{i:05d}.jpg"; open(fn, "wb").write(base64.b64decode(data))
    dur = frames[i + 1][0] - ts if i + 1 < len(frames) else 1 / 30
    lines += [f"file '{fn}'", f"duration {dur:.4f}"]
lines.append(f"file '{fn}'")               # concat demuxer 最後一張要重複一次，duration 才會生效
open("list.txt", "w").write("\n".join(lines))
subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "list.txt",
                "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", "out.mp4"], check=True)
```

若用 `record_video`：`new_context(..., record_video_dir=..., record_video_size={"width":1920,"height":1080})`，
`pg.video.path()` 回傳的是 **PosixPath**（json 序列化要 `str()`），檔案要等 `ctx.close()` 之後才完整。

平滑動畫請用頁面內 rAF 驅動（例如每 rAF 呼叫 `nv.setRenderAzimuthElevation(az, el)` 或改 `nv.scene.crosshairPos` 後 `nv.drawScene()`），
不要在 Python 端用 `wait_for_timeout` 一步一步推，那樣 fps 受 IPC 來回限制。

## 陷阱

1. **headless 預設 = SwiftShader**：Playwright 1.65 `headless=True` 用 chrome-headless-shell，不加 `--use-angle=metal` 時 WebGL 走 CPU。畫得出來（所以截圖檢查會過），但 volume rendering 0.9 fps、載入多 5–10 s。務必檢查 `UNMASKED_RENDERER_WEBGL` 含 `Metal`。
2. headed 不加參數也會用 Metal，但會跳出視窗、可能被其他視窗遮住或螢幕睡眠影響；headless + metal 已經 60 fps，不需要 headed。
3. **只看 `nv.volumes.length` 不夠**：這個 viewer 的 `loadExam()` 在 `loadVolumes` 之後還要載 CAM 外擴、算 bbox、建 mesh。用 `#loading` 被 hidden + `nv.meshes.length >= MS.want`（mesh 模式）判斷，再等 2 個 rAF。新網站若沒有這些全域變數，請在 app 端暴露一個 `window.__ready = true` 之類的旗標。
4. `device_scale_factor=1`：viewer 設 `forceDevicePixelRatio: 0`（跟隨 DPR），DPR=2 時 canvas backing store 變 4 倍，headless 也會跟著變慢、截圖變 3840 寬。錄 1080p 就固定 1。
5. CDP screencast 必須 ack 每一張；靜止畫面不會出新 frame，所以**不能假設固定 fps**，要用 `metadata.timestamp` 算 duration（上面的 concat 寫法）。
6. `record_video` 從 context 建立就開始錄，前面幾秒是白/黑畫面和載入中，要剪；fps 固定 25、bitrate 不能調。
7. 可忽略的 console error：`favicon` 404。
8. 這次測試時 Mac 螢幕是開著的；若錄影時螢幕睡眠/鎖定，GPU headless 行為未測，長時間錄影建議 `caffeinate -dimsu` 包起來。

## 測試腳本（暫存，未放進專案）

`/private/tmp/claude-501/-Users-tony-tu-Desktop------VLM-code-Organ-aware-Window-Learning-use-merlin-dataset/91c338f9-912d-46fc-a4cf-332731786395/scratchpad/glprobe.py`（截圖 + renderer 檢查）、
`.../scratchpad/rec.py`（rv vs CDP 錄影）、`.../scratchpad/variance.py`（象限 std）。
