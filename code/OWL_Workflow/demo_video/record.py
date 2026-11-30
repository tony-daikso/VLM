#!/usr/bin/env python3
"""Automated screen-recorded demo of the OWL 腹部 CT 判讀工作站 (OWL_Workflow site).

Usage (from anywhere):
  demo_video/.venv/bin/python demo_video/record.py --data cases_cg --case <ID> --out demo_video/OWL_Workflow_demo_CG.mp4
  demo_video/.venv/bin/python demo_video/record.py --data cases    --case <ID> --out demo_video/OWL_Workflow_demo_Merlin.mp4
  --case auto  picks the case in <data>/ with the most positive findings that have att_*.nii.gz on disk.

Only reads the site; starts its own python http.server on a free 127.0.0.1 port.
Recording: Playwright recordVideo (webm, 1920x1080) -> ffmpeg H.264 yuv420p 30 fps mp4.
"""
import argparse, json, os, shutil, socket, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
W, H = 1920, 1080
DS_NAME = {"cases": "Merlin（驗證集）", "cases_cg": "CG 10k"}


# ---------------------------------------------------------------- case choice
def att_findings(case_dir: Path):
    try:
        cs = json.loads((case_dir / "case.json").read_text())
    except Exception:
        return []
    out = []
    for f in cs.get("findings", []):
        a = f.get("attention") or {}
        if f.get("status") in ("positive", "suspicious") and a.get("file") and (case_dir / a["file"]).exists():
            out.append(f)
    return out


def pick_case(data: str) -> str:
    root = SITE / data
    best = None
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        fs = att_findings(d)
        pos = [f for f in fs if f.get("status") == "positive"]
        score = (len(pos), len(fs))
        if best is None or score > best[0]:
            best = (score, d.name)
    if not best or best[0][0] < 2:
        sys.exit(f"[pick] no case in {root} with >=2 positive findings having attention maps (best={best})")
    print(f"[pick] {best[1]} positives-with-attention={best[0][0]}")
    return best[1]


# ---------------------------------------------------------------- server
def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def start_server():
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
                             "--directory", str(SITE)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import urllib.request
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/app/index.html", timeout=1); break
        except Exception:
            time.sleep(0.1)
    return proc, port


# ---------------------------------------------------------------- human-like helpers
class Demo:
    def __init__(self, page, speed=1.0):
        self.p = page; self.speed = speed; self.x, self.y = W / 2, H / 2

    def wait(self, s):
        self.p.wait_for_timeout(int(s * 1000 * self.speed))

    def caption(self, title, sub="", hold=0.0):
        self.p.evaluate("([t,s])=>window.__demoOverlay.caption(t,s)", [title, sub])
        if hold: self.wait(hold)

    def move_to(self, x, y, dur=0.7):
        steps = max(8, int(dur * 40))
        x0, y0 = self.x, self.y
        for i in range(1, steps + 1):
            t = i / steps; e = t * t * (3 - 2 * t)  # smoothstep
            cx, cy = x0 + (x - x0) * e, y0 + (y - y0) * e
            self.p.mouse.move(cx, cy)
            self.p.evaluate("([x,y])=>window.__demoOverlay.move(x,y)", [cx, cy])
            self.p.wait_for_timeout(int(dur * 1000 / steps))
        self.x, self.y = x, y

    def box(self, sel):
        loc = self.p.locator(sel).first
        loc.scroll_into_view_if_needed(timeout=5000)
        b = loc.bounding_box()
        if not b: raise RuntimeError(f"no box for {sel}")
        return loc, b

    def hover(self, sel, dur=0.7, highlight=False):
        loc, b = self.box(sel)
        self.move_to(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, dur)
        if highlight: self.p.evaluate("r=>window.__demoOverlay.highlight(r)", b)
        return loc, b

    def unhighlight(self):
        self.p.evaluate("()=>window.__demoOverlay.highlight(null)")

    def click(self, sel, dur=0.7, pause=0.25, highlight=False):
        loc, b = self.hover(sel, dur, highlight)
        self.wait(pause)
        self.p.evaluate("([x,y])=>window.__demoOverlay.ripple(x,y)", [self.x, self.y])
        self.p.mouse.click(self.x, self.y)
        return loc

    def canvas_nonblank(self):
        """Ensure the NiiVue canvas actually renders: screenshot the canvas region (WebGL buffer is not
        readable via drawImage without preserveDrawingBuffer) and count distinct coarse colours."""
        import io
        from PIL import Image
        png = self.p.locator("#gl").screenshot()
        im = Image.open(io.BytesIO(png)).convert("RGB").resize((192, 108))
        return len({(r >> 4, g >> 4, b >> 4) for r, g, b in im.getdata()})


# ---------------------------------------------------------------- walkthrough
def walkthrough(page, demo: Demo, base, data, case_id, shots: Path):
    ds = DS_NAME.get(data, data)
    shot_n = [0]

    def shot(name):
        shot_n[0] += 1
        page.screenshot(path=str(shots / f"key_{shot_n[0]:02d}_{name}.png"))

    page.goto(f"{base}/app/index.html?data={data}")
    renderer = page.evaluate("""()=>{const g=document.createElement('canvas').getContext('webgl2');
        if(!g) return 'NO WEBGL2'; const d=g.getExtension('WEBGL_debug_renderer_info');
        return d ? g.getParameter(d.UNMASKED_RENDERER_WEBGL) : 'unknown';}""")
    print(f"[check] WebGL renderer: {renderer}")
    if "swiftshader" in renderer.lower() or renderer.startswith("NO WEBGL"):
        raise RuntimeError(f"GPU WebGL required (got {renderer}); SwiftShader renders at ~1 fps")
    page.wait_for_selector("#wlTable tbody tr", timeout=30000)
    # Reset demo state so the case is 待判讀 (state lives only in this fresh browser profile anyway).
    demo.caption(f"OWL 腹部 CT AI 判讀工作站 — 示範（資料集：{ds}）",
                 "以驗證集預先計算的 AI 結果模擬臨床判讀流程，非臨床用途", hold=4.5)
    sel = page.locator("#selData")
    if sel.count() and sel.input_value() != data:
        sel.select_option(data); demo.wait(1.5)

    # Step 1: worklist
    demo.caption("步驟 1：工作清單 — 待判讀的腹部 CT 病例", f"資料集：{ds}；每列顯示年齡／性別、檢查與 AI 結果")
    demo.hover("#wlTable tbody tr:nth-child(1)", 1.0); demo.wait(1.2)
    demo.hover("#wlTable tbody tr:nth-child(3)", 0.8); demo.wait(1.0)
    shot("worklist")

    # Step 2: import (simulated) -> or open the chosen case row
    demo.caption("步驟 2：匯入 CT（模擬）並選擇病例", f"病例 {case_id}")
    demo.hover("#dropZone", 0.9, highlight=True); demo.wait(2.0); demo.unhighlight()
    row = f"#wlTable tbody tr:has-text('{case_id}')"
    idx = json.loads((SITE / data / "index.json").read_text())
    idx = idx["cases"] if isinstance(idx, dict) else idx
    first_real = next((str(e["case_id"]) for e in idx if not e.get("missing") and not e.get("is_mock")
                       and not str(e["case_id"]).startswith("_")), None)
    if first_real == case_id:
        # simulated import: drop a fake file onto the drop zone (site maps it to the next 待判讀 case)
        demo.caption("步驟 2：匯入 CT（模擬）", "把 CT 檔拖放到匯入區，系統自動建立判讀工作")
        page.evaluate("""()=>{const z=document.getElementById('dropZone');const dt=new DataTransfer();
            dt.items.add(new File(['x'],'abdomen_CT.nii.gz'));
            z.dispatchEvent(new DragEvent('dragover',{dataTransfer:dt,bubbles:true,cancelable:true}));}""")
        demo.wait(1.2)
        page.evaluate("""()=>{const z=document.getElementById('dropZone');const dt=new DataTransfer();
            dt.items.add(new File(['x'],'abdomen_CT.nii.gz'));
            z.dispatchEvent(new DragEvent('drop',{dataTransfer:dt,bubbles:true,cancelable:true}));}""")
        demo.unhighlight()
    else:
        demo.hover(row, 1.0, highlight=True); demo.wait(1.2); demo.unhighlight()
        demo.click(f"{row} button", 0.6)

    # Step 3: AI pipeline animation
    page.wait_for_selector("#scrStudy:not([hidden])", timeout=30000)
    demo.caption("步驟 3：AI 分析中", "器官分割 → 多窗位特徵 → 14 種疾病判讀 → 報告草稿")
    demo.move_to(260, 300, 1.0)
    t0 = time.time()
    while time.time() - t0 < 60:
        if page.locator("#fList .placeholder").count() == 0 and page.locator("#btnReplay:not([hidden])").count():
            break
        page.wait_for_timeout(500)
    demo.wait(1.5)
    n = demo.canvas_nonblank()
    print(f"[check] canvas distinct colours after load: {n}")
    if n < 20:
        raise RuntimeError("NiiVue canvas looks blank — WebGL not rendering")
    shot("analysis_done")

    # Step 4: findings overview
    demo.caption("步驟 4：檢視 AI 判讀結果（14 種疾病）", "機率條與判讀門檻、陰性門檻比較；陽性與可疑項目排在前面")
    items = page.locator(FIND_ITEM)
    cnt = items.count()
    for i in range(min(cnt, 5)):
        demo.hover(f"{FIND_ITEM} >> nth={i}", 0.6); demo.wait(0.7)
    demo.wait(1.0)
    shot("findings")

    # Step 5: click positive findings -> attention
    cs = json.loads((SITE / data / case_id / "case.json").read_text())
    att = [f for f in cs["findings"] if f.get("status") == "positive" and (f.get("attention") or {}).get("file")
           and (SITE / data / case_id / f["attention"]["file"]).exists()]
    picks = att[:3]
    if OPTS.show:
        byk0 = {f["key"]: f for f in cs["findings"]}
        picks = [byk0[k] for k in OPTS.show.split(",") if k in byk0]
    subs = dict(x.split("=", 1) for x in (OPTS.sub or []))
    for j, f in enumerate(picks):
        name = f.get("name_zh", f["key"])
        demo.caption(f"步驟 5：點選「{name}」— 顯示 AI 注意力熱圖",
                     subs.get(f["key"]) or f"AI 機率 {f['prob']:.2f}；自動跳到熱點，左下列出貢獻最大的器官單元")
        demo.click(f"{finding_sel(f)} .nm", 0.8); demo.wait(0.6)
        demo.wait(4.0)
        shot(f"attention_{j+1}")
        if j == 0:
            demo.click("#winBtns button:has-text('肝臟')", 0.7); demo.wait(1.5)
            demo.click("#winBtns button:has-text('腹部')", 0.5); demo.wait(1.0)
            demo.click("#layoutBtns button[data-layout='axial']", 0.7)
            demo.caption(f"步驟 5：放大軸狀切面檢視「{name}」熱點", "可切換視窗（腹部／肝臟／骨窗／肺窗）與版面"); demo.wait(3.0)
            shot("axial")
            demo.click("#layoutBtns button[data-layout='quad']", 0.6); demo.wait(1.5)
        if j == 1:
            demo.caption(f"步驟 5：切換 3D 器官模型檢視「{name}」", "3D 視圖可拖曳旋轉，熱圖與器官單元同時呈現")
            demo.click("#layoutBtns button[data-layout='render']", 0.8); demo.wait(3.5)
            cb = page.locator("#canvasWrap").bounding_box()
            cx, cy = cb["x"] + cb["width"] / 2, cb["y"] + cb["height"] / 2
            demo.move_to(cx - 120, cy, 0.6)
            page.mouse.down()
            demo.move_to(cx + 160, cy - 30, 2.2)
            page.mouse.up(); demo.wait(2.0)
            shot("3d")
            demo.click("#layoutBtns button[data-layout='quad']", 0.7); demo.wait(1.5)
        demo.click("#btnAttnGo", 0.6); demo.wait(1.5)

    # Step 6: confirm one, reject one
    byk = {f["key"]: f for f in cs["findings"]}
    confirm_f = byk.get(OPTS.confirm) or picks[0]
    reject_f = byk.get(OPTS.reject) if OPTS.reject else (picks[-1] if len(picks) > 1 else None)
    if reject_f is not None and reject_f is confirm_f: reject_f = None
    demo.caption(f"步驟 6：醫師確認「{confirm_f.get('name_zh')}」", "逐項確認或否決 AI 判讀")
    demo.click(f"{finding_sel(confirm_f)} {CONFIRM_BTN}", 0.8); demo.wait(2.5)
    if reject_f:
        demo.caption(f"步驟 6：醫師否決「{reject_f.get('name_zh')}」", "AI 判為陽性，但醫師判讀為無 — 草稿即時改寫")
        demo.click(f"{finding_sel(reject_f)} {REJECT_BTN}", 0.8); demo.wait(2.0)
        if page.locator("#regenNote:not([hidden])").count():
            demo.click("#btnRegen", 0.8); demo.wait(1.0)
    demo.caption("步驟 6：報告草稿已依醫師判讀更新",
                 (f"「{reject_f.get('name_zh')}」改寫為【醫師判讀】未見，印象同步重新產生" if reject_f else "確認的項目保留於印象"))
    demo.hover("#draft", 0.9, highlight=True); demo.wait(4.0); demo.unhighlight()
    shot("draft_updated")

    # Step 7: research mode vs GT
    demo.caption("步驟 7：研究模式 — 與真實放射科報告比對", "臨床使用時不會顯示；僅供研究評估（GT 標註以徽章顯示）")
    demo.click("#chkResearch", 0.9); demo.wait(1.5)
    demo.hover(f"{FIND_ITEM} >> nth=0", 0.8); demo.wait(1.5)
    if page.locator("#gtCol:not([hidden])").count():
        demo.hover("#gtText", 0.9); demo.wait(4.5)
    shot("research")
    demo.click("#chkResearch", 0.7); demo.wait(1.2)

    # Step 8: sign
    demo.caption("步驟 8：醫師簽核，產出正式報告", "簽核後報告鎖定，可列印或存成 PDF")
    demo.click("#btnSign", 0.9); demo.wait(1.0)
    # some sites ask confirm() — auto-accepted by dialog handler
    page.wait_for_selector("#rFinal:not([hidden])", timeout=10000)
    demo.hover("#finalText", 0.9); demo.wait(2.5)
    page.evaluate("""()=>{for(const el of [document.getElementById('finalText'),document.getElementById('rFinal'),
        document.getElementById('reportCol'),document.getElementById('right')]){ if(el&&el.scrollHeight>el.clientHeight+4)
        el.scrollTo({top:el.scrollHeight,behavior:'smooth'}); }}""")
    demo.wait(3.5)
    shot("final")

    demo.caption("示範結束 — 回到工作清單，病例狀態已更新為「已完成」", "")
    demo.click("#btnBack", 0.9); demo.wait(1.5)
    if page.locator(row).count():
        demo.hover(row, 0.8, highlight=True)
    demo.wait(3.5); demo.unhighlight()
    shot("worklist_signed")
    demo.caption(""); demo.wait(0.5)


# selectors that depend on app.js rendering (filled after reading app.js)
FIND_ITEM = "#fList .fi"
CONFIRM_BTN = "button.ok"
REJECT_BTN = "button.no"


def finding_sel(f):
    return f"{FIND_ITEM}[data-key='{f['key']}']"


OPTS = None

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cases_cg", help="dataset folder under OWL_Workflow (cases | cases_cg)")
    ap.add_argument("--case", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--confirm", default=None, help="finding key to confirm (default: first positive with attention)")
    ap.add_argument("--reject", default=None, help="finding key to reject (default: last positive with attention)")
    ap.add_argument("--show", default=None, help="comma-separated finding keys whose attention maps to show, in order")
    ap.add_argument("--sub", action="append", help="key=subtitle override for that finding's attention caption")
    ap.add_argument("--speed", type=float, default=1.3, help=">1 slower pacing, <1 faster")
    a = ap.parse_args()
    global OPTS; OPTS = a
    case_id = pick_case(a.data) if a.case == "auto" else a.case
    tag = {"cases": "Merlin", "cases_cg": "CG"}.get(a.data, a.data)
    out = Path(a.out) if a.out else HERE / f"OWL_Workflow_demo_{tag}.mp4"
    work = HERE / f"_work_{tag}"
    shutil.rmtree(work, ignore_errors=True); (work / "video").mkdir(parents=True)
    shots = HERE / f"keyframes_{tag}"
    shutil.rmtree(shots, ignore_errors=True); shots.mkdir()

    srv, port = start_server()
    base = f"http://127.0.0.1:{port}"
    ok = False
    try:
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=not a.headed,
                                    args=["--use-gl=angle", "--use-angle=metal", "--ignore-gpu-blocklist",
                                          "--force-device-scale-factor=1", "--hide-scrollbars"])
            ctx = br.new_context(viewport={"width": W, "height": H}, device_scale_factor=1,
                                 record_video_dir=str(work / "video"), record_video_size={"width": W, "height": H},
                                 locale="zh-TW")
            ctx.add_init_script(path=str(HERE / "overlay.js"))
            page = ctx.new_page()
            page.on("dialog", lambda d: d.accept())
            page.on("pageerror", lambda e: print("[pageerror]", e))
            page.on("console", lambda m: m.type == "error" and print("[console.error]", m.text))
            demo = Demo(page, a.speed)
            try:
                walkthrough(page, demo, base, a.data, case_id, shots)
                ok = True
            except Exception as e:
                page.screenshot(path=str(shots / "ERROR.png"))
                print("[error]", repr(e))
            vid = page.video.path()
            ctx.close(); br.close()
    finally:
        srv.terminate()
    if not ok:
        print(f"[fail] see {shots/'ERROR.png'}; raw video {vid}")
        sys.exit(1)
    # webm -> H.264 mp4. Playwright's VP8 starts with ~1 s of blank page; trim a little.
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.3", "-i", str(vid), "-r", "30",
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    shutil.rmtree(work, ignore_errors=True)
    print(f"[done] {out}  case={case_id}  keyframes={shots}")


if __name__ == "__main__":
    main()
