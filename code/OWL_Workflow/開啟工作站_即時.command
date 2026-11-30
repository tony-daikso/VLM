#!/bin/bash
# OWL 腹部 CT AI 判讀工作站（即時推論後端）— 本機啟動。雙擊執行；關閉這個 Terminal 視窗（或按 Ctrl+C）即停止。
# 只綁 127.0.0.1，不對外開放。同一個伺服器提供網頁、示範病例（cases/、cases_cg/）與即時推論 API（/api、/live）。
# 需要 server/.venv（第一次會自動建立，只裝在本資料夾，不動系統 Python）。
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
VENV="$ROOT/server/.venv"
PY="$(command -v python3 || echo /usr/bin/python3)"

if [ ! -x "$VENV/bin/python" ]; then
  echo "== 第一次執行：建立 server/.venv 並安裝套件（約 1–2 分鐘）=="
  BASEPY="$PY"; [ -x "$HOME/miniconda3/bin/python3" ] && BASEPY="$HOME/miniconda3/bin/python3"
  "$BASEPY" -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip && "$VENV/bin/pip" install -q -r "$ROOT/server/requirements.txt" \
    || { echo "安裝失敗"; read -r -p "按 Enter 關閉"; exit 1; }
fi

for DS in cases cases_cg; do
  [ -d "$DS" ] && "$PY" build_index.py "$DS" >/dev/null 2>&1
done

# 同一個 jobs 資料夾只能有一個後端（server/jobs/.server.lock）。已經有在跑就直接打開它，不再另啟一個。
JOBS_DIR="${OWL_JOBS_DIR:-$ROOT/server/jobs}"
OLDPORT="$("$PY" - "$JOBS_DIR" <<'PYEOF' 2>/dev/null
import json, os, sys
try:
    d = json.load(open(os.path.join(sys.argv[1], ".server.lock")))
    os.kill(int(d["pid"]), 0)
    print(int(d["port"]))
except Exception:
    pass
PYEOF
)"
if [ -n "$OLDPORT" ] && curl -s -o /dev/null "http://127.0.0.1:$OLDPORT/api/health"; then
  URL="http://127.0.0.1:$OLDPORT/app/index.html"
  echo "== 後端已在執行（port $OLDPORT），直接開啟：$URL =="
  [ -z "$OWL_NO_OPEN" ] && open "$URL"
  exit 0
fi

PORT=""
for p in $(seq 8840 8870); do
  if "$PY" -c "import socket;s=socket.socket();s.bind(('127.0.0.1',$p));s.close()" 2>/dev/null; then PORT=$p; break; fi
done
[ -z "$PORT" ] && { echo "8840–8870 都被佔用"; read -r -p "按 Enter 關閉"; exit 1; }

LOG="$JOBS_DIR/server.log"; mkdir -p "$JOBS_DIR"
( cd "$ROOT/server" && exec "$VENV/bin/python" -m owl_live.main --port "$PORT" ) >>"$LOG" 2>&1 &
SERVER=$!
cleanup() { kill "$SERVER" 2>/dev/null; exit 0; }
trap cleanup EXIT HUP INT TERM

URL="http://127.0.0.1:$PORT/app/index.html"
for i in $(seq 1 100); do curl -s -o /dev/null "http://127.0.0.1:$PORT/api/health" && break; sleep 0.1; done
curl -s -o /dev/null "http://127.0.0.1:$PORT/api/health" || { echo "後端沒有啟動，請看 $LOG"; tail -20 "$LOG"; read -r -p "按 Enter 關閉"; exit 1; }
echo "== 工作站（即時推論）：$URL =="
echo "   API：http://127.0.0.1:$PORT/api/jobs　　紀錄：$LOG"
echo "（關閉此視窗或按 Ctrl+C 停止伺服器）"
[ -z "$OWL_NO_OPEN" ] && open "$URL"
wait "$SERVER"
