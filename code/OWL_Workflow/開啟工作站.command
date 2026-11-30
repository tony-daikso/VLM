#!/bin/bash
# OWL 腹部 CT AI 判讀工作站（模擬）— 本機啟動。雙擊執行；關閉這個 Terminal 視窗（或按 Ctrl+C）即停止。
# 只綁 127.0.0.1，不對外開放；資料不會上傳。不需要網路、不需要安裝任何套件（只用系統 python3）。
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
PY="$(command -v python3 || echo /usr/bin/python3)"

for DS in cases cases_cg; do
  [ -d "$DS" ] || continue
  echo "== 整理病例清單 $DS/index.json =="
  "$PY" build_index.py "$DS" || echo "（build_index.py 失敗，沿用現有 $DS/index.json）"
done

PORT=""
for p in $(seq 8800 8830); do
  if "$PY" -c "import socket;s=socket.socket();s.bind(('127.0.0.1',$p));s.close()" 2>/dev/null; then PORT=$p; break; fi
done
[ -z "$PORT" ] && { echo "8800–8830 都被佔用"; read -r -p "按 Enter 關閉"; exit 1; }

"$PY" -m http.server "$PORT" --bind 127.0.0.1 --directory "$ROOT" >/dev/null 2>&1 &
SERVER=$!
cleanup() { kill "$SERVER" 2>/dev/null; exit 0; }
trap cleanup EXIT HUP INT TERM

URL="http://127.0.0.1:$PORT/app/index.html"
for i in $(seq 1 50); do curl -s -o /dev/null "$URL" && break; sleep 0.1; done
echo "== 工作站：$URL =="
echo "（關閉此視窗或按 Ctrl+C 停止伺服器）"
[ -z "$OWL_NO_OPEN" ] && open "$URL"
wait "$SERVER"
