"""Vision host pool: pick the least-busy vision host (CT-rate / Spark) once per job, reserve it under a lock.

Config (runner_config.json):
  stages.<vision stage>.host_pool = ["vision_ctrate", "vision_sparks"]     (refs into "hosts"; replaces host_ref)
  host_pool_opts = {min_gpu_free_gb, retry_s, connect_timeout_s, probe_timeout_s, tie_margin, prefer, weights}
  hosts.<ref>.label_zh ("CT-rate" / "Spark"), gpu_zh, score_bias (added to the score, default 0), vars ({code_dir})

Choice (HostPool.acquire, called by the job worker when the job's first pooled stage = segmentation starts):
  * at most ONE job of this backend per host (reservation under self.cond); the choice is made by the earliest waiting
    job only (FIFO), never by two jobs at once.
  * one ssh per free host (ConnectTimeout 5 s, probes in parallel): nproc + loadavg, MemTotal/MemAvailable,
    nvidia-smi memory.total/used + utilization, compute apps, number of OWL stage_cli processes (any backend).
  * GPU free memory: total-used (discrete GPU) or, when nvidia-smi says [N/A] (GB10 unified memory), MemAvailable.
  * skip: unreachable, probe failed, or GPU free < min_gpu_free_gb (6 GB).
  * score (lower = less busy) = w_cpu*min(load1/nproc, 2) + w_util*util% /100 + w_mem*gpu_mem_used_frac
                                + w_ram*(1 - MemAvailable/MemTotal) + w_apps*min(n_gpu_apps, 4) + w_owl*owl_jobs + score_bias
    gpu_mem_used_frac = used/total, or (unified) 1 - MemAvailable/MemTotal.
  * pick the lowest; if the best two are within tie_margin, the one earlier in `prefer` (Spark first) wins.
  * nothing usable -> wait retry_s (woken early when another job releases a host) and probe again; never fails.
Resume after a restart re-reserves the job's recorded host (waits for it if needed), it never re-chooses.
"""
from __future__ import annotations

import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

DEFAULT_OPTS = {
    "min_gpu_free_gb": 6.0,
    "retry_s": 30.0,
    "connect_timeout_s": 5,
    "probe_timeout_s": 15,
    "tie_margin": 0.15,
    "prefer": [],
    "weights": {"cpu": 1.0, "gpu_util": 1.0, "gpu_mem": 1.0, "ram": 0.5, "gpu_apps": 0.25, "owl_jobs": 1.0},
}

PROBE_SH = (
    "echo NPROC $(nproc); echo LOAD $(cut -d' ' -f1-3 /proc/loadavg); "
    "awk '/^MemTotal:|^MemAvailable:/{print $1, $2}' /proc/meminfo; "
    "echo GPU $(nvidia-smi --query-gpu=memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1); "
    "echo APPS $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]'); "
    "echo OWL $(ps -eo args | grep -cE '^[^ ]*python[^ ]* .*[s]tage_cli\\.py (segmentation|features|classification|attention)')"
)


def _num(s):
    try:
        return float(str(s).strip())
    except (TypeError, ValueError):
        return None


def parse_probe(text: str) -> dict:
    """PROBE_SH output -> {nproc, load1, load5, mem_total_gb, mem_avail_gb, gpu_total_gb, gpu_used_gb, gpu_util, gpu_apps, owl_jobs}
    (None for fields the host does not report, e.g. GB10 memory [N/A])."""
    d = {}
    for ln in text.splitlines():
        parts = ln.split(None, 1)
        if not parts:
            continue
        k, rest = parts[0], (parts[1] if len(parts) > 1 else "")
        if k == "NPROC":
            d["nproc"] = _num(rest)
        elif k == "LOAD":
            v = rest.split()
            d["load1"], d["load5"] = (_num(v[0]) if v else None), (_num(v[1]) if len(v) > 1 else None)
        elif k == "MemTotal:":
            d["mem_total_gb"] = (_num(rest.split()[0]) or 0) / 1048576 if rest else None
        elif k == "MemAvailable:":
            d["mem_avail_gb"] = (_num(rest.split()[0]) or 0) / 1048576 if rest else None
        elif k == "GPU":
            v = [x.strip() for x in rest.split(",")]
            tot, used, util = (_num(v[i]) if len(v) > i else None for i in range(3))
            d["gpu_total_gb"] = tot / 1024 if tot is not None else None
            d["gpu_used_gb"] = used / 1024 if used is not None else None
            d["gpu_util"] = util
            d["gpu_present"] = bool(rest.strip())
        elif k == "APPS":
            d["gpu_apps"] = int(_num(rest) or 0)
        elif k == "OWL":
            d["owl_jobs"] = int(_num(rest) or 0)
    return d


def score_probe(p: dict, opts: dict, bias: float = 0.0) -> tuple[float | None, dict, str | None]:
    """-> (score | None if unusable, components, skip reason | None)."""
    w = {**DEFAULT_OPTS["weights"], **(opts.get("weights") or {})}
    if not p.get("ok"):
        return None, {}, p.get("error") or "unreachable"
    if not p.get("gpu_present"):
        return None, {}, "no GPU (nvidia-smi gave nothing)"
    unified = p.get("gpu_total_gb") is None or p.get("gpu_used_gb") is None
    mt, ma = p.get("mem_total_gb"), p.get("mem_avail_gb")
    if unified:
        gpu_free = ma
        mem_frac = (1 - ma / mt) if mt and ma is not None else 1.0
    else:
        gpu_free = p["gpu_total_gb"] - p["gpu_used_gb"]
        mem_frac = p["gpu_used_gb"] / p["gpu_total_gb"] if p["gpu_total_gb"] else 1.0
    comp = {
        "cpu": min((p.get("load1") or 0) / (p.get("nproc") or 1), 2.0),
        "gpu_util": (p.get("gpu_util") or 0) / 100.0,
        "gpu_mem": mem_frac,
        "ram": (1 - ma / mt) if mt and ma is not None else 1.0,
        "gpu_apps": min(p.get("gpu_apps") or 0, 4),
        "owl_jobs": (p.get("owl_jobs") or 0) + (p.get("backend_jobs") or 0),
    }
    s = sum(w.get(k, 0) * v for k, v in comp.items()) + float(bias or 0)
    comp = {k: round(v, 3) for k, v in comp.items()}
    comp["gpu_free_gb"] = round(gpu_free, 1) if gpu_free is not None else None
    comp["unified_memory"] = unified
    if gpu_free is None or gpu_free < float(opts.get("min_gpu_free_gb", 6)):
        return None, comp, f"GPU free {gpu_free if gpu_free is None else round(gpu_free, 1)} GB < {opts.get('min_gpu_free_gb', 6)} GB"
    return round(s, 3), comp, None


def pick(scored: dict, opts: dict) -> str | None:
    """scored: {ref: score|None}. Lowest score; within tie_margin of the best -> earliest in opts.prefer."""
    ok = {r: s for r, s in scored.items() if s is not None}
    if not ok:
        return None
    best = min(ok.values())
    near = [r for r, s in ok.items() if s - best <= float(opts.get("tie_margin", 0.15))]
    pref = list(opts.get("prefer") or [])
    near.sort(key=lambda r: (pref.index(r) if r in pref else len(pref), ok[r]))
    return near[0]


class HostPool:
    def __init__(self, refs: list[str], profiles: dict, opts: dict | None = None, probe_fn=None):
        self.refs = list(refs)
        self.profiles = profiles                      # ref -> host profile dict (from cfg["hosts"])
        self.opts = {**DEFAULT_OPTS, **(opts or {})}
        self.probe_fn = probe_fn or self.ssh_probe    # (ref) -> dict (tests inject fakes)
        self.cond = threading.Condition()
        self.busy: dict[str, str] = {}                # ref -> job id holding it
        self.waiters: list[tuple] = []                # (created, jid) jobs waiting to CHOOSE a host, FIFO
        self.choosing: str | None = None              # job currently probing (one probe round at a time)

    def label(self, ref: str) -> str:
        p = self.profiles.get(ref) or {}
        return p.get("label_zh") or p.get("host") or ref

    def ref_for_host(self, host_alias: str | None) -> str | None:
        for r in self.refs:
            if (self.profiles.get(r) or {}).get("host") == host_alias:
                return r
        return None

    # ---------- probing ----------
    def ssh_probe(self, ref: str) -> dict:
        p = self.profiles.get(ref) or {}
        ct = int(self.opts.get("connect_timeout_s", 5))
        opts = ["-o", "BatchMode=yes", "-o", f"ConnectTimeout={ct}"]
        hops = list(p.get("via") or []) + [p.get("host")]
        cmd = PROBE_SH
        o = " ".join(shlex.quote(x) for x in opts)
        for hop in reversed(hops[1:]):
            cmd = f"ssh {o} {shlex.quote(hop)} {shlex.quote(cmd)}"
        t0 = time.time()
        try:
            r = subprocess.run(["ssh", *opts, hops[0], cmd], capture_output=True, text=True,
                               timeout=float(self.opts.get("probe_timeout_s", 15)))
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "probe timeout", "probe_s": round(time.time() - t0, 2)}
        if r.returncode != 0:
            return {"ok": False, "error": f"ssh exit {r.returncode}: {(r.stderr or '').strip()[-160:]}",
                    "probe_s": round(time.time() - t0, 2)}
        d = parse_probe(r.stdout)
        d.update(ok=True, probe_s=round(time.time() - t0, 2))
        return d

    def probe_all(self, refs: list[str]) -> dict:
        if not refs:
            return {}
        with ThreadPoolExecutor(max_workers=len(refs)) as ex:
            futs = {r: ex.submit(self.probe_fn, r) for r in refs}
            out = {}
            for r, f in futs.items():
                try:
                    out[r] = f.result()
                except Exception as e:  # noqa: BLE001
                    out[r] = {"ok": False, "error": repr(e)}
            return out

    def evaluate(self, refs: list[str]) -> dict:
        """probe + score -> {ref: {probe, score, comp, skip}} (busy counts of this backend added as backend_jobs)."""
        probes = self.probe_all(refs)
        res = {}
        for r in refs:
            p = dict(probes.get(r) or {"ok": False, "error": "no result"})
            p["backend_jobs"] = 1 if r in self.busy else 0
            s, comp, skip = score_probe(p, self.opts, (self.profiles.get(r) or {}).get("score_bias", 0.0))
            res[r] = {"probe": p, "score": s, "comp": comp, "skip": skip}
        return res

    @staticmethod
    def fmt_eval(ev: dict, label) -> str:
        parts = []
        for r, e in ev.items():
            p, c = e["probe"], e["comp"]
            if not p.get("ok"):
                parts.append(f"{label(r)}: UNREACHABLE ({p.get('error')})")
                continue
            gu = "N/A" if c.get("unified_memory") else f"{(p.get('gpu_used_gb') or 0):.1f}/{(p.get('gpu_total_gb') or 0):.1f}GB"
            parts.append(f"{label(r)}: load {p.get('load1')}/{int(p.get('nproc') or 0)} cpu={c.get('cpu')} "
                         f"gpu_util={p.get('gpu_util')}% gpu_mem={gu} gpu_free={c.get('gpu_free_gb')}GB "
                         f"apps={p.get('gpu_apps')} ram_free={(p.get('mem_avail_gb') or 0):.1f}/{(p.get('mem_total_gb') or 0):.1f}GB "
                         f"owl_jobs={c.get('owl_jobs')} probe={p.get('probe_s')}s -> "
                         + (f"score {e['score']}" if e["score"] is not None else f"SKIP ({e['skip']})"))
        return " | ".join(parts)

    def _why_zh(self, ev: dict) -> str:
        out = []
        for r, e in ev.items():
            if not e["probe"].get("ok"):
                out.append(f"{self.label(r)} 未連線")
            elif e["skip"]:
                g = e["comp"].get("gpu_free_gb")
                out.append(f"{self.label(r)} GPU 可用記憶體不足（{g} GB）" if g is not None else f"{self.label(r)} 無法使用")
        return "、".join(out)

    # ---------- reservation ----------
    def reserve_recorded(self, ref: str, jid: str, status_cb, cancelled, log) -> None:
        """Resume: hold the job's recorded host (never re-choose). Waits while another job of this backend holds it."""
        from .pipeline import JobCancelled
        said = False
        with self.cond:
            while self.busy.get(ref) not in (None, jid):
                if cancelled():
                    raise JobCancelled()
                if not said:
                    log(f"vision host: resume on recorded host {ref}; waiting, held by {self.busy.get(ref)}")
                    status_cb(f"等待影像推論主機 {self.label(ref)}（本例的中間檔在這台，需沿用）")
                    said = True
                self.cond.wait(2)
            self.busy[ref] = jid
        log(f"vision host: re-attached to recorded host {ref} ({self.label(ref)}) - not re-chosen")

    def acquire(self, jid: str, created: float, status_cb, cancelled, log) -> tuple[str, dict]:
        """Choose + reserve the least-busy usable free host for job jid. Blocks (FIFO among waiting jobs) until one is
        usable; status_cb(text) gets the user-facing (zh) waiting message. -> (ref, evaluation)."""
        from .pipeline import JobCancelled, wait_or_cancel  # noqa: F401
        with self.cond:
            if jid not in [w[1] for w in self.waiters]:
                self.waiters.append((created or 0, jid))
                self.waiters.sort()
        last_msg = None
        try:
            while True:
                if cancelled():
                    raise JobCancelled()
                with self.cond:
                    free = [r for r in self.refs if r not in self.busy]
                    ahead = [w[1] for w in self.waiters].index(jid)
                    if ahead or not free or self.choosing not in (None, jid):
                        msg = (f"排隊等待影像推論主機（前面還有 {ahead} 件）" if ahead else
                               "影像推論主機都在處理其他分析，排隊中")
                        if msg != last_msg:
                            status_cb(msg)
                            last_msg = msg
                        self.cond.wait(2)
                        continue
                    self.choosing = jid                 # exclusive probe round (an earlier job arriving now waits)
                try:
                    ev = self.evaluate(free)
                finally:
                    with self.cond:
                        self.choosing = None
                        self.cond.notify_all()
                log("vision host probe: " + self.fmt_eval(ev, self.label))
                with self.cond:                         # a resume may have taken a probed host meanwhile
                    choice = pick({r: e["score"] for r, e in ev.items() if r not in self.busy}, self.opts)
                    if choice and choice not in self.busy:
                        self.busy[choice] = jid
                        self.waiters = [w for w in self.waiters if w[1] != jid]
                        self.cond.notify_all()
                        others = {r: e["score"] for r, e in ev.items() if r != choice and r not in self.busy}
                        held = {r: j for r, j in self.busy.items() if r != choice}
                        why = (f"only free host (others held by own jobs: {held})" if not others and held else
                               "only host in pool" if not others else
                               "only usable host" if all(s is None for s in others.values()) else
                               "lowest score" if all(s is None or s - ev[choice]["score"] > float(self.opts.get("tie_margin", 0.15))
                                                     for s in others.values())
                               else f"tie within {self.opts.get('tie_margin')} -> preferred host")
                        log(f"vision host chosen: {choice} ({self.label(choice)}), score {ev[choice]['score']}, reason: {why}"
                            + (f"; busy (own jobs): {dict(self.busy)}" if len(self.busy) > 1 else ""))
                        return choice, {"chosen": choice, "reason": why, "at": time.time(),
                                        "scores": {r: e["score"] for r, e in ev.items()},
                                        "skips": {r: e["skip"] for r, e in ev.items() if e["skip"]},
                                        "comp": {r: e["comp"] for r, e in ev.items()}}
                    if any(r in self.busy for r in ev):  # a probed host was taken meanwhile: re-check at once
                        continue
                    retry = float(self.opts.get("retry_s", 30))
                    why = self._why_zh(ev)
                    status_cb(f"等待影像推論主機：{why or '暫時無法使用'}；{int(retry)} 秒後重試")
                    last_msg = None
                    log(f"vision host: none usable ({why}); retry in {retry:.0f}s")
                    end = time.time() + retry
                    while time.time() < end:            # woken early when one of our jobs releases a host
                        if cancelled():
                            raise JobCancelled()
                        n_busy = len(self.busy)
                        self.cond.wait(min(2.0, max(0.05, end - time.time())))
                        if len(self.busy) < n_busy:
                            break
        finally:
            with self.cond:
                self.waiters = [w for w in self.waiters if w[1] != jid]
                self.cond.notify_all()

    def release(self, ref: str | None, jid: str) -> bool:
        with self.cond:
            if ref and self.busy.get(ref) == jid:
                del self.busy[ref]
                self.cond.notify_all()
                return True
            return False

    def snapshot(self) -> dict:
        with self.cond:
            return {"busy": dict(self.busy), "waiting": [w[1] for w in self.waiters]}
