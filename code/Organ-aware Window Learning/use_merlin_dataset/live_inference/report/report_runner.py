#!/usr/bin/env python3
"""Live report stage, host-agnostic runner: report_prompt.jsonl -> GPU host -> report_raw.jsonl (+ timing.json).

Modes (hosts in report_hosts.json, or --hosts FILE):
  slurm  (nano5b): upload the prompt -> `sbatch report.sh in out` -> poll squeue / sacct (>= 30 s, NCHC rule) -> fetch.
         Reached only through the existing ControlMaster on the hop (`ssh sparks ssh nano5b ...`, BatchMode=yes: never
         prompts). If the master is down the runner stops with OfflineError: the user must re-login
         (`ssh -t sparks ssh nano5b`, password + OTP). Credentials are never asked for or stored.
  plain  (future GPU server): `ssh <host> "bash report.sh in out"` on the host's own GPU, synchronous.
  local  : report.sh on this machine (a GPU box running the backend itself).
One job per request, short time limit, the job exits when generation is written: no idle GPU reservation.

The nano5b side needs: <root>/code/report (this folder, synced), <root>/models/T_unit_gt_pil (LoRA + manifest.json),
Lingshu-7B base, env m4tr. `--sync-code` pushes this folder (code only) before the run.
usage: python report_runner.py --host nano5b --prompt job/work/report_prompt.jsonl --out job/work/report_out \
           [--job-id ID] [--time 00:15:00] [--batch 8] [--sync-code]
       python report_runner.py --host nano5b --check        (connection / master check only)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_HOSTS = HERE / "report_hosts.json"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
TERMINAL_BAD = ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE")


class OfflineError(RuntimeError):
    """the GPU host cannot be reached without an interactive login (ControlMaster down / network)."""


class JobError(RuntimeError):
    pass


class Host:
    def __init__(self, name, cfg):
        self.name, self.cfg = name, cfg
        self.mode = cfg.get("mode", "slurm")
        self.hops = list(cfg.get("via") or []) + ([cfg["host"]] if cfg.get("host") else [])
        self.root = cfg["root"].rstrip("/")

    def argv(self, remote_cmd):
        """nested ssh through the hops (each hop reuses its own ControlMaster to the next)."""
        if self.mode == "local":
            return ["bash", "-c", remote_cmd]
        cmd = remote_cmd
        o = " ".join(SSH_OPTS)
        for hop in reversed(self.hops[1:]):
            cmd = f"ssh {o} {shlex.quote(hop)} {shlex.quote(cmd)}"
        return ["ssh", *SSH_OPTS, self.hops[0], cmd]

    def run(self, remote_cmd, timeout=120, stdin=None, check=True):
        try:
            p = subprocess.run(self.argv(remote_cmd), input=stdin, capture_output=True, timeout=timeout,
                               text=not isinstance(stdin, bytes))
        except subprocess.TimeoutExpired:
            raise OfflineError(f"{self.name}: timeout after {timeout}s")
        if p.returncode == 255:
            raise OfflineError(f"{self.name}: ssh failed: {str(p.stderr)[-400:]}")
        if check and p.returncode != 0:
            raise JobError(f"{self.name}: rc {p.returncode}: {str(p.stderr or p.stdout)[-800:]}")
        return p.stdout

    def check(self):
        """the ControlMaster on the hop must exist; never triggers an interactive login (BatchMode)."""
        if self.mode == "local":
            return "local"
        mc = self.cfg.get("master_check")            # e.g. ["sparks", "nano5b"]: `ssh sparks ssh -O check nano5b`
        if mc:
            hop, tgt = mc
            p = subprocess.run(["ssh", *SSH_OPTS, hop, f"ssh -O check {shlex.quote(tgt)}"], capture_output=True,
                               text=True, timeout=30)
            if p.returncode != 0:
                raise OfflineError(f"{tgt} ControlMaster on {hop} is down ({(p.stderr or '').strip()[-200:]}); "
                                   f"user must re-login: ssh -t {hop} ssh {tgt}")
        return self.run("hostname", timeout=60).strip()


def load_hosts(path):
    return json.loads(Path(path).read_text())["hosts"]


def sync_code(h):
    """push this folder (code only: *.py, *.sh, *.json, m4src/) to <root>/code/report via a tar stream."""
    files = [p.relative_to(HERE) for p in sorted(HERE.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".sh", ".json", "")]
    tar = subprocess.run(["tar", "-C", str(HERE), "-cf", "-", *map(str, files)], capture_output=True, check=True).stdout
    h.run(f"mkdir -p {h.root}/code/report && tar -C {h.root}/code/report -xf -", timeout=300, stdin=tar)


def _ts(s):
    try:
        return dt.datetime.fromisoformat(s).timestamp()
    except (TypeError, ValueError):
        return None


def run_report(host, prompt, out_dir, job_id=None, time_limit=None, batch=None, poll_s=None, timeout_s=None,
               hosts_file=DEFAULT_HOSTS, on_state=None, log=print):
    """-> timing dict (+ local paths). Writes <out_dir>/report_raw.jsonl, timing.json."""
    cfg = load_hosts(hosts_file)[host]
    h = Host(host, cfg)
    on_state = on_state or (lambda d: None)
    T = {"host": host, "mode": h.mode}
    t0 = time.time()
    h.check()
    T["connect_s"] = round(time.time() - t0, 2)
    job_id = job_id or Path(prompt).resolve().parent.parent.name or f"job{int(t0)}"
    rjob = f"{h.root}/jobs/{job_id}"
    q = shlex.quote
    h.run(f"mkdir -p {q(rjob)}/in {q(rjob)}/out && cat > {q(rjob)}/in/report_prompt.jsonl", timeout=120,
          stdin=Path(prompt).read_text(encoding="utf-8"))
    T["upload_s"] = round(time.time() - t0 - T["connect_s"], 2)
    env = " ".join(f"{k}={q(str(v))}" for k, v in {**(cfg.get("env") or {}), **({"OWL_BATCH": batch} if batch else {})}.items())
    sh = f"{h.root}/code/report/report.sh"
    inp, outp = f"{rjob}/in/report_prompt.jsonl", f"{rjob}/out"
    if h.mode == "slurm":
        args = cfg.get("sbatch_args", "")
        if time_limit:
            args += f" -t {time_limit}"
        exp = f"--export=ALL,{','.join(f'{k}={v}' for k, v in (cfg.get('env') or {}).items())}" if cfg.get("env") else ""
        if batch:
            exp = (exp + f",OWL_BATCH={batch}") if exp else f"--export=ALL,OWL_BATCH={batch}"
        sub = f"cd {q(rjob)} && sbatch --parsable -J owl_rep_{q(job_id)[:40]} -o out/slurm-%j.log {args} {exp} {q(sh)} {q(inp)} {q(outp)}"
        jid = h.run(sub, timeout=120).strip().split(";")[0]
        T["slurm_job_id"] = jid
        T["submitted"] = time.time()
        on_state({"state": "SUBMITTED", "slurm_job_id": jid})
        log(f"[runner] submitted {jid} on {host}")
        poll = max(float(poll_s or cfg.get("poll_s", 30)), 30.0)
        deadline = time.time() + float(timeout_s or cfg.get("timeout_s", 3600))
        last, st = None, ""
        while True:
            st = h.run(f"squeue -h -j {q(jid)} -o %T 2>/dev/null || true", timeout=60).strip()
            if not st:
                st = h.run(f"sacct -n -X -P -j {q(jid)} -o State 2>/dev/null | head -1", timeout=60).strip()
            st = (st.split() or ["UNKNOWN"])[0].upper()
            if st != last:
                on_state({"state": st, "slurm_job_id": jid})
                log(f"[runner] {jid} {st}")
                last = st
            if st.startswith("COMPLETED"):
                break
            if st.split("+")[0] in TERMINAL_BAD:
                tail = h.run(f"tail -20 {q(rjob)}/out/slurm-{jid}.log 2>/dev/null", timeout=60, check=False)
                raise JobError(f"slurm {jid} {st}: {tail[-800:]}")
            if time.time() > deadline:
                h.run(f"scancel {q(jid)}", timeout=60, check=False)       # never leave a paid job behind
                raise JobError(f"slurm {jid} timed out in state {st}; cancelled")
            time.sleep(poll)
        acct = h.run(f"sacct -n -X -P -j {q(jid)} -o Submit,Start,End,Elapsed,NodeList", timeout=60).strip().split("|")
        T.update(sacct_submit=acct[0], sacct_start=acct[1], sacct_end=acct[2], sacct_elapsed=acct[3], node=acct[4])
        s0, s1 = _ts(acct[0]), _ts(acct[1])
        T["queue_wait_s"] = (s1 - s0) if s0 and s1 else None
    else:
        on_state({"state": "RUNNING"})
        h.run(f"{env} bash {q(sh)} {q(inp)} {q(outp)}", timeout=int(timeout_s or cfg.get("timeout_s", 1800)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("report_raw.jsonl", "timing.json"):
        (out / f).write_text(h.run(f"cat {q(outp)}/{f}", timeout=120), encoding="utf-8")
    rt = json.loads((out / "timing.json").read_text())
    if rt.get("rc", 0) != 0:
        raise JobError(f"report.sh rc {rt.get('rc')}")
    T["remote"] = rt
    T["wall_s"] = round(time.time() - t0, 2)
    (out / "runner_timing.json").write_text(json.dumps(T, indent=1))
    on_state({"state": "DONE"})
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="nano5b")
    ap.add_argument("--hosts", default=str(DEFAULT_HOSTS))
    ap.add_argument("--prompt")
    ap.add_argument("--out")
    ap.add_argument("--job-id")
    ap.add_argument("--time", dest="time_limit")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--poll", type=float)
    ap.add_argument("--sync-code", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    h = Host(a.host, load_hosts(a.hosts)[a.host])
    try:
        print("[runner] host ok:", h.check())
        if a.sync_code:
            sync_code(h)
            print("[runner] code synced to", h.root + "/code/report")
        if a.check:
            return
        if not (a.prompt and a.out):
            ap.error("--prompt and --out required")
        T = run_report(a.host, a.prompt, a.out, a.job_id, a.time_limit, a.batch, a.poll, hosts_file=a.hosts)
        print(json.dumps(T, indent=1))
    except OfflineError as e:
        print(f"[runner] OFFLINE: {e}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
