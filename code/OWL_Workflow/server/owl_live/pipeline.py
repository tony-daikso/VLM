"""Pipeline runner abstraction.

A job runs the fixed stage list STAGES in order. Each stage is configured (runner_config.json) as
  - "local"  : a Python callable  fn(job_dir: Path, ctx: dict, **opts) -> None   (updates ctx, writes files)
  - "mock"   : same as local, but the callable lives in owl_live.mock_stages and the stage is flagged mock
  - "remote" : RemoteStage — rsync inputs to <host>:<remote_dir>/<job_id>/in, run a command over ssh,
               rsync <remote_dir>/<job_id>/out back into the job dir, then optionally a local "merge" callable.

Job dir layout (server/jobs/<job_id>/):
  job.json   persistent state (status, stages, timings, ctx)
  input/     uploaded raw files (NIfTI, or DICOM files / extracted zip)
  work/      intermediate files (never served)
  out/       the viewer contract, served at /live/<job_id>/ (same as cases/<id>/)

ctx keys whose name starts with "_" are runtime-only and are not persisted:
  ctx["_progress"](text)   live detail line for the UI
  ctx["_state"](dict)      structured remote state (e.g. {"scheduler":"slurm","state":"PENDING","slurm_job_id":..})
  ctx["_log"](text)        append to work/pipeline.log
  ctx["_resume"]           the stage's last remote state after a server restart (re-attach to a Slurm job)
  ctx["_substep"](k, n, step, t=None)   sub-step k of n started (live progress bar; label from substep_label)
  ctx["_substeps"](steps, end=None)     replace the whole sub-step list [{k, n, step, t}] (remote log probe)
  ctx["_cancelled"]()      True once the user stopped the job (POST /api/jobs/<id>/cancel); long waits check it and
                           raise JobCancelled (RemoteStage polls also kill the remote run: kill_remote)
  ctx["detail"]            (set by the stage) final one-line summary shown under the step

Stages flagged "async": true (the report stage) run in a second worker AFTER the synchronous stages:
the job becomes "results_ready" (findings + attention viewable) while the async stage is still queued/running.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

STAGES = ["preprocess", "segmentation", "features", "classification", "attention", "report"]
STAGE_ZH = {
    "preprocess": "讀取影像",
    "segmentation": "器官分割",
    "features": "器官視窗特徵（OWL）",
    "classification": "14 項疾病判讀",
    "attention": "注意力定位",
    "report": "報告草稿生成",
}

# ---- sub-step progress (remote stage_cli prints `##PROGRESS k/n step t=<epoch>` into stage_<name>.log) ----
DEFAULT_EXPECTED_S = {"preprocess": 2, "segmentation": 50, "features": 300, "classification": 70, "attention": 60, "report": 40}
STAGE_SHORT_ZH = {"preprocess": "讀取影像", "segmentation": "器官分割", "features": "特徵擷取",
                  "classification": "疾病判讀", "attention": "注意力定位", "report": "報告生成"}
SUBSTEP_ZH = {
    "ingest": "讀取影像與序列", "base": "TotalSegmentator 器官分割", "export_units": "輸出器官單元",
    "units": "器官單元特徵（OWL）", "fracture": "骨折模型", "measure": "器官量測", "pillar": "Pillar-0 分級線索",
    "score": "疾病模型推論", "cues": "報告線索", "report_inputs": "整理報告輸入", "assemble": "組合判讀結果",
    "cam": "計算注意力圖", "resample": "對齊影像網格",
}
DISEASE_ZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除", "splenomegaly": "脾腫大",
              "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "hydronephrosis": "腎水腫",
              "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥狀硬化", "osteopenia": "骨質減少",
              "fracture": "骨折", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
              "free_air": "腹腔游離氣體"}


def substep_zh(step: str) -> str:
    if step.startswith("feat:"):
        d = step[5:]
        return f"{DISEASE_ZH.get(d, d)}特徵"
    return SUBSTEP_ZH.get(step, step)


def substep_label(stage: str, step: str, k: int, n: int) -> str:
    """e.g. 「特徵擷取 3/9：骨折模型」"""
    return f"{STAGE_SHORT_ZH.get(stage, STAGE_ZH.get(stage, stage))} {k}/{n}：{substep_zh(step)}"


def parse_progress_lines(lines, skew: float = 0.0):
    """`##PROGRESS k/n step t=<epoch>` / `##PROGRESS_END t=<epoch>` lines -> (steps [{k,n,step,t}], end_t|None).
    Remote timestamps are shifted by skew (local clock - remote clock). Unparseable lines are ignored."""
    steps, end = [], None
    for ln in lines:
        parts = ln.strip().split()
        if not parts:
            continue
        t = None
        for p in parts[1:]:
            if p.startswith("t="):
                try:
                    t = round(float(p[2:]) + skew, 2)
                except ValueError:
                    pass
        if parts[0] == "##PROGRESS_END":
            end = t
            continue
        if parts[0] != "##PROGRESS" or len(parts) < 3 or "/" not in parts[1]:
            continue
        try:
            k, n = (int(x) for x in parts[1].split("/", 1))
        except ValueError:
            continue
        if steps and k <= steps[-1]["k"]:          # a relaunch restarted the numbering: keep the latest run only
            steps, end = [], None
        steps.append({"k": k, "n": n, "step": parts[2], "t": t})
    return steps, end


class StageError(Exception):
    """A stage failure with a user-facing (Chinese) message and optional technical detail."""

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail


class JobCancelled(Exception):
    """Raised inside a stage when the job was stopped by the user (the worker marks the stage 「已停止」)."""


def cancel_check(ctx: dict) -> None:
    """Raise JobCancelled when the job was stopped (for local / mock stages between their own steps)."""
    fn = ctx.get("_cancelled")
    if fn and fn():
        raise JobCancelled()


def wait_or_cancel(seconds: float, cancelled=None, step: float = 0.5) -> None:
    """time.sleep(seconds) in short slices; raises JobCancelled as soon as cancelled() is true."""
    end = time.time() + max(0.0, seconds)
    while True:
        if cancelled and cancelled():
            raise JobCancelled()
        rest = end - time.time()
        if rest <= 0:
            return
        time.sleep(min(step, rest))


# remote job dirs that delete_remote_dir may remove: <remote_dir ending in /jobs>/LIVE-<...> only
REMOTE_JOB_ID_RE = re.compile(r"^LIVE-[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")
SLURM_ID_RE = re.compile(r"^[0-9]+(_[0-9]+)?$")


def resolve(spec: str):
    """'module:function' -> callable. Bare 'function' resolves inside owl_live.mock_stages."""
    mod, _, fn = spec.rpartition(":")
    return getattr(importlib.import_module(mod or "owl_live.mock_stages"), fn)


class Stage:
    kind = "base"

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.cfg = cfg
        self.fatal = bool(cfg.get("fatal", True))
        self.is_async = bool(cfg.get("async", False))   # runs after results are ready, in a separate worker
        self.mock = bool(cfg.get("mock", False))
        self.offline_message = cfg.get("offline_message") or f"{STAGE_ZH.get(name, name)}伺服器未連線"

    def describe(self) -> dict:
        return {"kind": self.kind, "mock": self.mock, "host": self.cfg.get("host"), "async": self.is_async}

    def run(self, job_dir: Path, ctx: dict) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class LocalStage(Stage):
    kind = "local"

    def __init__(self, name, cfg):
        super().__init__(name, cfg)
        self.fn = resolve(cfg["fn"])
        self.opts = dict(cfg.get("opts") or {})

    def run(self, job_dir, ctx):
        self.fn(job_dir, ctx, **self.opts)


class MockStage(LocalStage):
    kind = "mock"

    def __init__(self, name, cfg):
        cfg = dict(cfg, mock=True)
        cfg.setdefault("fn", f"owl_live.mock_stages:{name}")
        super().__init__(name, cfg)


class RemoteStage(Stage):
    """Generic ssh/rsync stage (no connection is made until a job actually runs it). Config keys:
      host           ssh host alias of the machine that runs the work (from ~/.ssh/config)
      via            optional list of hop aliases, e.g. ["sparks"] -> `ssh sparks ssh nano5b ...`
                     (nested ssh, so the hop's own ControlMaster / OTP session to the target is reused;
                     we never prompt for credentials: BatchMode=yes on every hop)
      remote_dir     base dir on the host (under the user's Tony folder); job dir = <remote_dir>/<job_id>
      command        shell command template run in <remote_job_dir> on the host; placeholders {job_id}
                     {remote_job_dir} {in_dir} {out_dir} {dataset} {remote_dir}
      scheduler      "none" (default: run command over ssh and wait) or "slurm" (sbatch --wrap the
                     command, poll squeue/sacct every poll_s; state is reported live as PENDING/RUNNING/...)
      sbatch_args    e.g. "-p dev --gres=gpu:1"      poll_s  default 20      timeout_s  default 3600 (none) / 86400 (slurm)
      prepare        optional "module:fn" run locally BEFORE the push (e.g. write work/report_prompt.jsonl)
      inputs         job-dir-relative files/dirs pushed into <remote_job_dir>/in/ (default ["out/ct.nii.gz"])
      pull_to        job-dir-relative destination for <remote_job_dir>/out/ (default "out")
      merge          optional "module:fn" run locally after the pull: fn(job_dir, ctx, **merge_opts)
      ssh_opts       ssh options for every hop (default BatchMode=yes, ConnectTimeout=10, ServerAliveInterval=15,
                     ServerAliveCountMax=4)
      connect_retries / retry_wait_s   retries (exp. back-off) of ssh/rsync connection failures (default 4 / 10 s)
      scheduler none: the command runs DETACHED on the host (setsid nohup; <remote_job_dir>/stage_<name>.pid
                     .status .exit .log .launches), polled every poll_s (default 5) over short ssh calls;
                     offline only after offline_grace_s (default 600) without contact. After a server restart the
                     stage re-attaches to a still-running (or finished) remote run instead of launching a duplicate.
      control_check  true -> preflight `ssh -O check <first hop>` (needs an existing ControlMaster)
      offline_message user-facing message when the host cannot be reached (e.g. 「報告伺服器未連線」)
      dry_run        true -> only log the commands, then run "fallback" (a local/mock fn) if given
    """
    kind = "remote"

    def __init__(self, name, cfg):
        super().__init__(name, cfg)
        for k in ("host", "remote_dir", "command"):
            if not cfg.get(k):
                raise ValueError(f"remote stage {name}: missing '{k}'")
        self.host = cfg["host"]
        self.via = list(cfg.get("via") or [])
        self.remote_dir = cfg["remote_dir"].rstrip("/")
        self.ssh_opts = list(cfg.get("ssh_opts") or ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                                     "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"])
        self.retries = int(cfg.get("connect_retries", 4))          # extra attempts after an ssh/rsync 255
        self.retry_wait = float(cfg.get("retry_wait_s", 10))       # first back-off, doubles each time
        self.offline_grace = float(cfg.get("offline_grace_s", 600))  # detached poll: tolerate this long without contact
        self.scheduler = cfg.get("scheduler", "none")
        self.dry_run = bool(cfg.get("dry_run", False))
        if self.dry_run and cfg.get("fallback"):
            self.mock = True
        self.label = cfg.get("label_zh") or self.host   # user-facing host name (「CT-rate」/「Spark」)
        self.host_ref = cfg.get("_host_ref")             # hosts.<ref> this stage was built from (None: inline host)

    def describe(self):
        return {**super().describe(), "via": self.via or None, "scheduler": self.scheduler}

    # --- command builders (nested ssh through the hops) ---
    def ssh_cmd(self, remote_cmd: str) -> list[str]:
        opts = " ".join(shlex.quote(o) for o in self.ssh_opts)
        hops = self.via + [self.host]
        cmd = remote_cmd
        for hop in reversed(hops[1:]):
            cmd = f"ssh {opts} {shlex.quote(hop)} {shlex.quote(cmd)}"
        return ["ssh", *self.ssh_opts, hops[0], cmd]

    def rsync_rsh(self) -> str:
        opts = " ".join(shlex.quote(o) for o in self.ssh_opts)
        return " ".join(["ssh", opts] + [f"{shlex.quote(h)} ssh {opts}" for h in self.via])

    def _exec(self, cmd, log, timeout, offline=False, quiet=False):
        if not quiet:
            log("$ " + " ".join(shlex.quote(c) for c in cmd))
        if self.dry_run:
            return ""
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise StageError(self.offline_message if offline else f"{STAGE_ZH.get(self.name, self.name)}逾時",
                             f"timeout after {timeout}s: {cmd[0]}")
        if p.returncode != 0:
            tail = (p.stderr or p.stdout or "").strip()[-1500:]
            if offline or p.returncode == 255:          # 255 = ssh connection failure
                raise StageError(self.offline_message, tail)
            raise StageError(f"{STAGE_ZH.get(self.name, self.name)}遠端執行失敗（代碼 {p.returncode}）", tail)
        return p.stdout

    def _exec_retry(self, cmd, log, timeout, quiet=False):
        """Connection-level call (ssh/rsync): retry with back-off on connection failure before declaring offline."""
        wait = self.retry_wait
        for k in range(self.retries + 1):
            try:
                return self._exec(cmd, log, timeout, offline=True, quiet=quiet and k == 0)
            except StageError as e:
                if e.message != self.offline_message or k == self.retries:
                    raise
                log(f"connection failed (attempt {k + 1}/{self.retries + 1}), retry in {wait:.0f}s: {(e.detail or '')[-200:]}")
                time.sleep(wait)
                wait *= 2

    def run(self, job_dir, ctx):
        job_id = ctx["job_id"]
        log = ctx.get("_log") or (lambda s: None)
        progress = ctx.get("_progress") or (lambda s: None)
        set_state = ctx.get("_state") or (lambda d: None)
        resume = ctx.get("_resume") or {}
        cancelled = ctx.get("_cancelled") or (lambda: False)
        rjob = f"{self.remote_dir}/{job_id}"
        fmt = dict(job_id=job_id, remote_job_dir=rjob, in_dir=f"{rjob}/in", out_dir=f"{rjob}/out",
                   dataset=ctx.get("dataset", ""), remote_dir=self.remote_dir)
        fmt.update({k: v for k, v in (self.cfg.get("vars") or {}).items() if k not in fmt})   # host vars, e.g. {code_dir}
        q = shlex.quote
        progress(f"連線 {' → '.join(self.via + [self.label])}…")
        if self.cfg.get("control_check"):
            self._exec_retry(["ssh", "-O", "check", (self.via or [self.host])[0]], log, 15)
        self._exec_retry(self.ssh_cmd("true"), log, 30)
        slurm_id = resume.get("slurm_job_id") if self.scheduler == "slurm" else None
        attach = None
        if self.scheduler != "slurm":                   # an earlier detached run of this stage (server restart)?
            attach = self._detached_probe(rjob, log)
            if attach and attach["state"] in ("RUNNING", "EXITED"):
                log(f"re-attach to existing detached run: {attach}")
            else:
                attach = None
        if not slurm_id and not attach:                 # fresh run
            if self.cfg.get("prepare"):
                resolve(self.cfg["prepare"])(job_dir, ctx, **(self.cfg.get("prepare_opts") or {}))
            self._exec_retry(self.ssh_cmd(f"mkdir -p {q(rjob)}/in {q(rjob)}/out"), log, 60)
            progress("上傳輸入資料…")
            for rel in self.cfg.get("inputs") or ["out/ct.nii.gz"]:
                src = job_dir / rel
                if not src.exists() and not self.dry_run:
                    raise StageError(f"缺少輸入檔 {rel}")
                s = str(src) + ("/" if src.is_dir() else "")
                self._exec_retry(["rsync", "-az", "-e", self.rsync_rsh(), s, f"{self.host}:{rjob}/in/"], log, 1800)
        command = self.cfg["command"].format(**fmt)
        if cancelled() and not slurm_id and not attach:  # stopped during the upload: never launch
            raise JobCancelled()
        if self.scheduler == "slurm":
            self._run_slurm(rjob, command, slurm_id, log, progress, set_state, cancelled)
        else:
            self._run_detached(rjob, command, attach, log, progress, set_state, ctx.get("_substeps"), cancelled)
        progress("下載結果…")
        dst = job_dir / self.cfg.get("pull_to", "out")
        dst.mkdir(parents=True, exist_ok=True)
        self._exec_retry(["rsync", "-az", "-e", self.rsync_rsh(), f"{self.host}:{rjob}/out/", str(dst) + "/"], log, 1800)
        if self.dry_run and self.cfg.get("fallback"):
            log("dry_run: running fallback " + self.cfg["fallback"])
            resolve(self.cfg["fallback"])(job_dir, ctx, **(self.cfg.get("fallback_opts") or {}))
            return
        if self.cfg.get("merge"):
            resolve(self.cfg["merge"])(job_dir, ctx, **(self.cfg.get("merge_opts") or {}))
        ctx.setdefault("detail", f"完成（{self.label}）")

    # --- scheduler "none": detached run + short polls (survives ssh drops and server restarts) ---
    # remote files in <remote_job_dir>/: stage_<name>.pid  .status (running|exited)  .exit (code)  .log  .launches
    def _detached_probe(self, rjob, log, quiet=False) -> dict | None:
        """{'state': RUNNING|EXITED|LOST|NONE, 'pid', 'exit', 'progress': [lines], 'remote_now'} from the remote status
        files (None in dry_run). The ##PROGRESS lines of stage_<name>.log and the remote clock come back in the same
        ssh round-trip (logs without PROGRESS lines simply give an empty list)."""
        if self.dry_run:
            return None
        n, q = self.name, shlex.quote
        probe = (f"cd {q(rjob)} 2>/dev/null || {{ echo NONE; exit 0; }}; "
                 f"if [ -f stage_{n}.exit ]; then echo EXITED $(cat stage_{n}.exit); "
                 f"elif [ -f stage_{n}.pid ] && kill -0 $(cat stage_{n}.pid) 2>/dev/null; then echo RUNNING $(cat stage_{n}.pid); "
                 f"elif [ -f stage_{n}.pid ]; then echo LOST $(cat stage_{n}.pid); else echo NONE; fi; "
                 f"echo NOW $(date +%s.%N 2>/dev/null || date +%s); "
                 f"[ -f stage_{n}.log ] && grep -a '^##PROGRESS' stage_{n}.log 2>/dev/null | tail -n 200; true")
        lines = self._exec_retry(self.ssh_cmd(probe), log, 60, quiet=quiet).strip().splitlines()
        out = lines[0].split() if lines else []
        st = out[0] if out else "NONE"
        d = {"state": st, "progress": [ln for ln in lines[1:] if ln.startswith("##PROGRESS")]}
        for ln in lines[1:]:
            if ln.startswith("NOW "):
                try:
                    d["remote_now"] = float(ln.split()[1])
                except (IndexError, ValueError):
                    pass
        if st == "EXITED":
            d["exit"] = int(out[1]) if len(out) > 1 and out[1].lstrip("-").isdigit() else -1
        elif st in ("RUNNING", "LOST") and len(out) > 1:
            d["pid"] = out[1]
        return d

    def _report_substeps(self, probe: dict | None, substeps, t_local: float):
        if not substeps or not probe or not probe.get("progress"):
            return
        skew = t_local - probe["remote_now"] if probe.get("remote_now") else 0.0
        steps, end = parse_progress_lines(probe["progress"], skew)
        if steps:
            substeps(steps, end)

    def _run_detached(self, rjob, command, attach, log, progress, set_state, substeps=None, cancelled=None):
        n, q = self.name, shlex.quote
        if not attach:
            inner = (f"echo $$ > stage_{n}.pid; echo running > stage_{n}.status; "
                     f"( {command} ) > stage_{n}.log 2>&1; ec=$?; "
                     f"echo $ec > stage_{n}.exit.tmp && mv stage_{n}.exit.tmp stage_{n}.exit; echo exited > stage_{n}.status")
            launch = (f"cd {q(rjob)} && rm -f stage_{n}.exit stage_{n}.pid stage_{n}.status && "
                      f"date '+%F %T launch' >> stage_{n}.launches && "
                      f"(setsid nohup bash -c {q(inner)} > /dev/null 2>&1 < /dev/null &) && "
                      f"for i in 1 2 3 4 5 6 7 8 9 10; do [ -s stage_{n}.pid ] && break; sleep 0.3; done; cat stage_{n}.pid")
            pid = self._exec_retry(self.ssh_cmd(launch), log, 60).strip()
            log(f"detached remote run started, pid {pid}")
            attach = {"state": "RUNNING", "pid": pid}
        set_state({"scheduler": "none", "detached": True, "state": "RUNNING", "remote_pid": attach.get("pid"), "host": self.host})
        progress(f"遠端執行中（{self.label}）…")
        if self.dry_run:
            return
        t0, poll = time.time(), float(self.cfg.get("poll_s", 5))
        timeout = float(self.cfg.get("timeout_s", 3600))
        last_ok = time.time()
        if attach.get("progress") is not None:          # re-attached: show the progress it already made
            self._report_substeps(attach, substeps, time.time())
        while attach["state"] == "RUNNING":
            try:
                wait_or_cancel(poll, cancelled)
            except JobCancelled:
                log("job stopped by user: killing the detached remote run")
                self.kill_remote(rjob.rsplit("/", 1)[-1], {"remote_pid": attach.get("pid")}, log)
                raise
            try:
                attach = self._detached_probe(rjob, log, quiet=True)
                last_ok = time.time()
                self._report_substeps(attach, substeps, last_ok)
            except StageError as e:
                if e.message != self.offline_message:
                    raise
                if time.time() - last_ok > self.offline_grace:
                    raise StageError(self.offline_message, f"no contact for {self.offline_grace:.0f}s while polling; "
                                     f"remote run may still be going in {rjob} (stage_{n}.log)")
                progress(f"遠端執行中（{self.label}，連線不穩，重試中…）")
                continue
            if time.time() - t0 > timeout:
                raise StageError(f"{STAGE_ZH.get(self.name, self.name)}逾時", f"> {timeout:.0f}s; see {rjob}/stage_{n}.log")
        set_state({"scheduler": "none", "detached": True, "state": attach["state"], "exit": attach.get("exit"), "host": self.host})
        if attach["state"] == "EXITED" and attach.get("exit") == 0:
            return
        tail = self._exec_retry(self.ssh_cmd(f"tail -c 1500 {q(rjob)}/stage_{n}.log 2>/dev/null || true"), log, 60)
        if attach["state"] == "LOST":
            raise StageError(f"{STAGE_ZH.get(self.name, self.name)}遠端程序意外中止", tail)
        raise StageError(f"{STAGE_ZH.get(self.name, self.name)}遠端執行失敗（代碼 {attach.get('exit')}）", tail)

    def _run_slurm(self, rjob, command, slurm_id, log, progress, set_state, cancelled=None):
        q = shlex.quote
        if not slurm_id:
            sub = (f"cd {q(rjob)} && sbatch --parsable -J owl_{q(rjob.rsplit('/', 1)[-1])} -o out/slurm-%j.log "
                   f"{self.cfg.get('sbatch_args', '')} --wrap {q(command)}")
            out = self._exec(self.ssh_cmd(sub), log, 120, offline=False)
            slurm_id = (out.strip().split(";")[0] or "dry-run") if not self.dry_run else "dry-run"
        set_state({"scheduler": "slurm", "slurm_job_id": slurm_id, "state": "SUBMITTED", "host": self.host})
        if self.dry_run:
            return
        t0, poll = time.time(), float(self.cfg.get("poll_s", 20))
        timeout = float(self.cfg.get("timeout_s", 86400))
        last = None
        while True:
            if cancelled and cancelled():
                log(f"job stopped by user: scancel {slurm_id}")
                self.kill_remote(rjob.rsplit("/", 1)[-1], {"slurm_job_id": slurm_id}, log)
                raise JobCancelled()
            st = self._exec(self.ssh_cmd(f"squeue -h -j {q(slurm_id)} -o %T 2>/dev/null || true"), log, 60, offline=True).strip()
            if not st:
                st = self._exec(self.ssh_cmd(f"sacct -n -X -P -j {q(slurm_id)} -o State 2>/dev/null | head -1"), log, 60, offline=True).strip()
            st = (st.split() or ["UNKNOWN"])[0].upper()
            if st != last:
                set_state({"scheduler": "slurm", "slurm_job_id": slurm_id, "state": st, "host": self.host})
                progress({"PENDING": "排隊中", "RUNNING": "執行中", "CONFIGURING": "配置中"}.get(st, st) + f"（Slurm {slurm_id}）")
                last = st
            if st.startswith("COMPLETED"):
                return
            if st.split("+")[0] in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"):
                raise StageError(f"{STAGE_ZH.get(self.name, self.name)}失敗（Slurm {st}）", f"see {rjob}/out/slurm-{slurm_id}.log")
            if time.time() - t0 > timeout:
                raise StageError(f"{STAGE_ZH.get(self.name, self.name)}逾時（Slurm {st}）")
            try:
                wait_or_cancel(poll, cancelled)
            except JobCancelled:
                continue                                # next iteration scancels


    # --- stop / delete (best effort; callers log the returned text) ---
    def kill_remote(self, job_id: str, remote: dict | None, log) -> str:
        """Stop this stage's remote run of job_id. Slurm: scancel <id> (and, by job name owl_<job_id>, a job whose id
        was never recorded). Detached: kill the session / process group of stage_<name>.pid (pkill -TERM -s <pid>,
        else kill -TERM -<pid>, else kill <pid>) unless stage_<name>.exit says it already finished. Never raises."""
        q, n = shlex.quote, self.name
        if not re.match(r"^[A-Za-z0-9_-]{1,80}$", job_id or ""):
            return "skip: bad job id"
        rjob = f"{self.remote_dir}/{job_id}"
        remote = remote or {}
        if self.scheduler == "slurm":
            sid = str(remote.get("slurm_job_id") or "")
            parts = []
            if SLURM_ID_RE.match(sid):
                parts.append(f"scancel {q(sid)} && echo scancel_ok_{sid} || echo scancel_failed_{sid}")
            parts.append(f"scancel -u \"$USER\" -n {q('owl_' + job_id)} && echo scancel_name_ok || echo scancel_name_failed")
            cmd = "; ".join(parts)
        else:
            cmd = (f"cd {q(rjob)} 2>/dev/null || {{ echo no_job_dir; exit 0; }}; touch stage_{n}.cancelled; "
                   f"p=$(cat stage_{n}.pid 2>/dev/null); case \"$p\" in ''|*[!0-9]*) echo no_pid; exit 0;; esac; "
                   f"if [ -f stage_{n}.exit ]; then echo already_exited_$p; exit 0; fi; "
                   f"if pkill -TERM -s \"$p\" 2>/dev/null; then echo killed_session_$p; "
                   f"elif kill -TERM -- -\"$p\" 2>/dev/null; then echo killed_pgrp_$p; "
                   f"elif kill \"$p\" 2>/dev/null; then echo killed_pid_$p; else echo not_running_$p; fi")
        try:
            out = self._exec(self.ssh_cmd(cmd), log, 60, offline=True)
            res = (out or ("dry_run" if self.dry_run else "")).strip().replace("\n", "; ")
        except StageError as e:
            res = f"failed: {e.message} {(e.detail or '')[-300:]}".strip()
        except Exception as e:  # noqa: BLE001
            res = f"failed: {e!r}"
        log(f"stop {n} on {self.host}: {res}")
        return res

    def delete_remote_dir(self, job_id: str, log) -> str:
        """rm -rf <remote_dir>/<job_id> on the host, only for remote_dir .../jobs and job ids LIVE-<date>-<time>-<hex>.
        Never raises."""
        rd = self.remote_dir
        if not REMOTE_JOB_ID_RE.match(job_id or ""):
            return f"skip: job id {job_id!r} is not LIVE-…"
        if not rd.startswith("/") or rd.rsplit("/", 1)[-1] != "jobs" or ".." in rd.split("/") or len(rd.strip("/").split("/")) < 2 \
                or not re.match(r"^[A-Za-z0-9_./-]+$", rd):
            return f"skip: remote_dir {rd!r} is not an absolute …/jobs dir"
        target = f"{rd}/{job_id}"
        try:
            out = self._exec(self.ssh_cmd(f"rm -rf -- {shlex.quote(target)} && echo removed {shlex.quote(target)}"), log, 300, offline=True)
            res = (out or ("dry_run" if self.dry_run else "")).strip()
        except StageError as e:
            res = f"failed: {e.message} {(e.detail or '')[-300:]}".strip()
        except Exception as e:  # noqa: BLE001
            res = f"failed: {e!r}"
        log(f"delete {self.host}:{target}: {res}")
        return res


class PooledRemoteStage(Stage):
    """A remote stage that can run on any host of a HostPool (config: "host_pool": [host refs] instead of host_ref).
    The job's host is chosen ONCE (jobs.JobStore, when its first pooled stage starts) and recorded in job["vision_host"];
    every pooled stage of that job then runs on that host (intermediate files live there): member(ref) is the
    RemoteStage built from {**hosts[ref], **stage cfg}. The command may use host vars, e.g. "bash {code_dir}/bin/...".
    """
    kind = "remote"

    def __init__(self, name, cfg, pool, hosts):
        super().__init__(name, cfg)
        self.pool = pool
        self._hosts = hosts
        self._base = {k: v for k, v in cfg.items() if k != "host_pool"}
        self.members = {ref: self._build(ref) for ref in pool.refs}
        self.scheduler = "none"

    def _build(self, ref):
        if ref not in self._hosts:
            raise ValueError(f"stage {self.name}: host_pool ref {ref!r} not in hosts")
        return RemoteStage(self.name, {**self._hosts[ref], **self._base, "_host_ref": ref})

    def member(self, ref: str) -> RemoteStage:
        if ref not in self.members:                  # recorded host no longer in the pool, but still a known host profile
            self.members[ref] = self._build(ref)
        return self.members[ref]

    def describe(self):
        return {**super().describe(), "host": None, "host_pool": [self.pool.label(r) for r in self.pool.refs],
                "via": None, "scheduler": "none"}

    def run(self, job_dir, ctx):                     # normally jobs.py calls member(ref).run directly
        ref = ctx.get("vision_host")
        if not ref:
            raise StageError("尚未指定影像推論主機")
        self.member(ref).run(job_dir, ctx)


KINDS = {"local": LocalStage, "mock": MockStage, "remote": RemoteStage}


def load_config(path: Path | None = None) -> dict:
    path = Path(path or os.environ.get("OWL_RUNNER_CONFIG") or Path(__file__).resolve().parent.parent / "runner_config.json")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    return cfg


def build_stages(cfg: dict, probe_fn=None) -> list[Stage]:
    """host_pool (list of host refs) -> PooledRemoteStage sharing ONE HostPool per distinct ref list (so the vision
    stages of all jobs reserve hosts in the same pool); host_ref -> single-host RemoteStage (backward compatible)."""
    from .hostpool import HostPool
    hosts = cfg.get("hosts") or {}
    pools: dict[tuple, HostPool] = {}
    out = []
    for name in STAGES:
        sc = dict((cfg.get("stages") or {}).get(name) or {"kind": "mock"})
        if sc.get("host_pool") and sc.get("kind", "mock") == "remote":
            refs = tuple(sc["host_pool"])
            for r in refs:
                if r not in hosts:
                    raise ValueError(f"stage {name}: host_pool ref {r!r} not in hosts")
            if refs not in pools:
                pools[refs] = HostPool(list(refs), hosts, cfg.get("host_pool_opts") or {}, probe_fn=probe_fn)
            out.append(PooledRemoteStage(name, sc, pools[refs], hosts))
            continue
        if sc.get("host_ref"):                      # per-stage host profile (vision host vs report host)
            sc = {**hosts[sc["host_ref"]], **sc, "_host_ref": sc["host_ref"]}
        out.append(KINDS[sc.get("kind", "mock")](name, sc))
    return out


def stage_pools(stages: list[Stage]) -> list:
    """distinct HostPools used by the stages (in stage order)."""
    seen = []
    for s in stages:
        if isinstance(s, PooledRemoteStage) and s.pool not in seen:
            seen.append(s.pool)
    return seen


def now() -> float:
    return round(time.time(), 3)
