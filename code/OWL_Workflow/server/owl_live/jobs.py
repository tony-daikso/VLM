"""Persistent job store + single background worker.

State lives in server/jobs/<id>/job.json (atomic writes). On start-up every job that was "queued" or
"running" is re-queued; stages already "done" are kept (their ctx is persisted), the interrupted stage
re-runs from scratch.

Single instance: a jobs dir is owned by one server process at a time (InstanceLock: fcntl.flock on
<jobs>/.server.lock holding {pid, port}; the kernel releases it when the process dies). Each job also
records its owner {pid, host}; on start-up a non-terminal job is resumed only if its owner is dead
(defence in depth against an older server without the lock still running on the same dir).

Stop: POST /api/jobs/<id>/cancel -> JobStore.cancel(): status "cancelled" (terminal, never resumed). The worker checks
the flag between stages, local/mock stages and RemoteStage polls check it while they wait; the remote run is killed
best-effort (detached: process session of stage_<name>.pid; Slurm: scancel). A job whose owner process is dead
(orphan) is simply marked cancelled + remote kill; a job owned by another live owl_live server is refused
(OwnedElsewhere -> 409). DELETE of a terminal job also removes <remote_dir>/<job_id> on every remote host it used
(LIVE-… under …/jobs only; background thread, logged to <jobs>/.remote_cleanup.log).

Vision host pool (stages with "host_pool", see hostpool.py): when a job's first pooled stage (segmentation) starts,
the job reserves the least-busy usable host (job["vision_host"] = host ref, "vision_host_zh" = 「CT-rate」/「Spark」);
all its pooled stages run there; the reservation is released when the job's synchronous part ends. There are as many
synchronous workers as hosts in the largest pool (config "sync_workers" overrides), so with 2 free hosts 2 jobs run
their vision stages in parallel, never 2 on the same host. Resume / stop / delete use the recorded host only.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
import socket
import queue
import re
import secrets
import shutil
import statistics
import threading
import time
import traceback
from pathlib import Path

from . import pipeline as P
from .mock_stages import write_json

TERMINAL = {"done", "partial", "error", "cancelled"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def _clean(j: dict) -> dict:
    """Copy of a job without runtime-only ctx entries (keys starting with '_', e.g. callbacks)."""
    out = dict(j)
    out["ctx"] = {k: v for k, v in (j.get("ctx") or {}).items() if not k.startswith("_")}
    return copy.deepcopy(out)


def _substep_durations(pr: dict, ended: float) -> dict:
    """{step: seconds} from consecutive sub-step start times; the last one ends at ##PROGRESS_END (or stage end)."""
    steps = [x for x in pr.get("steps") or [] if x.get("t") is not None]
    out = {}
    for a, b in zip(steps, steps[1:] + [{"t": pr.get("end") or ended}]):
        d = (b.get("t") or ended) - a["t"]
        if d >= 0:
            out[a["step"]] = round(d, 2)
    return out


class AlreadyRunning(RuntimeError):
    def __init__(self, info: dict, path: Path):
        self.info, self.path = info, path
        port = info.get("port")
        super().__init__(
            f"此 jobs 資料夾已有 OWL 後端在執行（pid {info.get('pid', '?')}"
            + (f"，http://127.0.0.1:{port}/" if port else "") + f"）：{path.parent}\n"
            "請直接使用那個伺服器，或先關閉它再啟動；若要另開測試實例，請用 OWL_JOBS_DIR 指到別的資料夾。")


class OwnedElsewhere(RuntimeError):
    """The job belongs to another running owl_live backend on this machine (cancel refused)."""

    def __init__(self, pid):
        self.pid = pid
        super().__init__(f"這個分析由另一個執行中的 OWL 後端（pid {pid}）負責，無法從這裡停止；"
                         "請到那個後端的工作站頁面停止，或先關閉那個後端後再試。")


class NotStoppable(RuntimeError):
    pass


class InstanceLock:
    """Exclusive, non-blocking flock on <root>/.server.lock; contents = {pid, port, host, started}."""

    def __init__(self, root: Path, port: int | None = None):
        self.path = Path(root) / ".server.lock"
        self.port = port
        self.fh = None

    @staticmethod
    def read(root: Path) -> dict:
        try:
            return json.loads((Path(root) / ".server.lock").read_text(encoding="utf-8") or "{}")
        except (OSError, ValueError):
            return {}

    def acquire(self) -> "InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise AlreadyRunning(self.read(self.path.parent), self.path)
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "port": self.port, "host": socket.gethostname(), "started": P.now()}))
        fh.flush()
        self.fh = fh                                   # keep open for the process lifetime
        return self


def pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def other_servers() -> list[int]:
    """pids of other owl_live.main processes on this machine (for jobs written by a pre-lock server)."""
    import subprocess
    try:
        out = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return []
    pids = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if "owl_live.main" in cmd and pid.isdigit() and int(pid) != os.getpid():
            pids.append(int(pid))
    return pids


def owner() -> dict:
    return {"pid": os.getpid(), "host": socket.gethostname()}


def new_job_id() -> str:
    return "LIVE-" + time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


class JobStore:
    def __init__(self, root: Path, config: dict, instance_lock: InstanceLock | None = None, probe_fn=None):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.instance_lock = instance_lock or InstanceLock(root).acquire()   # raises AlreadyRunning
        self.config = config
        self.stages = P.build_stages(config, probe_fn=probe_fn)
        self.pools = P.stage_pools(self.stages)
        self.n_sync = int(config.get("sync_workers") or max([len(p.refs) for p in self.pools] or [1]))
        self.lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.versions: dict[str, int] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self.aq: queue.Queue[str] = queue.Queue()
        self.cancelled: set[str] = set()                # stop requested (also: status == "cancelled")
        self._held: dict[str, list] = {}                # jid -> [(HostPool, ref)] reserved by the job's sync part
        self._load()
        self.workers = [threading.Thread(target=self._work, name=f"owl-worker-{k}", daemon=True) for k in range(self.n_sync)]
        self.worker = self.workers[0]
        self.aworker = threading.Thread(target=self._work_async, name="owl-async-worker", daemon=True)
        for w in self.workers:
            w.start()
        self.aworker.start()

    # ---------- persistence ----------
    def _load(self):
        requeue, arequeue = [], []
        others = None
        for jf in sorted(self.root.glob("*/job.json")):
            try:
                j = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            jid = j.get("id")
            if not jid or not ID_RE.match(jid):
                continue
            if j.get("status") in ("queued", "running", "results_ready"):
                own = j.get("owner") or {}
                if own.get("pid") and own.get("pid") != os.getpid() and own.get("host") in (None, socket.gethostname()) \
                        and pid_alive(own["pid"]):
                    # another (lock-less, older) server process still owns it: leave it alone
                    j.setdefault("notes", []).append(f"skipped resume at {P.now()}: owner pid {own['pid']} alive")
                    self.jobs[jid] = j
                    self.versions[jid] = 0
                    continue
                if not own.get("pid"):
                    # written by a pre-lock server that records no owner: resume only if no other server runs
                    others = other_servers() if others is None else others
                    if others:
                        j.setdefault("notes", []).append(f"skipped resume at {P.now()}: no owner recorded and other "
                                                         f"owl_live server(s) running {others}")
                        self.jobs[jid] = j
                        self.versions[jid] = 0
                        continue
                j["owner"] = owner()
                for s in j.get("stages", []):
                    if s.get("status") == "running":   # interrupted: re-run (async remote stage re-attaches via s["remote"])
                        s.update(status="queued" if s.get("async") else "pending", started=None, ended=None, elapsed_s=None)
                        s.setdefault("notes", []).append("server restarted during this stage; re-run")
                if j["status"] == "results_ready":
                    arequeue.append((j.get("created", 0), jid))
                else:
                    j["status"] = "queued"
                    requeue.append((j.get("created", 0), jid))
                j.pop("host_wait", None)                # re-reserved (recorded host) or re-chosen when it runs again
                j["restarts"] = j.get("restarts", 0) + 1
            self.jobs[jid] = j
            self.versions[jid] = 0
        for _, jid in sorted(requeue):
            self._save(jid)
            self.q.put(jid)
        for _, jid in sorted(arequeue):
            self._save(jid)
            self.aq.put(jid)

    def _save(self, jid):
        j = self.jobs.get(jid)
        if j is None:                                   # deleted meanwhile (e.g. a stopped job's worker winding down)
            return
        j["updated"] = P.now()
        write_json(self.root / jid / "job.json", _clean(j))
        self.versions[jid] = self.versions.get(jid, 0) + 1

    def job_dir(self, jid) -> Path:
        return self.root / jid

    # ---------- API ----------
    def create(self, jid: str, ctx: dict) -> dict:
        with self.lock:
            j = {
                "id": jid,
                "status": "queued",
                "created": P.now(), "started": None, "ended": None, "updated": None,
                "dataset": ctx.get("dataset"),
                "input": {k: ctx.get(k) for k in ("input_kind", "input_name", "n_files", "bytes")},
                "mock": any(s.mock for s in self.stages),
                "runner_config": Path(self.config["_path"]).name,
                "current_stage": None,
                "owner": owner(),
                "stages": [{"name": s.name, "name_zh": P.STAGE_ZH[s.name], "status": "pending", **s.describe(),
                            "fatal": s.fatal, "started": None, "ended": None, "elapsed_s": None,
                            "detail": "", "error": None} for s in self.stages],
                "error": None, "warnings": [],
                "ctx": ctx,
            }
            self.jobs[jid] = j
            self._save(jid)
            self.q.put(jid)
            return _clean(j)

    def get(self, jid) -> dict | None:
        with self.lock:
            j = self.jobs.get(jid)
            return _clean(j) if j else None

    def version(self, jid) -> int:
        with self.lock:
            return self.versions.get(jid, -1)

    def list(self) -> list[dict]:
        with self.lock:
            return [_clean(j) for j in sorted(self.jobs.values(), key=lambda j: j.get("created", 0), reverse=True)]

    def queue_position(self, jid) -> int | None:
        with self.lock:
            waiting = sorted((j["created"], j["id"]) for j in self.jobs.values() if j["status"] == "queued")
            ids = [i for _, i in waiting]
            return ids.index(jid) if jid in ids else None

    def stage_stats(self, host: str | None = None) -> dict:
        """Expected duration per stage = median elapsed_s of finished (status done) stages of non-mock jobs, else the
        default; plus per-sub-step medians (substep_s, from the ##PROGRESS timestamps). Stages that were re-attached
        after a server restart are skipped (their elapsed_s only covers part of the run).
        host (ssh alias, e.g. "sparks"): remote stages are timed from runs on that host only, when there is at least one
        (Spark ~3.5 min vs CT-rate ~12-15 min per case); otherwise all hosts."""
        per: dict[str, list[float]] = {n: [] for n in P.STAGES}
        sub: dict[str, dict[str, list[float]]] = {n: {} for n in P.STAGES}
        hper: dict[str, list[float]] = {n: [] for n in P.STAGES}
        hsub: dict[str, dict[str, list[float]]] = {n: {} for n in P.STAGES}
        with self.lock:
            for j in self.jobs.values():
                if j.get("mock"):
                    continue
                for s in j.get("stages") or []:
                    name = s.get("name")
                    if name not in per or s.get("status") != "done" or s.get("mock") or s.get("elapsed_s") is None:
                        continue
                    if any("server restarted" in str(x) for x in s.get("notes") or []):
                        continue
                    same = host is not None and s.get("host") == host
                    for P_, S_ in ((per, sub),) + (((hper, hsub),) if same else ()):
                        P_[name].append(float(s["elapsed_s"]))
                        for step, d in (s.get("substep_s") or {}).items():
                            if isinstance(d, (int, float)) and d >= 0:
                                S_[name].setdefault(step, []).append(float(d))
        if host is not None:
            for n in P.STAGES:
                if hper[n]:
                    per[n], sub[n] = hper[n], hsub[n]
        out = {"expected_s": {}, "n": {}, "source": {}, "substeps_s": {}, "defaults_s": dict(P.DEFAULT_EXPECTED_S)}
        for n in P.STAGES:
            v = per[n]
            out["n"][n] = len(v)
            out["source"][n] = "median" if v else "default"
            out["expected_s"][n] = round(statistics.median(v), 1) if v else float(P.DEFAULT_EXPECTED_S.get(n, 60))
            out["substeps_s"][n] = {k: round(statistics.median(x), 2) for k, x in sub[n].items() if x}
        return out

    def is_cancelled(self, jid) -> bool:
        with self.lock:
            j = self.jobs.get(jid)
            return jid in self.cancelled or j is None or j.get("status") == "cancelled"

    def _remote_log(self, jid):
        """log function for remote kill / cleanup: <jobs>/<id>/work/pipeline.log if it still exists, plus
        <jobs>/.remote_cleanup.log (survives the deletion of the job dir)."""
        def log(msg):
            for f, line in ((self.root / jid / "work" / "pipeline.log", time.strftime("%H:%M:%S ") + msg),
                            (self.root / ".remote_cleanup.log", time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{jid}] {msg}")):
                try:
                    if f.parent.is_dir():
                        with open(f, "a", encoding="utf-8") as fh:
                            fh.write(line + "\n")
                except OSError:
                    pass
        return log

    # ---------- vision host (pool) ----------
    def _pool_ref(self, j: dict, i: int) -> str | None:
        """host ref the pooled stage i of job j runs / ran on: job["vision_host"], else (job from before the pool) the
        pool member whose ssh alias matches the stage's recorded host."""
        stage = self.stages[i]
        if not isinstance(stage, P.PooledRemoteStage):
            return None
        if j.get("vision_host"):
            return j["vision_host"]
        st = (j.get("stages") or [{}] * (i + 1))[i]
        alias = st.get("host") or (st.get("remote") or {}).get("host")
        return stage.pool.ref_for_host(alias) if alias else None

    def concrete(self, j: dict, i: int):
        """the stage object that actually runs stage i of job j (RemoteStage member for a pooled stage; None if a pooled
        stage has no host yet)."""
        stage = self.stages[i]
        if isinstance(stage, P.PooledRemoteStage):
            ref = self._pool_ref(j, i)
            return stage.member(ref) if ref else None
        return stage

    def _set_vision_host(self, jid, j, ref, pool, info=None):
        with self.lock:
            m = next(s.member(ref) for s in self.stages if isinstance(s, P.PooledRemoteStage) and s.pool is pool)
            j["vision_host"] = ref
            j["vision_host_zh"] = pool.label(ref)
            j["vision_host_alias"] = m.host
            if info:
                j["vision_host_choice"] = info
            j.pop("host_wait", None)
            for s, st in zip(self.stages, j["stages"]):
                if isinstance(s, P.PooledRemoteStage) and s.pool is pool:
                    st["host"] = m.host
                    st["host_zh"] = pool.label(ref)
                    if st.get("status") == "pending" and (st.get("detail") or "").startswith(("排隊", "等待", "影像推論主機")):
                        st["detail"] = ""
            j["ctx"]["vision_host"] = ref
            j["ctx"]["vision_host_zh"] = pool.label(ref)
            j["ctx"]["vision_gpu_zh"] = (self.config.get("hosts") or {}).get(ref, {}).get("gpu_zh") or pool.label(ref)
            self._save(jid)

    def _take_vision_host(self, j, jid, i, stage, log) -> bool:
        """reserve the job's host in stage.pool (choose it if the job has none yet). False = stopped while waiting."""
        pool = stage.pool

        def status_cb(msg):
            with self.lock:
                j["host_wait"] = {"message": msg, "since": (j.get("host_wait") or {}).get("since") or P.now()}
                j["stages"][i]["detail"] = msg
                self._save(jid)

        cancelled = lambda: self.is_cancelled(jid)    # noqa: E731
        try:
            ref = self._pool_ref(j, i) or next((self._pool_ref(j, k) for k, s in enumerate(self.stages)
                                                if isinstance(s, P.PooledRemoteStage) and s.pool is pool and self._pool_ref(j, k)), None)
            if ref:
                pool.reserve_recorded(ref, jid, status_cb, cancelled, log)
                self._set_vision_host(jid, j, ref, pool)
            else:
                ref, info = pool.acquire(jid, j.get("created") or 0, status_cb, cancelled, log)
                self._set_vision_host(jid, j, ref, pool, info)
        except P.JobCancelled:
            log("job stopped by user while waiting for a vision host")
            with self.lock:
                j.pop("host_wait", None)
                self._save(jid)
            return False
        self._held.setdefault(jid, []).append((pool, ref))
        return True

    def _release_hosts(self, jid, log=None):
        for pool, ref in self._held.pop(jid, []):
            if pool.release(ref, jid) and log:
                log(f"vision host released: {ref}")

    def owner_state(self, j: dict) -> str:
        """'self' | 'other' (another live owl_live server on this machine) | 'orphan' (owner dead / unknown)."""
        own = j.get("owner") or {}
        pid = own.get("pid")
        if pid == os.getpid():
            return "self"
        if own.get("host") not in (None, socket.gethostname()):
            return "orphan"                             # cannot check another machine; jobs dirs are local
        if pid:
            return "other" if pid_alive(pid) and int(pid) in other_servers() else "orphan"
        return "other" if other_servers() else "orphan"   # pre-lock job without owner: same rule as _load

    def cancel(self, jid) -> dict:
        """Stop a non-terminal job. Returns the cleaned job. Raises KeyError (unknown), NotStoppable (already ended,
        message in Chinese) or OwnedElsewhere. Idempotent for an already cancelled job."""
        with self.lock:
            j = self.jobs.get(jid)
            snap = copy.deepcopy(j.get("owner")) if j else None
        who = self.owner_state({"owner": snap}) if j else None     # may run `ps`: outside the lock
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                raise KeyError(jid)
            if j["status"] == "cancelled":
                return _clean(j)
            if j["status"] in TERMINAL:
                raise NotStoppable("這個分析已經結束，不需要停止")
            if j.get("owner") != snap:
                who = self.owner_state(j)
            if who == "other":
                raise OwnedElsewhere((j.get("owner") or {}).get("pid") or "?")
            now = P.now()
            kills = []                                  # (stage index, remote state) whose remote run may be alive
            for i, st in enumerate(j.get("stages") or []):
                if st.get("status") == "running" or (st.get("status") in ("queued", "pending") and st.get("remote")):
                    if i < len(self.stages) and self.stages[i].name == st.get("name") \
                            and isinstance(self.concrete(j, i), P.RemoteStage):   # pooled: the job's recorded host
                        kills.append((i, dict(st.get("remote") or {})))
                if st.get("status") == "running":
                    st.update(status="cancelled", ended=now, detail="已停止",
                              elapsed_s=round(now - st["started"], 2) if st.get("started") else None)
                elif st.get("status") in ("pending", "queued"):
                    st["status"] = "skipped"
            prev = j["status"]
            self.cancelled.add(jid)
            j.update(status="cancelled", ended=now, current_stage=None,
                     cancel={"at": now, "from_status": prev, "orphan": who == "orphan", "by_pid": os.getpid(),
                             "remote": {self.stages[i].name: "pending" for i, _ in kills}})
            j.setdefault("notes", []).append(f"stopped by user at {now} (was {prev}{', orphaned job' if who == 'orphan' else ''})")
            try:
                self._finalize(jid)                     # results_ready -> case.json live block says cancelled
            except Exception:  # noqa: BLE001
                pass
            self._save(jid)
            out = _clean(j)
        log = self._remote_log(jid)
        log(f"job stopped by user (was {prev}, owner {who})")
        if kills:
            threading.Thread(target=self._kill_remote, args=(jid, kills, log), name=f"owl-stop-{jid}", daemon=True).start()
        return out

    def _kill_remote(self, jid, kills, log):
        for i, remote in kills:
            with self.lock:
                j = self.jobs.get(jid)
                stage = self.concrete(j, i) if j else None
            if stage is None:
                continue
            res = stage.kill_remote(jid, remote, log)       # never raises
            with self.lock:
                j = self.jobs.get(jid)
                if j and isinstance(j.get("cancel"), dict):
                    j["cancel"].setdefault("remote", {})[stage.name] = res
                    self._save(jid)

    def delete(self, jid) -> bool:
        with self.lock:
            j = self.jobs.get(jid)
            if not j or j["status"] not in TERMINAL:
                return False
            remote = []                                 # remote stages that touched the host: their job dir goes too
            seen = set()
            for i, st in enumerate(j.get("stages") or []):
                if i >= len(self.stages) or st.get("kind") != "remote" or st.get("status") in ("pending", "skipped", None):
                    continue
                stage = self.concrete(j, i)             # pooled stage: the job's recorded vision host
                if not isinstance(stage, P.RemoteStage) or stage.name != st.get("name") or st.get("host") not in (None, stage.host):
                    continue
                key = (tuple(stage.via), stage.host, stage.remote_dir)
                if key not in seen:
                    seen.add(key)
                    remote.append(stage)
            del self.jobs[jid]
            self.cancelled.discard(jid)
            shutil.rmtree(self.root / jid, ignore_errors=True)
        if remote:
            log = self._remote_log(jid)
            threading.Thread(target=lambda: [s.delete_remote_dir(jid, log) for s in remote],
                             name=f"owl-rmremote-{jid}", daemon=True).start()
        return True

    # ---------- workers ----------
    # main worker: synchronous stages (one job at a time). async worker: stages flagged "async" (report),
    # so a slow Slurm queue never blocks the next upload's vision stages.
    def _work(self):
        self._loop(self.q, async_part=False)

    def _work_async(self):
        self._loop(self.aq, async_part=True)

    def _loop(self, q, async_part):
        while True:
            jid = q.get()
            try:
                self._run(jid, async_part)
            except Exception as e:  # noqa: BLE001 - never kill a worker
                with self.lock:
                    j = self.jobs.get(jid)
                    if j and j.get("status") != "cancelled":
                        j.update(status="error", ended=P.now(), error={"message": "伺服器內部錯誤", "detail": repr(e)})
                        self._save(jid)

    def _run(self, jid, async_part):
        with self.lock:
            j = self.jobs.get(jid)
            want = "results_ready" if async_part else "queued"
            if not j or j["status"] != want:
                return
            if (j.get("owner") or {}).get("pid") not in (None, os.getpid()):
                return                                  # claimed by another process
            j["owner"] = owner()
            if not async_part:
                j["status"] = "running"
                j["started"] = j["started"] or P.now()
            self._save(jid)
        jdir = self.job_dir(jid)
        logf = jdir / "work" / "pipeline.log"
        logf.parent.mkdir(parents=True, exist_ok=True)
        ctx = j["ctx"]

        def log(msg):
            with open(logf, "a", encoding="utf-8") as fh:
                fh.write(time.strftime("%H:%M:%S ") + msg + "\n")

        try:
            if not self._run_stages(j, jid, ctx, log, jdir, async_part):
                return
        finally:
            self._release_hosts(jid, log)               # sync part over (done / error / stopped): host free again
        with self.lock:
            if self.is_cancelled(jid):
                return
            pending_async = [s for s, st in zip(self.stages, j["stages"]) if s.is_async and st["status"] not in ("done", "failed_nonfatal")]
            if not async_part and pending_async:
                j.update(status="results_ready", results_ready_at=P.now(), current_stage=pending_async[0].name)
                for s, st in zip(self.stages, j["stages"]):
                    if s.is_async and st["status"] == "pending":
                        st["status"] = "queued"
                self._finalize(jid)
                self._save(jid)
                self.aq.put(jid)
                return
            j.update(status="partial" if j["warnings"] else "done", ended=P.now(), current_stage=None)
            self._finalize(jid)
            self._save(jid)

    def _run_stages(self, j, jid, ctx, log, jdir, async_part) -> bool:
        for i, stage in enumerate(self.stages):
            if stage.is_async != async_part:
                continue
            st = j["stages"][i]
            if st["status"] in ("done", "failed_nonfatal"):
                continue
            if self.is_cancelled(jid):
                log(f"job stopped by user: stage {stage.name} not started")
                return False
            if isinstance(stage, P.PooledRemoteStage):
                if not any(p is stage.pool for p, _ in self._held.get(jid, [])):
                    if not self._take_vision_host(j, jid, i, stage, log):
                        return False
                ref = next(r for p, r in self._held[jid] if p is stage.pool)
                ctx["vision_host"] = ref
                stage = stage.member(ref)
            if not self._run_stage(j, jid, i, stage, ctx, log, jdir):
                return False                            # fatal error, job ended
        return True

    def _run_stage(self, j, jid, i, stage, ctx, log, jdir) -> bool:
        st = j["stages"][i]
        with self.lock:
            resume = st.get("remote") if st.get("status") in ("pending", "queued") and st.get("remote") else None
            st.update(status="running", started=P.now(), ended=None, elapsed_s=None, detail="", error=None,
                      progress=None, substep_s=None)
            j["current_stage"] = stage.name
            self._save(jid)

        def progress(text):
            with self.lock:
                st["detail"] = text
                self._save(jid)

        def set_state(d):
            with self.lock:
                st["remote"] = {**(st.get("remote") or {}), **d, "at": P.now()}
                self._save(jid)

        steps_seen: list[dict] = []

        def push_steps(end=None):
            if not steps_seen:
                return
            cur = steps_seen[-1]
            pr = {"k": cur["k"], "n": cur["n"], "step": cur["step"],
                  "label": P.substep_label(stage.name, cur["step"], cur["k"], cur["n"]),
                  "step_started": cur.get("t"), "end": end,
                  "steps": [{"k": x["k"], "step": x["step"], "t": x.get("t")} for x in steps_seen]}
            with self.lock:
                if st.get("progress") == pr:
                    return
                st["progress"] = pr
                self._save(jid)

        def substep(k, n, step, t=None):
            steps_seen.append({"k": int(k), "n": int(n), "step": str(step), "t": t if t is not None else P.now()})
            push_steps()

        def substeps(lst, end=None):
            steps_seen[:] = [dict(x) for x in lst]
            push_steps(end)

        ctx.update(_progress=progress, _log=log, _state=set_state, _resume=resume, _substep=substep, _substeps=substeps,
                   _cancelled=lambda: self.is_cancelled(jid))
        ctx.pop("detail", None)
        log(f"stage {stage.name} ({stage.kind}{', mock' if stage.mock else ''}"
            f"{', host ' + str(getattr(stage, 'host', '')) if isinstance(stage, P.RemoteStage) else ''}) start")
        err = None
        try:
            stage.run(jdir, ctx)
        except P.JobCancelled:
            err = "cancelled"
        except P.StageError as e:
            err = {"message": e.message, "detail": e.detail}
        except Exception as e:  # noqa: BLE001
            err = {"message": f"{P.STAGE_ZH[stage.name]}失敗", "detail": "".join(traceback.format_exception_only(e)).strip()}
            log(traceback.format_exc())
        for k in ("_progress", "_log", "_state", "_resume", "_substep", "_substeps", "_cancelled"):
            ctx.pop(k, None)
        with self.lock:
            if err == "cancelled" or self.is_cancelled(jid):   # stopped by the user: never "done"/"error"
                ctx.pop("detail", None)
                st.update(status="cancelled", detail="已停止", ended=st.get("ended") or P.now())
                if st.get("started") and st.get("elapsed_s") is None:
                    st["elapsed_s"] = round(st["ended"] - st["started"], 2)
                for later in j["stages"][i + 1:]:
                    if later.get("status") in ("pending", "queued"):
                        later["status"] = "skipped"
                log(f"stage {stage.name} stopped by user")
                self._save(jid)
                return False
            st["ended"] = P.now()
            st["elapsed_s"] = round(st["ended"] - st["started"], 2)
            if err is None and st.get("progress"):
                st["substep_s"] = _substep_durations(st["progress"], st["ended"])
            st["detail"] = ctx.pop("detail", None) or st["detail"]
            if err is None:
                st["status"] = "done"
                log(f"stage {stage.name} done {st['elapsed_s']}s")
                self._save(jid)
                return True
            log(f"stage {stage.name} FAILED: {err}")
            st["error"] = err
            st["detail"] = err["message"]
            if stage.fatal:
                st["status"] = "error"
                for later in j["stages"][i + 1:]:
                    later["status"] = "skipped"
                j.update(status="error", ended=P.now(), error={"stage": stage.name, **err}, current_stage=None)
                self._save(jid)
                return False
            st["status"] = "failed_nonfatal"
            j["warnings"].append({"stage": stage.name, **err})
            self._save(jid)
            return True

    def _finalize(self, jid):
        """Stamp out/case.json with the live-job block (mock flags, timings, series, stage errors)."""
        j = self.jobs[jid]
        cj = self.job_dir(jid) / "out" / "case.json"
        if not cj.is_file():
            return
        case = json.loads(cj.read_text(encoding="utf-8"))
        case["mock"] = j["mock"]
        case["live"] = {
            "job_id": jid, "status": j["status"], "dataset": j["dataset"],
            "input": j["input"], "series": (j["ctx"].get("dicom") or {}).get("chosen"),
            "stages": [{k: s.get(k) for k in ("name", "name_zh", "status", "kind", "mock", "host", "host_zh", "elapsed_s", "detail", "error")}
                       for s in j["stages"]],
            "stage_errors": {w["stage"]: w["message"] for w in j["warnings"]},
            "vision_host": j.get("vision_host"), "vision_host_zh": j.get("vision_host_zh"),
            "total_s": round((j.get("ended") or P.now()) - (j["started"] or j["created"]), 2),
        }
        rep = case.setdefault("report", {})
        if "report" in case["live"]["stage_errors"]:
            rep["error"] = case["live"]["stage_errors"]["report"]
        rep["status"] = next((s["status"] for s in j["stages"] if s["name"] == "report"), None)
        write_json(cj, case)
