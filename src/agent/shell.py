"""Persistent shell session + background jobs for the terminal harness.

:class:`PersistentShell` keeps ONE shell process per turn so ``cd``,
environment variables, and shell functions persist across steps. Commands
are framed with a unique sentinel line carrying the exit code. On timeout
the session is respawned so a wedged foreground command cannot pollute
later steps.

:class:`JobManager` runs long commands in the background: ``start`` returns
immediately with a job id, ``poll`` returns new output since the last poll
plus a running flag. A reader thread drains each process so full pipes can
never deadlock the child.

No weights, no network. Blocking calls run in threads; wrap with
``asyncio.to_thread`` at the LangGraph boundary.
"""
import os
import queue
import subprocess
import threading
import time
import uuid

__all__ = ["PersistentShell", "JobManager", "JobInfo"]


def _powershell() -> str:
    """PowerShell executable name for this host.

    ..
    """
    return "powershell.exe"


def _shell_argv() -> list[str]:
    """Interactive shell argv for this host.

    ..
    """
    if os.name == "nt":
        return [_powershell(), "-NoLogo", "-NoProfile", "-Command", "-"]
    return ["bash", "--noprofile", "--norc", "-s"]


def _sentinel(token: str, remote_linux: bool = False) -> str:
    """Sentinel command that echoes the previous command's exit code.

    ..
    """
    if os.name == "nt" and not remote_linux:
        return (
            f'$__voicert_rc = if ($null -ne $LASTEXITCODE) '
            f'{{ $LASTEXITCODE }} elseif ($?) {{ 0 }} else {{ 1 }}; '
            f'Write-Output "__VOICE_{token}_$__voicert_rc __END"'
        )
    return f"echo __VOICE_{token}_$? __END"


def _prepare(command: str, remote_linux: bool = False) -> str:
    """Prefix a command with per-command state reset.

    ..
    """
    if os.name == "nt" and not remote_linux:
        return f"$global:LASTEXITCODE = $null\n{command}"
    return command


def _pwd_command(remote_linux: bool = False) -> str:
    """Command that prints the current directory.

    ..
    """
    if os.name == "nt" and not remote_linux:
        return "(Get-Location).Path"
    return "pwd"


def _job_popen(command: str, cwd: str) -> subprocess.Popen:
    """Launch one background job through the platform shell.

    ..
    """
    if os.name == "nt":
        return subprocess.Popen(
            [_powershell(), "-NoLogo", "-NoProfile", "-Command", command],
            cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1)
    return subprocess.Popen(
        command, shell=True, executable="/bin/bash", cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)


class JobInfo:
    """One background job (handle returned by :meth:`JobManager.start`)."""

    def __init__(self, job_id: str):
        self.job_id = job_id


class _Job:
    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.buf: list[str] = []
        self.offset = 0
        self._lock = threading.Lock()
        self._done = threading.Event()
        self.rc: int | None = None
        t = threading.Thread(target=self._drain, daemon=True)
        t.start()

    def _drain(self):
        try:
            for line in self.proc.stdout:
                with self._lock:
                    self.buf.append(line)
                    if len(self.buf) > 2000:
                        del self.buf[:len(self.buf) - 2000]
        except Exception:
            pass
        finally:
            try:
                self.rc = self.proc.wait(timeout=5)
            except Exception:
                self.rc = self.proc.returncode
            self._done.set()

    def poll(self) -> dict:
        with self._lock:
            new = "".join(self.buf[self.offset:])
            self.offset = len(self.buf)
        running = not self._done.is_set()
        return {"running": running, "rc": self.rc, "output": new}


class JobManager:
    """Start/poll/kill background shell commands."""

    def __init__(self, cwd: str = "."):
        self.cwd = os.path.abspath(cwd or ".")
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        self._seq = 0

    def start(self, command: str) -> str:
        """Launch; returns job id like ``job-1``. Never raises."""
        with self._lock:
            self._seq += 1
            jid = f"job-{self._seq}"
        try:
            proc = _job_popen(command, self.cwd)
        except Exception as exc:
            proc = None  # type: ignore
            job = _Job.__new__(_Job)
            job.proc, job.buf, job.offset = proc, [f"error: {exc}\n"], 0
            job._lock, job._done, job.rc = threading.Lock(), threading.Event(), 127
            job._done.set()
            with self._lock:
                self._jobs[jid] = job
            return jid
        with self._lock:
            self._jobs[jid] = _Job(proc)
        return jid

    def poll(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return {"running": False, "rc": None,
                    "output": f"error: unknown job {job_id}"}
        out = job.poll()
        out["job"] = job_id
        return out

    def kill(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.proc is None:
            return False
        try:
            job.proc.kill()
            return True
        except Exception:
            return False

    def close(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
            self._jobs.clear()
        for job in jobs:
            try:
                if job.proc is not None:
                    job.proc.kill()
            except Exception:
                pass


class PersistentShell:
    """One shell process reused across steps in a turn.

    ``exec`` sends the command plus a sentinel echo, then reads until the
    sentinel. ``cd``/``export``/functions persist. Timeout respawns the
    shell so later steps start clean.
    """

    REMOTE_LINUX = False

    def __init__(self, cwd: str = ".", timeout_s: float = 30.0):
        self.cwd = os.path.abspath(cwd or ".")
        self.timeout_s = float(timeout_s)
        self.jobs = self._make_jobs()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._spawn()

    def _make_jobs(self) -> "JobManager":
        """Job backend. Docker sessions override with container jobs."""
        return JobManager(cwd=self.cwd)

    def _spawn_argv(self) -> tuple[list, str | None]:
        """(argv, cwd) for the session process. Docker overrides argv."""
        return _shell_argv(), self.cwd

    def _drain_stdout(self, proc: subprocess.Popen, lines: queue.Queue) -> None:
        """Feed one process's stdout lines into its queue.

        ..
        """
        try:
            for line in proc.stdout:
                lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    def _spawn(self) -> None:
        old, self._proc = self._proc, None
        if old is not None:
            try:
                old.kill()
            except Exception:
                pass
        argv, cwd = self._spawn_argv()
        self._proc = subprocess.Popen(
            argv, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._lines = queue.Queue()
        threading.Thread(
            target=self._drain_stdout, args=(self._proc, self._lines),
            daemon=True).start()

    def _readline(self, deadline: float) -> str:
        """Read one line before the deadline; empty on timeout or EOF.

        ..
        """
        left = deadline - time.time()
        if left <= 0:
            return ""
        try:
            line = self._lines.get(timeout=left)
        except queue.Empty:
            return ""
        return "" if line is None else str(line)

    def _run_once(self, command: str, token: str, deadline: float) -> tuple[str, int | bool]:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(
            _prepare(command, self.REMOTE_LINUX) + "\n")
        self._proc.stdin.write(_sentinel(token, self.REMOTE_LINUX) + "\n")
        try:
            self._proc.stdin.flush()
        except Exception as exc:
            return f"error: shell write failed: {exc}", False
        out: list[str] = []
        marker = f"__VOICE_{token}_"
        while time.time() < deadline:
            line = self._readline(deadline)
            if line == "":
                break
            if marker in line and "__END" in line:
                try:
                    rc = int(line.split(marker, 1)[1].split()[0])
                except Exception:
                    rc = -1
                return "".join(out), rc
            out.append(line)
            if sum(map(len, out)) > 200000:
                break
        return "".join(out), False

    def exec(self, command: str, timeout_s: float | None = None) -> tuple[int, str]:
        """Run one command; returns (rc, output). Thread-safe. Never raises."""
        timeout = float(timeout_s if timeout_s is not None else self.timeout_s)
        token = uuid.uuid4().hex[:8]
        with self._lock:
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._spawn()
                out, rc = self._run_once(command, token, time.time() + timeout)
            except Exception as exc:
                return 127, f"error: shell failed: {exc}"
            if rc is False:
                try:
                    self._spawn()
                except Exception:
                    pass
                return 124, (out + "\n…[timeout, shell respawned]").strip() or "timeout"
        try:
            wd = self.pwd()
            if wd:
                self.cwd = wd
        except Exception:
            pass
        return rc, out.strip() or "(no output)"

    def pwd(self) -> str:
        """Current directory of the session (for harness cwd tracking)."""
        with self._lock:
            try:
                if self._proc is None or self._proc.poll() is not None:
                    return self.cwd
                token = uuid.uuid4().hex[:8]
                out, rc = self._run_once(
                    _pwd_command(self.REMOTE_LINUX), token, time.time() + 5.0)
                if rc is False:
                    return self.cwd
                for line in reversed(out.splitlines()):
                    s = line.strip()
                    if s and f"__VOICE_{token}_" not in s:
                        return s
            except Exception:
                pass
            return self.cwd

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=1)
            except Exception:
                pass
            for attr in ("stdin", "stdout", "stderr"):
                try:
                    f = getattr(proc, attr, None)
                    if f:
                        f.close()
                except Exception:
                    pass
        try:
            self.jobs.close()
        except Exception:
            pass

    def __enter__(self) -> "PersistentShell":
        return self

    def __exit__(self, *_) -> None:
        self.close()
