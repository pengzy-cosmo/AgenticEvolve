"""Subprocess execution of analysis runs and formal evaluations.

Analysis runs in the island's workspace, where files are kept between runs. Each
formal evaluation runs in a new temporary directory that contains only program.py
and the task resources. Both use a restricted environment and optional OS
sandboxing. The evaluator and candidate share a process and read permissions,
including access to private evaluator inputs.

Analysis output is returned to the model. Evaluation failures return a summary
of the runner's exception record, keeping raw stdout and stderr in the archive.
Each output stream retains up to output_limit bytes; the rest is discarded.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from agentic_evolve.config import ExecutorConfig, TaskConfig

logger = logging.getLogger(__name__)

_RUNNER_PATH = Path(__file__).parent / "_eval_runner.py"
METRICS_FILENAME = "metrics.json"
ERROR_FILENAME = "error.json"
_RESULT_LIMIT = 1_000_000  # bytes
# -E ignores PYTHON* variables and -s skips the user site-packages directory.
# -B prevents imports from writing .pyc files. A cached module could hide a
# same-size edit made within the same second in a persistent workspace.
_INTERPRETER = [sys.executable, "-E", "-s", "-B"]


class EvaluationError(Exception):
    """Failed evaluation with model-facing feedback and separate diagnostic output."""

    def __init__(self, message: str, status: str = "error", output: str = ""):
        super().__init__(message)
        self.status = status
        self.output = output


class Executor:
    def __init__(self, cfg: ExecutorConfig, task: TaskConfig, run_dir: Path):
        self.cfg = cfg
        self.evaluator_path = Path(task.evaluator).resolve()
        self.resources = Path(task.resources).resolve() if task.resources else None
        self.run_dir = Path(run_dir).resolve()
        self.sandbox = _select_sandbox(cfg.sandbox)
        logger.info("execution sandbox: %s", self.sandbox or "none")

    async def run_analysis(self, workspace: Path) -> tuple[str, str]:
        """Run analysis.py in the workspace; return (status, truncated output text)."""

        # Library caches and temporary files go here so that they do not pile up in
        # the workspace.
        home = Path(tempfile.mkdtemp(prefix="evolve-analysis-"))
        try:
            self._copy_resources(workspace)
            code, out, err, timed_out = await self._run(
                [*_INTERPRETER, "analysis.py"], workspace, home, self.cfg.analysis_timeout
            )
        finally:
            _remove(home)
            if self.resources is not None:
                _remove(workspace / self.resources.name)

        parts = []
        if timed_out:
            status = "timeout"
            parts.append(f"error: analysis timed out after {self.cfg.analysis_timeout}s")
        elif code != 0:
            status = "error"
            parts.append(f"exit code: {code}")
        else:
            status = "ok"
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        return status, "\n".join(parts) or "(no output)"

    async def evaluate(self, program: str) -> dict:
        """Run the formal evaluator against program.py and return its metrics dict."""

        tmp = Path(tempfile.mkdtemp(prefix="evolve-eval-"))
        try:
            (tmp / "program.py").write_text(program)
            self._copy_resources(tmp)
            metrics_path, error_path = tmp / METRICS_FILENAME, tmp / ERROR_FILENAME
            cmd = [
                *_INTERPRETER,
                str(_RUNNER_PATH),
                str(self.evaluator_path),
                str(tmp / "program.py"),
                str(metrics_path),
                str(error_path),
            ]
            code, out, err, timed_out = await self._run(
                cmd, tmp, tmp, self.cfg.eval_timeout, evaluation=True
            )
            if timed_out:
                raise EvaluationError(
                    f"evaluation timed out after {self.cfg.eval_timeout}s", status="timeout"
                )
            output = f"stdout:\n{out}\nstderr:\n{err}"
            if code != 0:
                # A missing or malformed record leaves only the exit code.
                try:
                    summary = self._summary(_read_result(error_path), tmp)
                except Exception:
                    summary = f"evaluator exited with code {code}"
                raise EvaluationError(summary, output=output)
            try:
                metrics = _read_result(metrics_path)
            except FileNotFoundError:
                raise EvaluationError("evaluator wrote no metrics file", output=output) from None
            except (OSError, ValueError) as exc:
                raise EvaluationError(f"invalid metrics file: {exc}", output=output) from exc
            if not isinstance(metrics, dict):
                raise EvaluationError(
                    f"metrics must be a JSON object, got {type(metrics).__name__}"
                )
            return metrics
        finally:
            _remove(tmp)

    def _copy_resources(self, cwd: Path) -> None:
        """Copy the task resources into cwd, replacing anything with the same name."""

        if self.resources is not None:
            _remove(cwd / self.resources.name)
            shutil.copytree(self.resources, cwd / self.resources.name)

    async def _run(
        self, cmd: list[str], cwd: Path, home: Path, timeout: float, *, evaluation: bool = False
    ) -> tuple[int | None, str, str, bool]:
        """Run with a restricted environment and clean up the process group on exit.
        HOME and the temporary directory variables point to home."""

        env = {"PATH": os.environ.get("PATH", os.defpath)}
        env |= {key: str(home) for key in ("HOME", "TMPDIR", "TMP", "TEMP")}
        env |= {
            key: "1"
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
        if self.sandbox is not None:
            cmd = self._sandboxed(cmd, cwd.resolve(), home.resolve(), evaluation)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        try:
            out, err, code = await asyncio.wait_for(
                asyncio.gather(self._drain(proc.stdout), self._drain(proc.stderr), proc.wait()),
                timeout,
            )
        except TimeoutError:
            return None, "", "", True
        finally:
            # Also after a normal exit, for background processes left in the group.
            await self._kill_group(proc)
        return code, out, err, False

    async def _drain(self, stream: asyncio.StreamReader) -> str:
        """Read the stream to its end, keeping its first output_limit bytes."""

        kept, total = bytearray(), 0
        while chunk := await stream.read(1 << 16):
            total += len(chunk)
            kept += chunk[: self.cfg.output_limit - len(kept)]
        text = kept.decode(errors="replace")
        if total > len(kept):
            text += f"\n... (truncated, {total} bytes total)"
        return text

    def _sandboxed(self, cmd: list[str], cwd: Path, home: Path, evaluation: bool) -> list[str]:
        """Wrap cmd in the platform sandbox, which can write only to cwd and home."""

        writable = list(dict.fromkeys([cwd, home]))
        readable = [Path(sys.prefix), Path(sys.base_prefix), _RUNNER_PATH.parent, *writable]
        if (interpreter := _venv_home(Path(sys.prefix))) is not None:
            readable.append(interpreter)
        if evaluation:
            readable.append(self.evaluator_path.parent)
        if self.sandbox == "sandbox-exec":
            import pwd

            user_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
            # The run directory contains the other islands' workspaces, and the
            # temporary root contains the directories of other executions.
            hidden = [
                user_home,
                self.run_dir,
                self.evaluator_path.parent,
                Path(tempfile.gettempdir()),
            ]
            return ["sandbox-exec", "-p", _seatbelt_profile(readable, writable, hidden), *cmd]
        return [*_bwrap_args(readable, writable), *cmd]

    def _summary(self, error: dict, cwd: Path) -> str:
        """Keep messages raised in task code: the evaluator's directory and the
        resources copied into cwd. Summarize candidate and library errors by
        builtin exception type and source location. Custom types become Exception.
        """
        task_dirs = [self.evaluator_path.parent]
        if self.resources is not None:
            task_dirs.append(cwd / self.resources.name)

        def in_task(path: str) -> bool:
            return any(Path(path).is_relative_to(d) for d in task_dirs)

        frames = error["frames"][1:]  # the first frame is the runner's own call
        if frames and in_task(frames[-1][0]):
            return f"{error['type']}: {error['message']}".partition("\n")[0]
        name = error["type"] if error["builtin"] else "Exception"
        library = (sys.prefix, sys.base_prefix)
        program = [
            (path, line)
            for path, line in frames
            if not in_task(path) and not path.startswith(library)
        ]
        if not program:
            return name
        path, line = program[-1]
        return f"{name} at {Path(path).name} line {line}"

    @staticmethod
    async def _kill_group(proc: asyncio.subprocess.Process) -> None:
        # On POSIX, start_new_session=True makes the child's PID its process group ID.
        # On Windows, this terminates only the direct child.
        try:
            if sys.platform == "win32":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()


def _chmod_tree(root: Path) -> None:
    os.chmod(root, 0o700)
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                _chmod_tree(Path(entry.path))
            else:
                os.chmod(entry.path, 0o600)


def _remove(path: Path) -> None:
    """Delete a file, symlink, or directory if it exists."""

    if not path.is_dir() or path.is_symlink():
        path.unlink(missing_ok=True)
        return
    try:
        shutil.rmtree(path)
    except PermissionError:
        _chmod_tree(path)
        shutil.rmtree(path, ignore_errors=True)


def _read_result(path: Path) -> Any:
    """Read bounded JSON from a regular file without following symlinks."""

    # O_NONBLOCK lets fstat reject a FIFO without waiting for a writer.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            raise
        raise ValueError(f"{path.name} is not a regular file") from None
    with open(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path.name} is not a regular file")
        data = f.read(_RESULT_LIMIT + 1)
    if len(data) > _RESULT_LIMIT:
        raise ValueError(f"{path.name} exceeds {_RESULT_LIMIT} bytes")
    return json.loads(data)


def _select_sandbox(mode: str) -> str | None:
    """Select the platform sandbox; raise or warn if unavailable, according to mode."""

    if mode == "disabled":
        return None
    if sys.platform == "darwin":
        tool, problem = "sandbox-exec", None
    elif sys.platform == "linux":
        tool, problem = "bwrap", _bwrap_problem()
    else:
        tool, problem = "", f"no sandbox is available on {sys.platform}"
    if problem is None:
        return tool
    if mode == "required":
        raise RuntimeError(
            f"{problem}; set executor.sandbox to auto or disabled to run without one"
        )
    logger.warning("running without a sandbox: %s", problem)
    return None


def _bwrap_problem() -> str | None:
    """Probe namespace creation, which host policy may restrict even with bwrap installed."""

    if shutil.which("bwrap") is None:
        return "bwrap not found (install bubblewrap)"
    probe = subprocess.run(
        ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "/bin/true"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode != 0:
        return f"bwrap cannot create a sandbox: {probe.stderr.strip()}"
    return None


def _venv_home(prefix: Path) -> Path | None:
    """The base interpreter directory as the virtual environment at prefix refers
    to it (pyvenv.cfg's home is its bin directory), or None outside a venv. uv
    installs interpreters in version directories reached through an alias
    symlink; venvs refer to the alias while sys.base_prefix is the resolved
    directory, and the venv's python symlink goes through the alias."""

    cfg = prefix / "pyvenv.cfg"
    if not cfg.exists():
        return None
    for line in cfg.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "home":
            return Path(value.strip()).parent
    return None


def _seatbelt_profile(readable: list[Path], writable: list[Path], hidden: list[Path]) -> str:
    """macOS Seatbelt profile. A later rule wins, so the readable paths inside the
    hidden directories are allowed after the deny. Metadata stays readable
    everywhere; the interpreter cannot start without it. Seatbelt matches
    resolved paths."""

    def subpaths(paths: list[Path]) -> str:
        return " ".join(f'(subpath "{_quote(path.resolve())}")' for path in paths)

    return "\n".join(
        [
            "(version 1)",
            "(allow default)",
            "(deny network*)",
            "(deny signal)",
            "(allow signal (target same-sandbox))",
            f"(deny file-read* {subpaths(hidden)})",
            "(allow file-read-metadata)",
            f"(allow file-read* {subpaths(readable)})",
            "(deny file-write*)",
            f'(allow file-write* {subpaths(writable)} (literal "/dev/null"))',
        ]
    )


def _quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _bwrap_args(readable: list[Path], writable: list[Path]) -> list[str]:
    """bubblewrap invocation: only the system directories and the readable paths
    are mounted; unsharing every namespace removes the network. The command runs
    in the first writable directory."""

    args = ["bwrap", "--unshare-all", "--die-with-parent", "--proc", "/proc", "--dev", "/dev"]
    args += ["--tmpfs", "/tmp"]
    for path in ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64"):
        if os.path.islink(path):  # merged-usr distributions
            args += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            args += ["--ro-bind", path, path]
    # Mount each path as spelled and as resolved: programs use the spelled path,
    # symlinks inside the mounts may use the resolved one.
    mounts = dict.fromkeys(p for path in readable for p in (path, path.resolve()))
    for path in mounts:
        args += ["--ro-bind", str(path), str(path)]
    for path in writable:
        args += ["--bind", str(path), str(path)]
    return [*args, "--chdir", str(writable[0])]
