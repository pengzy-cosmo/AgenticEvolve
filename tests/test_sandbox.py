"""The execution boundary: task resources, the whitelisted environment, and the OS sandbox."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest
from conftest import archive_records, usage

from agentic_evolve.config import load_config
from agentic_evolve.executor import _bwrap_args, _venv_home

PROBE = """\
import os, socket

def attempt(action):
    try:
        action()
        return "allowed"
    except OSError as exc:
        return type(exc).__name__

print(attempt(lambda: open({evaluator!r}).read()))
print(attempt(lambda: open({neighbor!r}).read()))
print(attempt(lambda: open({outside!r}, "w").write("x")))
print(attempt(lambda: os.kill({host_pid}, 0)))
print(attempt(lambda: socket.create_connection(("127.0.0.1", {port}), timeout=1).close()))
print(attempt(lambda: open("local.txt", "w").write("x")))
"""


@pytest.fixture
def sandbox_available():
    if sys.platform == "darwin":
        command = ["sandbox-exec", "-p", "(version 1) (allow default)", "/usr/bin/true"]
    elif sys.platform == "linux":
        command = ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "/bin/true"]
    else:
        pytest.skip(f"No OS sandbox backend for {sys.platform}")
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is unavailable")
    probe = subprocess.run(command, capture_output=True, text=True, timeout=10)
    if probe.returncode:
        pytest.skip(f"{command[0]} is unavailable: {probe.stderr.strip()}")


@pytest.mark.usefixtures("sandbox_available")
async def test_analysis_executions_are_sandboxed(run_task, tmp_path):
    outputs = []

    with (
        tempfile.TemporaryDirectory(prefix="evolve-test-neighbor-") as neighbor_dir,
        socket.create_server(("127.0.0.1", 0)) as server,
    ):
        neighbor = Path(neighbor_dir) / "neighbor.txt"
        neighbor.write_text("x")
        probe = PROBE.format(
            evaluator=str(tmp_path / "task" / "evaluator.py"),
            neighbor=str(neighbor),
            outside=str(tmp_path / "outside.txt"),
            host_pid=os.getpid(),
            port=server.getsockname()[1],
        )

        async def scenario(agent, prompt):
            yield usage(100)
            await agent.call("write", path="analysis.py", content=probe)
            outputs.append(await agent.call("run_analysis"))
            await agent.call("commit", description="boundary probe")

        run_dir = await run_task(scenario, sandbox="required")

    output = outputs[0].split("\n\n", 1)[0].splitlines()
    heading, evaluator, neighbor, _, signal, network, local = output
    assert heading == "stdout:"
    assert evaluator != "allowed"
    assert neighbor != "allowed"
    # Under bubblewrap this write can succeed inside the sandbox's own tmpfs, so
    # check that no file appeared on the host.
    assert not (tmp_path / "outside.txt").exists()
    assert signal != "allowed"
    assert network != "allowed"
    assert local == "allowed"
    (record,) = archive_records(run_dir)
    assert record["metrics"] == {"score": 0.0, "feature": 0.0}


async def test_resources_are_readable_importable_and_read_only(run_task):
    """Resources are served by read, refused by write and edit, and importable
    from program.py in both analysis and evaluation, where the copy in the
    execution directory is the one imported. Errors raised in resource code
    keep their messages, like evaluator errors."""

    outputs = []
    program = (
        "import os\n"
        "from data import helper\n"
        "SCORE = helper.VALUE\n"
        "copy = os.path.realpath(os.path.dirname(os.path.dirname(helper.__file__)))\n"
        "FEATURE = float(copy == os.path.realpath(os.getcwd()))\n"
    )

    async def scenario(agent, prompt):
        yield usage(100)
        assert (await agent.call("read", path="data/helper.py")).startswith("VALUE = 7\n")
        refused = await agent.call("write", path="data/helper.py", content="VALUE = 8\n")
        assert refused == "error: data/ is read-only"
        refused = await agent.call("edit", path="data/helper.py", old_text="7", new_text="8")
        assert refused == "error: data/ is read-only"
        outside = await agent.call("read", path="data/../evaluator.py")
        assert outside.startswith("error: invalid path")
        await agent.call("write", path="program.py", content=program)
        analysis = (
            "from pathlib import Path\n"
            "import program\n"
            "print(program.SCORE, program.FEATURE)\n"
            "print(Path('evaluator.py').exists(), Path('config.yaml').exists())\n"
        )
        await agent.call("write", path="analysis.py", content=analysis)
        outputs.append(await agent.call("run_analysis"))
        await agent.call("commit", description="uses the resource module")
        await agent.call(
            "write", path="program.py", content="from data import helper\nhelper.check(-1)\n"
        )
        await agent.call("commit", description="invalid input")

    helper = "VALUE = 7\n\ndef check(x):\n    if x < 0:\n        raise ValueError(f'x={x} is negative')\n"
    run_dir = await run_task(scenario, max_commits=2, resources={"helper.py": helper})

    assert outputs[0].startswith("stdout:\n7 1.0\nFalse False\n")
    imported, failed = archive_records(run_dir)
    assert imported["metrics"] == {"score": 7.0, "feature": 1.0}
    assert failed["error"] == "ValueError: x=-1 is negative"


def test_bwrap_mounts_the_interpreter_as_the_venv_refers_to_it(tmp_path):
    """A venv whose python link and pyvenv.cfg go through an alias symlink of the
    base interpreter directory (uv's layout) needs the alias mounted too."""

    base = tmp_path / "cpython-3.14.7"
    (base / "bin").mkdir(parents=True)
    alias = tmp_path / "cpython-3.14"
    alias.symlink_to(base)
    venv = tmp_path / "venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text(f"home = {alias}/bin\nversion_info = 3.14.7\n")

    interpreter = _venv_home(venv)
    assert interpreter is not None
    assert interpreter == alias
    args = _bwrap_args([venv, interpreter], [tmp_path / "work"])
    mounts = {
        (args[index + 1], args[index + 2]) for index, arg in enumerate(args) if arg == "--ro-bind"
    }
    assert (str(alias), str(alias)) in mounts
    assert (str(base), str(base)) in mounts


def test_resources_must_be_self_contained(tmp_path):
    """A symlink leaving the resources directory is rejected when the config
    loads, before any snapshot or copy could follow it."""

    task = tmp_path / "task"
    resources = task / "resources"
    resources.mkdir(parents=True)
    (task / "evaluator.py").write_text("def evaluate(p): return {}\n")
    (task / "initial_program.py").write_text("")
    (task / "config.yaml").write_text(
        "task: {initial_program: initial_program.py, evaluator: evaluator.py,"
        " resources: resources, description: x}\n"
        "llm: {model: m}\nmap_elites: {features: [f]}\n"
    )
    (resources / "note.txt").write_text("ok")
    (resources / "alias.txt").symlink_to(resources / "note.txt")
    load_config(task / "config.yaml")

    (resources / "leak.py").symlink_to(task / "evaluator.py")
    with pytest.raises(ValueError, match="points outside"):
        load_config(task / "config.yaml")


async def test_executions_kill_their_process_group(run_task):
    """Clean up child processes after timeout and normal exit."""

    marker = f"evolve-sandbox-test-{uuid.uuid4().hex}"
    spawn = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)  # {marker}'],"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
    )

    async def scenario(agent, prompt):
        yield usage(100)
        await agent.call("write", path="analysis.py", content=spawn + "time.sleep(30)\n")
        assert "timed out" in await agent.call("run_analysis")
        assert agent.last_metadata["status"] == "timeout"
        await agent.call("write", path="analysis.py", content=spawn)
        assert (await agent.call("run_analysis")).startswith("(no output)")
        await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
        await agent.call("commit", description="after timeout")

    await run_task(scenario, analysis_timeout=1.0)

    survivors = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True)
    assert survivors.returncode == 1, survivors.stdout or survivors.stderr


async def test_output_and_result_files_are_read_defensively(run_task, tmp_path):
    """Truncate output, reject linked metrics and tolerate malformed error records."""

    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text('{"score": 9.0, "feature": 0.5}')
    outputs = []

    async def scenario(agent, prompt):
        yield usage(100)
        flood = "import sys\nfor _ in range(1000):\n    sys.stdout.write('x' * 1000)\n"
        await agent.call("write", path="analysis.py", content=flood)
        outputs.append(await agent.call("run_analysis"))
        forge = f"import os\nos.symlink({str(elsewhere)!r}, 'metrics.json')\nos._exit(0)\n"
        await agent.call("write", path="program.py", content=forge)
        await agent.call("commit", description="linked metrics")
        forge = (
            "import os\nopen('error.json', 'w').write('{\"frames\": [null, []]}')\nos._exit(1)\n"
        )
        await agent.call("write", path="program.py", content=forge)
        await agent.call("commit", description="forged error")

    run_dir = await run_task(scenario, max_commits=2)

    truncated = "stdout:\n" + "x" * 10_000 + "\n... (truncated, 1000000 bytes total)\n"
    assert outputs[0].startswith(truncated)
    linked, forged = archive_records(run_dir)
    assert linked["error"] == "invalid metrics file: metrics.json is not a regular file"
    assert forged["error"] == "evaluator exited with code 1"


async def test_analysis_environment_is_restricted_and_home_is_temporary(run_task, monkeypatch):
    """The host's variables are hidden from the code. Its home and temporary files
    are in a directory that is deleted after the run, and never in the workspace."""

    monkeypatch.setenv("EVOLVE_TEST_SECRET", "hidden")

    outputs = []

    async def scenario(agent, prompt):
        yield usage(100)
        await agent.call(
            "write",
            path="analysis.py",
            content=(
                "import os, tempfile\n"
                "from pathlib import Path\n"
                "keys = ('HOME', 'TMPDIR', 'TMP', 'TEMP')\n"
                "print(len({os.environ[key] for key in keys}))\n"
                "print(os.environ['OMP_NUM_THREADS'])\n"
                "print('EVOLVE_TEST_SECRET' in os.environ)\n"
                "with tempfile.NamedTemporaryFile(delete=False) as file:\n"
                "    print(Path(file.name).resolve())\n"
            ),
        )
        outputs.append(await agent.call("run_analysis"))
        await agent.call("commit", description="environment probe")

    run_dir = await run_task(scenario)

    output = outputs[0].split("\n\n", 1)[0].splitlines()
    heading, homes, threads, secret, temp_file = output
    assert [heading, homes, threads, secret] == ["stdout:", "1", "1", "False"]
    assert not Path(temp_file).parent.exists()
    workspace = run_dir / "workspaces" / "0"
    assert sorted(path.name for path in workspace.iterdir()) == ["analysis.py", "program.py"]
