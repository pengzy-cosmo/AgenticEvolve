"""Files kept in the workspace, and what a commit takes from it."""

from __future__ import annotations

from conftest import archive_records, usage


async def test_analysis_results_persist_and_reach_the_program_through_code(run_task):
    """One analysis saves fitted values to a file. The next one reads them and
    writes them into program.py, and the commit records that program."""

    outputs = []

    async def scenario(agent, prompt):
        yield usage(100)
        fit = (
            "import json\n"
            "from pathlib import Path\n"
            "Path('fits').mkdir()\n"
            "Path('fits/a.json').write_text(json.dumps([1 / 3, 2 / 3]))\n"
        )
        await agent.call("write", path="analysis.py", content=fit)
        outputs.append(await agent.call("run_analysis"))
        assert await agent.call("read", path="fits/a.json") == (
            "[0.3333333333333333, 0.6666666666666666]"
        )
        generate = (
            "import json\n"
            "from pathlib import Path\n"
            "a, b = json.loads(Path('fits/a.json').read_text())\n"
            "Path('program.py').write_text(f'SCORE = {a!r}\\nFEATURE = {b!r}\\n')\n"
        )
        await agent.call("write", path="analysis.py", content=generate)
        outputs.append(await agent.call("run_analysis"))
        await agent.call("commit", description="fitted constants")

    run_dir = await run_task(scenario, resources={"cases.txt": "1\n"})

    assert "This run changed program.py." not in outputs[0]
    assert "This run changed program.py." in outputs[1]
    (record,) = archive_records(run_dir)
    assert record["code"] == "SCORE = 0.3333333333333333\nFEATURE = 0.6666666666666666\n"
    assert record["metrics"] == {"score": 0.3333333333333333, "feature": 0.6666666666666666}
    # The copy of the task resources is removed after each run.
    assert not (run_dir / "workspaces" / "0" / "data").exists()


async def test_evaluation_sees_no_workspace_file_but_the_program(run_task):
    async def scenario(agent, prompt):
        yield usage(100)
        await agent.call("write", path="value.txt", content="5")
        program = "SCORE = float(open('value.txt').read())\nFEATURE = 0.5\n"
        await agent.call("write", path="program.py", content=program)
        await agent.call("commit", description="reads a workspace file")

    run_dir = await run_task(scenario)

    (record,) = archive_records(run_dir)
    assert record["error"].startswith("FileNotFoundError")


async def test_file_tools_stay_inside_the_workspace(run_task, tmp_path):
    """The file tools and commit reject paths outside the workspace, absolute
    paths, symlinks (including loops), and unreadable files without crashing."""

    evaluator = tmp_path / "task" / "evaluator.py"
    workspace = tmp_path / "run" / "workspaces" / "0"
    outputs = []

    async def scenario(agent, prompt):
        yield usage(100)
        link = (
            "import os\n"
            f"os.symlink({str(evaluator)!r}, 'leak.py')\n"
            f"os.symlink({str(evaluator.parent)!r}, 'leaks')\n"
            "os.symlink('loop', 'loop')\n"
            "open('secret.txt', 'w').write('x')\n"
            "os.chmod('secret.txt', 0o000)\n"
            "os.chmod('data', 0o555)\n"
            "os.remove('program.py')\n"
            f"os.symlink({str(evaluator)!r}, 'program.py')\n"
        )
        await agent.call("write", path="analysis.py", content=link)
        outputs.append(await agent.call("run_analysis"))
        for path in (
            "leak.py",
            "leaks/evaluator.py",
            "loop",
            "loop/x.py",
            "bad\x00name",
            "../0/leak.py",
            str(evaluator),
            str(workspace / "program.py"),
            str(workspace / "data" / "evil.txt"),
        ):
            assert (await agent.call("read", path=path)).startswith("error: invalid path")
            refused = await agent.call("write", path=path, content="def evaluate(p): ...\n")
            assert refused.startswith("error: invalid path")
        assert (await agent.call("read", path="secret.txt")).startswith("error: cannot read")
        refused = await agent.call("commit", description="linked program")
        assert refused.startswith("error: program.py does not exist")
        # Removing read-only data/ succeeded, so the next analysis runs cleanly.
        cleanup = "import os\nos.chmod('secret.txt', 0o600)\nos.remove('program.py')\n"
        await agent.call("write", path="analysis.py", content=cleanup)
        await agent.call("run_analysis")
        await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
        await agent.call("commit", description="regular program")

    run_dir = await run_task(scenario, resources={"cases.txt": "1\n"})

    assert "This run removed program.py or made it unreadable." in outputs[0]
    assert "SCORE" in evaluator.read_text()
    (record,) = archive_records(run_dir)  # the refused commit consumed no budget
    assert record["id"] == "0-1"
    assert record["metrics"] == {"score": 1.0, "feature": 0.5}


async def test_read_resumes_without_skipping_text_at_the_display_limit(run_task):
    async def scenario(agent, prompt):
        yield usage(100)
        header = "#" * 99_995 + "\n"
        weights = "1" * 100_000 + "2345\n"
        await agent.call("write", path="fit.txt", content=header + weights + "end\n")

        first = await agent.call("read", path="fit.txt")
        assert first.startswith(header)
        assert not first.startswith(header + "1")
        assert "offset=2" in first

        second = await agent.call("read", path="fit.txt", offset=2)
        assert second.startswith("1" * 100_000)
        assert "offset=2, column=100001" in second
        tail = await agent.call("read", path="fit.txt", offset=2, column=100_001)
        assert tail == "2345\nend\n"
        await agent.call("commit", description="done")

    await run_task(scenario)


async def test_large_program_is_committed_whole_and_can_be_read_and_restored(run_task):
    """A program over the display limit is archived in full, not inlined after
    compaction, readable in slices via offset/limit, and restorable losslessly via
    read_commit(..., save_to=...)."""

    program = "SCORE = 1\nFEATURE = 0.5\n" + "# padding\n" * 30_000 + "# tail marker\n"
    generate = (
        "source = 'SCORE = 1\\nFEATURE = 0.5\\n' + '# padding\\n' * 30_000 + '# tail marker\\n'\n"
        "open('program.py', 'w').write(source)\n"
    )
    shown = []

    async def scenario(agent, prompt):
        if agent.session_id == "0" and not agent.tools:
            yield usage(100)  # summary call
            return
        if agent.session_id == "0":
            await agent.call("write", path="analysis.py", content=generate)
            await agent.call("run_analysis")
            await agent.call("commit", description="large program")
            shown.append(await agent.call("read", path="program.py"))
            tail = await agent.call("read", path="program.py", offset=30_000, limit=5)
            assert "# tail marker" in tail
            shown.append(await agent.call("read_commit", commit_id="0-1"))
            refused = await agent.call("read_commit", commit_id="0-1", save_to="data/x.py")
            assert refused == "error: data/ is read-only"
            await agent.call("write", path="program.py", content="SCORE = 0\nFEATURE = 0.0\n")
            saved = await agent.call("read_commit", commit_id="0-1", save_to="program.py")
            assert saved.startswith("wrote commit 0-1")
            yield usage(600)
            return
        shown.append(prompt)
        assert "not inlined" in prompt
        assert "analysis.py (0.1 kB)\nprogram.py (300.0 kB)" in prompt
        yield usage(100)
        await agent.call("commit", description="restored large program")

    run_dir = await run_task(
        scenario,
        max_commits=2,
        context_window=1_000,
        compact_threshold=0.5,
        resources={"cases.txt": "1\n"},
    )

    first, second = archive_records(run_dir)
    assert first["code"] == second["code"] == program
    assert first["behavior"]["read_commit_ids"] == []
    assert second["behavior"]["read_commit_ids"] == ["0-1", "0-1"]
    read_head, commit_head, compact_prompt = shown
    assert "# tail marker" not in read_head
    assert "offset=" in read_head
    assert "pass save_to to write the full file" in commit_head
    assert len(read_head) < 102_000 and len(commit_head) < 102_000
    assert len(compact_prompt) < 2_000
