"""Formal evaluations, model feedback, and their on-disk records."""

from __future__ import annotations

import json

from conftest import archive_records, usage


async def test_initial_program_is_evaluated_before_the_run(run_task):
    prompts = []

    async def scenario(agent, prompt):
        prompts.append(prompt)
        yield usage(100)
        await agent.call("write", path="program.py", content="SCORE = 3\nFEATURE = 0.5\n")
        await agent.call("commit", description="improved")

    run_dir = await run_task(scenario, initial_program="SCORE = 2\nFEATURE = 0.25\n")
    initial = json.loads((run_dir / "initial.json").read_text())

    assert initial["metrics"] == {"score": 2.0, "feature": 0.25}
    assert isinstance(initial["duration"], (int, float))
    assert "score=2.0 feature=0.25" in prompts[0]
    assert "commits 0/1" in prompts[0]
    (record,) = archive_records(run_dir)
    assert record["id"] == "0-1"
    assert record["metrics"] == {"score": 3.0, "feature": 0.5}


async def test_failed_evaluations_are_recorded_and_consume_budget(run_task):
    """Every commit call becomes an archive row with a consecutive id. Failures
    carry the error and program snapshot, count against max_commits, and take
    the behavior stats accumulated before them; analysis stats stay in session
    tool metadata."""

    feedbacks = []

    async def scenario(agent, prompt):
        yield usage(100)
        await agent.call("write", path="analysis.py", content="print('looking around')\n")
        await agent.call("run_analysis")
        analysis_metadata = agent.last_metadata
        assert analysis_metadata["kind"] == "analysis"
        assert analysis_metadata["status"] == "ok"
        assert isinstance(analysis_metadata["duration"], (int, float))

        await agent.call("write", path="program.py", content="raise RuntimeError('boom')\n")
        feedbacks.append(await agent.call("commit", description="broken candidate"))
        failed_source = await agent.call("read_commit", commit_id="0-1")
        assert failed_source == "raise RuntimeError('boom')\n"
        await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
        feedbacks.append(await agent.call("commit", description="fixed candidate"))
        feedbacks.append(await agent.call("commit", description="over budget"))

    run_dir = await run_task(scenario, max_commits=2)
    failed, succeeded = archive_records(run_dir)

    assert failed["id"] == "0-1"
    assert failed["status"] == "error"
    assert failed["error"] == "RuntimeError at <string> line 1"
    assert "RuntimeError: boom" in failed["output"]
    assert "metrics" not in failed
    assert failed["behavior"]["run_analysis_count"] == 1
    assert succeeded["id"] == "0-2"
    assert succeeded["status"] == "ok"
    assert "error" not in succeeded
    assert succeeded["metrics"]["score"] == 1.0
    assert succeeded["behavior"]["run_analysis_count"] == 0
    assert all(isinstance(record["duration"], (int, float)) for record in (failed, succeeded))

    assert "evaluation failed" in feedbacks[0]
    assert "commits 1/2" in feedbacks[0]
    assert "budget exhausted" in feedbacks[2]


async def test_analysis_and_evaluation_obey_separate_timeouts(run_task):
    work = "import time\ntime.sleep(1)\n"

    async def scenario(agent, prompt):
        assert "2 seconds per analysis run" in agent.system
        assert "0.5 seconds per formal evaluation" in agent.system
        yield usage(100)
        await agent.call("write", path="analysis.py", content=work + "print('finished')\n")
        analysis = await agent.call("run_analysis")
        assert analysis.startswith("stdout:\nfinished\n")
        assert agent.last_metadata["status"] == "ok"

        await agent.call(
            "write",
            path="program.py",
            content=work + "SCORE = 1\nFEATURE = 0.5\n",
        )
        failed = await agent.call("commit", description="slow candidate")
        assert "evaluation timed out after 0.5s" in failed

        await agent.call(
            "write",
            path="program.py",
            content="SCORE = 3\nFEATURE = 0.5\n",
        )
        yield usage(200)
        await agent.call("commit", description="removed slow path")

    run_dir = await run_task(scenario, max_commits=2, analysis_timeout=2.0, eval_timeout=0.5)
    slow, recovered = archive_records(run_dir)

    assert slow["status"] == "timeout"
    assert slow["behavior"]["run_analysis_count"] == 1
    assert recovered["id"] == "0-2"
    assert recovered["status"] == "ok"
    assert recovered["metrics"]["score"] == 3.0


async def test_failed_evaluation_feedback_carries_no_program_output(run_task):
    """Candidate diagnostics stay in the archive; evaluator rejection messages reach the model."""
    evaluator = """\
def evaluate(program_path):
    namespace = {}
    exec(open(program_path).read(), namespace)
    if namespace["SCORE"] < 0:
        raise ValueError("score must be non-negative")
    return {"score": float(namespace["SCORE"]), "feature": 0.5}
"""
    programs = [
        "class Leak(Exception):\n    pass\n\nraise Leak('frequency 0.776')\n",
        "SCORE = -1\n",
        "import sys\nprint('frequency 0.776')\nsys.exit(3)\n",
    ]
    feedbacks = []

    async def scenario(agent, prompt):
        yield usage(100)
        for program in programs:
            await agent.call("write", path="program.py", content=program)
            feedbacks.append(await agent.call("commit", description="probe"))

    run_dir = await run_task(scenario, max_commits=3, evaluator=evaluator)
    records = archive_records(run_dir)
    errors = [record["error"] for record in records]

    assert errors == [
        "Exception at <string> line 4",
        "ValueError: score must be non-negative",
        "evaluator exited with code 3",
    ]
    assert all(error in feedback for error, feedback in zip(errors, feedbacks, strict=True))
    assert all("0.776" not in feedback for feedback in feedbacks)
    assert all("0.776" in record["output"] for record in records[::2])


async def test_non_finite_metrics_are_rejected(run_task):
    evaluator = """\
def evaluate(program_path):
    namespace = {}
    exec(open(program_path).read(), namespace)
    score = float(namespace["SCORE"])
    return {"score": score if score else float("nan"), "feature": 0.5}
"""

    async def scenario(agent, prompt):
        yield usage(100)
        await agent.call("write", path="program.py", content="SCORE = 0\nFEATURE = 0\n")
        rejected = await agent.call("commit", description="nan score")
        assert "metrics field 'score' must be a finite number" in rejected
        await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
        await agent.call("commit", description="finite score")

    run_dir = await run_task(
        scenario, max_commits=2, evaluator=evaluator, initial_program="SCORE = 2\nFEATURE = 0.5\n"
    )
    failed, succeeded = archive_records(run_dir)

    assert failed["status"] == "error"
    assert "metrics" not in failed
    assert succeeded["status"] == "ok"
    assert succeeded["metrics"]["score"] == 1.0
