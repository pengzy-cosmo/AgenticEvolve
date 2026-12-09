"""Island budgets, context compaction, and model settings."""

from __future__ import annotations

import pytest
from conftest import archive_records, usage
from mycode import TextEvent


async def test_commit_budget_stops_a_continuous_tool_loop(run_task):
    attempted_scores = []

    async def scenario(agent, prompt):
        for score in range(1, 6):
            yield usage(100)
            attempted_scores.append(score)
            await agent.call(
                "write",
                path="program.py",
                content=f"SCORE = {score}\nFEATURE = 0.5\n",
            )
            await agent.call("commit", description=f"score {score}")

    run_dir = await run_task(scenario, max_commits=2)

    assert attempted_scores == [1, 2]
    assert [record["metrics"]["score"] for record in archive_records(run_dir)] == [1.0, 2.0]


async def test_request_budget_lets_the_last_response_finish_its_tools(run_task):
    """Every model request counts. The response that reaches the limit still
    runs its tool calls and each result carries the end instruction; one more
    request is cancelled before its tools run, and the run terminates."""
    feedbacks = []

    async def scenario(agent, prompt):
        for score in range(1, 5):
            yield usage(100)
            await agent.call(
                "write", path="program.py", content=f"SCORE = {score}\nFEATURE = 0.5\n"
            )
            feedbacks.append(await agent.call("commit", description=f"score {score}"))

    run_dir = await run_task(scenario, max_commits=10, max_requests=2)

    assert [record["metrics"]["score"] for record in archive_records(run_dir)] == [1.0, 2.0]
    assert "requests 1/2" in feedbacks[0] and "budget exhausted" not in feedbacks[0]
    assert "requests 2/2" in feedbacks[1] and "budget exhausted" in feedbacks[1]


async def test_island_ends_after_consecutive_turns_without_tool_calls(run_task):
    """A turn with a tool call resets the count; max_idle_turns idle turns end the island."""
    prompts = []

    async def scenario(agent, prompt):
        prompts.append(prompt)
        yield usage(100)
        if len(prompts) == 3:
            await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
            await agent.call("commit", description="the only commit")

    run_dir = await run_task(scenario, max_commits=10, max_idle_turns=5)

    assert len(prompts) == 2 + 1 + 5
    assert [record["metrics"]["score"] for record in archive_records(run_dir)] == [1.0]


async def test_token_budget_uses_current_context_before_compaction(run_task):
    async def scenario(agent, prompt):
        yield usage(100)
        await agent.call("commit", description="within budget")
        yield usage(200)
        await agent.call("commit", description="still within budget")
        yield usage(300)
        await agent.call("commit", description="over budget")

    run_dir = await run_task(scenario, max_commits=10, max_total_tokens=300)
    records = archive_records(run_dir)

    assert [record["behavior"]["context_tokens"] for record in records] == [100, 200]


async def test_compaction_handoff_continues_the_evolution(run_task):
    async def scenario(agent, prompt):
        if not agent.tools:
            yield TextEvent(delta="The next step is to set SCORE to 5.")
            yield usage(650)
            return
        if agent.session_id == "0":
            yield usage(600)
            return

        score = 5 if "set SCORE to 5" in prompt else -1
        await agent.call(
            "write",
            path="program.py",
            content=f"SCORE = {score}\nFEATURE = 0.5\n",
        )
        yield usage(100)
        await agent.call("commit", description="continued after context reset")

    run_dir = await run_task(
        scenario,
        context_window=1_000,
        compact_threshold=0.5,
        safety_threshold=0.9,
    )

    (record,) = archive_records(run_dir)
    assert record["metrics"]["score"] == 5.0
    assert record["behavior"]["context_tokens"] == 100


async def test_model_metadata_overrides_reach_the_agent(run_task):
    """context_window and max_tokens from the llm config replace the catalog
    values, so a model missing from the catalog runs with its true limits."""

    async def scenario(agent, prompt):
        assert agent.context_window == 262_144
        assert agent.max_tokens == 32_768
        yield usage(100)
        await agent.call("commit", description="metadata check")

    run_dir = await run_task(scenario, context_window=262_144, max_tokens=32_768)
    assert archive_records(run_dir)[0]["status"] == "ok"


@pytest.mark.parametrize(
    ("max_total_tokens", "expected_scores"),
    [
        pytest.param(750, [0.0], id="at-limit"),
        pytest.param(751, [0.0, 1.0], id="below-limit"),
    ],
)
async def test_token_budget_accumulates_across_compaction(
    run_task, max_total_tokens, expected_scores
):
    async def scenario(agent, prompt):
        if not agent.tools:
            yield usage(650)
            return
        if agent.session_id == "0":
            yield usage(600)
            await agent.call("commit", description="before compaction")
            return

        yield usage(100)
        await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
        await agent.call("commit", description="after compaction")

    run_dir = await run_task(
        scenario,
        max_commits=2,
        max_total_tokens=max_total_tokens,
        context_window=1_000,
        compact_threshold=0.5,
        safety_threshold=0.9,
    )

    assert [record["metrics"]["score"] for record in archive_records(run_dir)] == expected_scores


async def test_no_analysis_arm_removes_the_analysis_capability(run_task):
    """max_analyses_per_commit=0 removes run_analysis, analysis.py, and every
    mention of the analysis environment from the model's world; evolution
    proceeds on program.py alone. Task resources stay listed and readable."""

    async def scenario(agent, prompt):
        yield usage(100)
        assert "run_analysis" not in agent.tools
        assert "analysis.py" not in agent.system
        assert "data/cases.txt" in agent.system
        error = await agent.call("write", path="analysis.py", content="print(1)\n")
        assert "unknown path 'analysis.py'" in error
        assert await agent.call("read", path="data/cases.txt") == "1\n"
        await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
        await agent.call("commit", description="no analysis capability")

    run_dir = await run_task(scenario, max_analyses_per_commit=0, resources={"cases.txt": "1\n"})
    record = archive_records(run_dir)[0]

    assert record["status"] == "ok"
    assert record["behavior"]["run_analysis_count"] == 0


async def test_analysis_budget_is_per_commit_cycle(run_task):
    """Each commit cycle allows max_analyses_per_commit run_analysis calls;
    calls over the limit are refused without executing, and a commit, failed
    or not, renews the budget."""

    async def scenario(agent, prompt):
        yield usage(100)
        await agent.call("write", path="analysis.py", content="print('probe')\n")
        first = await agent.call("run_analysis")
        assert "analyses 1/2 this cycle" in first
        await agent.call("run_analysis")
        refused = await agent.call("run_analysis")
        assert refused == "analysis budget for this commit cycle is exhausted"
        await agent.call("write", path="program.py", content="broken =\n")
        await agent.call("commit", description="invalid program")
        renewed = await agent.call("run_analysis")
        assert "analyses 1/2 this cycle" in renewed
        await agent.call("write", path="program.py", content="SCORE = 1\nFEATURE = 0.5\n")
        await agent.call("commit", description="after renewal")

    run_dir = await run_task(scenario, max_analyses_per_commit=2, max_commits=2)
    failed, succeeded = archive_records(run_dir)

    assert failed["status"] == "error"
    assert failed["behavior"]["run_analysis_count"] == 2  # the refused call is not counted
    assert succeeded["behavior"]["run_analysis_count"] == 1
