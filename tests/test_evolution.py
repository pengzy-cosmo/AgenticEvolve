"""Evolution and migration through the controller and real executor."""

from __future__ import annotations

import asyncio
import json

from conftest import archive_records, usage


def feedback_section(feedback: str, heading: str) -> str:
    return feedback.split(f"{heading}:\n", 1)[1].split("\n\n", 1)[0]


async def test_multi_island_evolution_uses_analysis_and_shares_programs(run_task):
    first_commit = asyncio.Event()

    async def scenario(agent, prompt):
        if agent.session_id == "0":
            assert "data/cases.txt" in agent.system
            source = await agent.call("read", path="program.py")
            await agent.call(
                "write",
                path="analysis.py",
                content=(
                    "from pathlib import Path\n"
                    "import program\n"
                    "cases = map(int, Path('data/cases.txt').read_text().split())\n"
                    "print(program.SCORE + max(value**2 for value in cases))\n"
                ),
            )
            analysis = await agent.call("run_analysis")
            score = analysis.removeprefix("stdout:\n").split("\n")[0]
            improved = source.replace("SCORE = 0", f"SCORE = {score}")
            await agent.call("write", path="program.py", content=improved)
            yield usage(100)
            await agent.call("commit", description="analysis-guided improvement")
            first_commit.set()
            await agent.call("commit", description="second commit")
            return

        await first_commit.wait()
        yield usage(100)
        feedback = await agent.call("commit", description="baseline before migration")
        assert "0-1" in feedback_section(feedback, "Migration candidates")
        source = await agent.call("read_commit", commit_id="0-1")
        await agent.call("write", path="program.py", content=source)
        await agent.call(
            "edit",
            path="program.py",
            old_text="SCORE = 49\nFEATURE = 0",
            new_text="SCORE = 50\nFEATURE = 0.8",
        )
        await agent.call("commit", description="improved neighboring program")

    run_dir = await run_task(
        scenario, islands=2, max_commits=2, migration_interval=1, resources={"cases.txt": "2 4 7\n"}
    )
    records = {record["id"]: record for record in archive_records(run_dir)}

    assert records["0-1"]["metrics"] == {"score": 49.0, "feature": 0.0}
    assert records["0-1"]["behavior"]["run_analysis_count"] == 1
    assert records["0-1"]["behavior"]["context_tokens"] == 100
    assert records["1-2"]["behavior"]["read_commit_ids"] == ["0-1"]
    assert (run_dir / "best.py").read_text() == "SCORE = 50\nFEATURE = 0.8\n"
    best_info = json.loads((run_dir / "best.json").read_text())
    assert best_info["id"] == "1-2"
    assert best_info["metrics"] == {"score": 50.0, "feature": 0.8}


async def test_map_elites_feedback_replaces_only_within_a_cell(run_task):
    final_feedback = None

    async def scenario(agent, prompt):
        nonlocal final_feedback
        candidates = [(1, 0.11), (2, 0.19), (1.5, 0.9), (1.8, 0.15)]
        for score, feature in candidates:
            await agent.call(
                "write",
                path="program.py",
                content=f"SCORE = {score}\nFEATURE = {feature}\n",
            )
            yield usage(100)
            final_feedback = await agent.call("commit", description=f"score {score}")

    run_dir = await run_task(scenario, max_commits=4)
    assert final_feedback is not None
    elites = feedback_section(final_feedback, "Island MAP-Elites")

    assert "0-2" in elites
    assert "0-3" in elites
    assert "0-1" not in elites
    assert "0-4" not in elites
    assert [record["id"] for record in archive_records(run_dir)] == ["0-1", "0-2", "0-3", "0-4"]
    assert json.loads((run_dir / "best.json").read_text())["id"] == "0-2"


async def test_migration_feedback_uses_ring_neighbors(run_task):
    neighbors_ready = asyncio.Event()
    completed_neighbors = 0
    target_feedback = None

    async def scenario(agent, prompt):
        nonlocal completed_neighbors, target_feedback
        island = int(agent.session_id)
        if island == 0:
            await neighbors_ready.wait()
        await agent.call(
            "write",
            path="program.py",
            content=f"SCORE = {island + 1}\nFEATURE = {island / 4}\n",
        )
        yield usage(100)
        feedback = await agent.call("commit", description=f"island {island}")
        if island == 0:
            target_feedback = feedback
        else:
            completed_neighbors += 1
            if completed_neighbors == 3:
                neighbors_ready.set()

    await run_task(scenario, islands=4, migration_interval=1)
    assert target_feedback is not None
    migration = feedback_section(target_feedback, "Migration candidates")

    assert "1-1" in migration
    assert "3-1" in migration
    assert "2-1" not in migration


async def test_migration_candidates_are_shown_once(run_task):
    neighbor_done = asyncio.Event()
    feedbacks = []

    async def scenario(agent, prompt):
        island = int(agent.session_id)
        if island == 1:
            await agent.call("write", path="program.py", content="SCORE = 5\nFEATURE = 0.5\n")
            yield usage(100)
            await agent.call("commit", description="neighbor")
            await agent.call("commit", description="neighbor unchanged")
            neighbor_done.set()
            return
        await neighbor_done.wait()
        yield usage(100)
        feedbacks.append(await agent.call("commit", description="first"))
        feedbacks.append(await agent.call("commit", description="second"))

    await run_task(scenario, islands=2, max_commits=2, migration_interval=1)

    assert "1-1" in feedback_section(feedbacks[0], "Migration candidates")
    assert "Migration candidates" not in feedbacks[1]


async def test_read_commit_rejects_unmigrated_commits_from_other_islands(run_task):
    """An island can read its own commits and commits migrated to it, but cannot
    probe other islands' commits by guessing their ids."""

    others_ready = asyncio.Event()
    completed_others = 0
    results = {}

    async def scenario(agent, prompt):
        nonlocal completed_others
        island = int(agent.session_id)
        if island == 0:
            await others_ready.wait()
            results["before_migration"] = await agent.call("read_commit", commit_id="1-1")
        await agent.call(
            "write",
            path="program.py",
            content=f"SCORE = {island + 1}\nFEATURE = {island / 4}\n",
        )
        yield usage(100)
        await agent.call("commit", description=f"island {island}")
        if island == 0:
            results["own"] = await agent.call("read_commit", commit_id="0-1")
            results["migrated"] = await agent.call("read_commit", commit_id="1-1")
            results["non_neighbor"] = await agent.call("read_commit", commit_id="2-1")
        else:
            completed_others += 1
            if completed_others == 3:
                others_ready.set()

    run_dir = await run_task(scenario, islands=4, migration_interval=1)
    records = {record["id"]: record for record in archive_records(run_dir)}

    assert results["before_migration"] == "error: unknown commit id '1-1'"
    assert records["0-1"]["behavior"]["read_commit_ids"] == []
    assert "SCORE = 1" in results["own"]
    assert "SCORE = 2" in results["migrated"]
    assert results["non_neighbor"] == "error: unknown commit id '2-1'"
