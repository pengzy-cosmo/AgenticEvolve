# AgenticEvolve

Evolutionary program search with persistent LLM agents.

Paper: [arXiv:2610.31326](https://arxiv.org/abs/2610.31326)

![Architecture](https://raw.githubusercontent.com/pengzy-cosmo/AgenticEvolve/main/docs/architecture.png)

Each island has its own agent and persistent workspace. Between commits, the agent can run analysis scripts and reuse their results, even after context compaction. Only `program.py` is submitted for formal evaluation. The archive records every commit and maintains a MAP-Elites grid per island. Islands receive elites from their ring neighbors through migration.

## Installation

Requires Python 3.12+.

```bash
uv add python-agentic-evolve
# or
pip install python-agentic-evolve
```

Candidate programs, analysis scripts, and evaluators run in the same Python environment as `agentic-evolve`, so install any packages your task needs (such as `numpy` or `scipy`) into that environment.

## Quick start

```bash
export DEEPSEEK_API_KEY=...
agentic-evolve path/to/config.yaml
```

`--override` merges a second YAML file over the config: dictionaries merge, other values replace.

```bash
agentic-evolve path/to/config.yaml --override override.yaml
```

Settings and defaults: [CONFIG.md](https://github.com/pengzy-cosmo/AgenticEvolve/blob/main/CONFIG.md).

## Examples

| Example | Task |
|---|---|
| [circle_packing](https://github.com/pengzy-cosmo/AgenticEvolve/tree/main/examples/circle_packing) | 26 circles in the unit square, maximizing the sum of radii. The minimal task directory. |
| [online_bin_packing](https://github.com/pengzy-cosmo/AgenticEvolve/tree/main/examples/online_bin_packing) | A priority rule for online bin packing, in FunSearch's setting. |
| [dynamic_job_shop](https://github.com/pengzy-cosmo/AgenticEvolve/tree/main/examples/dynamic_job_shop) | A dispatching rule for a dynamic job shop, against a published rule. |
| [symbolic_regression](https://github.com/pengzy-cosmo/AgenticEvolve/tree/main/examples/symbolic_regression) | The equation behind an oscillator's data, under the LLM-SRBench protocol. |

From a clone of this repository:

```bash
uv sync
uv run agentic-evolve examples/online_bin_packing/config.yaml
```

## Defining a task

```
config.yaml         description, paths, settings
initial_program.py  starting program.py
evaluator.py        evaluate(program_path) -> dict with the fitness field and
                    the feature fields, each feature in [0, 1]
resources/          optional public data, solver code, and notes
openevolve.yaml     optional OpenEvolve settings for the comparison driver
```

`task.description` defines the task: state the function interface, execution rules, evaluation protocol, and meaning of each metric. Use `task.resources` for public files. They are listed in the system prompt, available through the `read` tool, and copied next to the program for each analysis run and evaluation. The candidate program can import Python modules from `resources/`. The original files are read-only; changes to execution copies are discarded after each execution.

Analysis scripts can save intermediate results in the workspace and write fitted constants directly into `program.py`. Each formal evaluation starts in a fresh directory with only `program.py` and the task resources. Include everything the candidate needs beyond those resources in `program.py`.

To reuse an archived program without copying source through the model, the agent can call `read_commit` with `save_to="program.py"` to replace the current candidate or `save_to="previous.py"` to compare versions. Both forms write the complete source, even when the preview is truncated.

Keep private evaluator inputs, such as hidden instances and reference values, beside the evaluator and outside the resources directory.

## Run directory

```
runs/<timestamp>/
  config.yaml    effective config
  task/          snapshot of the task directory
  initial.json   evaluation of the initial program
  archive.jsonl  every commit, code inlined
  best.py        global best program
  best.json      its id, metrics, description
  sessions/      model conversations, one directory per session
  workspaces/    working files, one directory per island
  run.log
```

Runs store token counts. Cost is estimated at plot time from the mycode model catalog.

## Notes

- OS sandboxing uses the built-in `sandbox-exec` on macOS and requires `bubblewrap` with unprivileged user namespaces on Linux. Windows runs without an OS sandbox. See [CONFIG.md](https://github.com/pengzy-cosmo/AgenticEvolve/blob/main/CONFIG.md) for sandbox settings.
- For the paper's experiment matrices and baseline runners, see [experiments/README.md](https://github.com/pengzy-cosmo/AgenticEvolve/blob/main/experiments/README.md).

## Citation

The experiments in the paper used tags `v0.1.0` to `v0.2.1`. Their source and run records are archived on [Zenodo](https://doi.org/10.5281/zenodo.23561528).

```bibtex
@misc{peng2026agenticevolve,
  title         = {AgenticEvolve: Evolutionary Program Search with Persistent Language Model Agents that Design and Run Experiments},
  author        = {Peng, Ze-Yu and Lan, Qing-Yu and Wang, Zhan-He and Zhang, Jun and Piao, Yun-Song},
  year          = {2026},
  eprint        = {2610.31326},
  archivePrefix = {arXiv},
  primaryClass  = {cs.NE},
}
```

## License

MIT. See [LICENSE](https://github.com/pengzy-cosmo/AgenticEvolve/blob/main/LICENSE).

## Development

```bash
uv sync
uv run ruff format .
uv run ruff check .
uv run ty check
uv run pytest
```
