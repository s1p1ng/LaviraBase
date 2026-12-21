# Offline R2R planner experiments

Real Habitat evaluation has **not** been run by this tooling implementation.
Dry-run commands and unit-test fixtures are not experimental results. The tools
use only the Python standard library and do not import Habitat, torch, or OpenAI.

Run these commands from the repository root in the intended evaluation Python
environment. All paths and generated artifacts are local. These tools do not
upload files or send messages.

## Matched groups

`configs/planner/` contains full copies of
`vlnce_baselines/config/r2r.yaml` with these added planner settings:

| Group | TODO memory | Second-chance backtrack | Strict decisions |
| --- | --- | --- | --- |
| controlled_baseline | false | false | true |
| todo_only | true | false | true |
| backtrack_only | false | true | true |
| improved | true | true | true |
| legacy_baseline (optional) | false | false | false |

Every group uses LA temperature **0.7**, max retries **2**, max TODO items **12**,
and max backtrack records **8**. The optional legacy group is not a controlled
feature comparison: it retains the legacy decision parser. Core runtime must
honor these flags before interpreting any comparison.

## Print commands without evaluation

```powershell
python -B tools/planner_experiments.py --tag course_seed17_a --seed 17
```

`--tag` is mandatory and is an explicit experiment-name prefix. The default
mode only prints argument-vector-equivalent commands. It creates no output
directory and never calls an API. The default is **one worker**, one environment
per worker, with groups evaluated sequentially. `--workers 2` (alias
`--gpu-workers 2`) explicitly selects multiple GPU workers; the existing runner
assigns workers across visible CUDA devices. The tooling does not verify GPUs.

Every command explicitly overrides the same `TASK_CONFIG.SEED`, split, sampling
temperature, retry limits, and `EVAL.EPISODE_COUNT=-1` (all episodes allocated to
each worker, no new sampling). A fixed seed does not guarantee deterministic
remote model responses. Keep worker count, dataset, models/endpoints, API
implementation, and machine environment identical across groups. Endpoint and
credential configuration remains the responsibility of the evaluation stack;
these tools never inspect or print credentials.

Only the existing **R2R VLN-CE-v1** configuration is supported. There is no RxR
support or dataset conversion. For an existing customized R2R base:

```powershell
python -B tools/planner_experiments.py --tag custom_seed17_a --seed 17 --r2r-base configs/my_r2r.yaml
```

The custom base must reference an R2R task YAML with the existing simple scalar
dataset/scenes/ground-truth path keys. It is passed directly to `run_mp.py`, with
the matched planner and execution settings supplied as explicit trailing
overrides. Dataset, scenes, and nDTW ground-truth paths are also passed explicitly
so the runner's task-config reload cannot discard the paths checked by preflight.
The existence probe reads this scalar subset; it is not a general
YAML interpreter. The four checked-in full configs track the base at creation
time; review them if the upstream base changes.

## Read-only preflight

```powershell
python -B tools/planner_experiments.py --tag course_seed17_a --seed 17 --preflight
python -B tools/planner_experiments.py --tag course_seed17_a --seed 17 --preflight --required-path data/checkpoints/my_weights.pth
```

Preflight checks top-level dependency discoverability without importing those
dependencies, the dataset/ground-truth/scenes paths, the evaluation entrypoint,
optional extra paths, and output-tag availability. It reads no data contents or
credential values, makes no service requests, and writes no files. Exit code 1
means an existence check failed; 2 means invalid input/configuration.
Existence is not proof that assets are complete, compatible, or usable: CUDA,
checkpoint contents, dataset integrity, simulator compatibility, and live model
services are deliberately not tested. `--preflight` and `--execute` cannot be
combined.

## Explicitly launch a real evaluation

```powershell
python -B tools/planner_experiments.py --tag course_seed17_a --seed 17 --execute
```

This is the **only** mode that launches `run_mp.py`. The underlying evaluation
may call configured model services; opt in only when ready for real evaluation.
It uses `subprocess.run` with argument lists, `shell=False`, and the repository
as working directory. The tag directory is reserved atomically and must not
already exist. There is no overwrite/resume switch. Any failed child stops
later groups and leaves the manifest and partial evidence intact; use a new
tag for a deliberate new run.

Default output layout (customizable with `--output-root`):

```text
data/planner_experiments/course_seed17_a/
  experiment_manifest.json
  course_seed17_a_controlled_baseline/stats_ep_ckpt_val_unseen_r0_w1.json
  course_seed17_a_todo_only/stats_ep_ckpt_val_unseen_r0_w1.json
  course_seed17_a_backtrack_only/stats_ep_ckpt_val_unseen_r0_w1.json
  course_seed17_a_improved/stats_ep_ckpt_val_unseen_r0_w1.json
  results/...
  tensorboard/...
  video/...
  rgb/...
```

Checkpoint and evaluation-statistics prefixes intentionally match because the
existing runner reads both. The runner also maintains its existing local
`data/logs/running_log/` files with the tag-prefixed experiment name. Add
`--include-legacy` to explicitly include the fifth, unmatched legacy group.

## Validate and summarize real results

Choose the expected episode count independently from the actual requested R2R
split. It is mandatory: do not substitute the number of records that happened
to finish. The following example uses a shell variable rather than asserting a
dataset count:

```powershell
$expectedCount = 123  # replace with the independently verified split count
$runRoot = 'data/planner_experiments/course_seed17_a'
python -B tools/summarize_planner_results.py --split val_unseen --expected-count $expectedCount --group "controlled_baseline=$runRoot/course_seed17_a_controlled_baseline" --group "todo_only=$runRoot/course_seed17_a_todo_only" --group "backtrack_only=$runRoot/course_seed17_a_backtrack_only" --group "improved=$runRoot/course_seed17_a_improved" --output-prefix data/planner_reports/course_seed17_a
```

The summarizer recursively reads only matching
`stats_ep_ckpt_<split>_r<rank>_w<world>.json` worker files, never pre-averaged
`stats_ckpt_*.json`. It rejects duplicate JSON keys, duplicate episode IDs,
duplicate/invalid worker shards, inconsistent world sizes, missing/extra
episodes against `--expected-count`, and any difference in the **exact** episode
ID sets across supplied groups. Missing groups must be supplied explicitly;
the tool does not infer which experimental groups you intended to compare.

Each episode must have finite numeric `success`, `spl`, `ndtw`, `path_length`,
`distance_to_goal`, `steps_taken`, `oracle_success`, and `sdtw`. Booleans and
numeric strings are rejected. Rates are in [0, 1], success indicators are 0/1,
steps are integral, and lengths/distances are nonnegative. CSV/JSON means retain
these raw units: `success` is SR, `spl` is SPL, and `ndtw` is nDTW (not percent).
Normal unsuccessful completed episodes contribute SR=0; they are not dropped.

The core runtime's exact artifact name is
`planner_outcomes_<split>_r<rank>_w<world>.json`. It contains a dictionary keyed
by episode ID, with each value containing `status` (`covered` or `blocked`),
`error`, and `planner` snapshot. Covered records are accepted even when an
episode's success metric is zero. When these sidecars are present, their worker
names and exact episode ID union must agree with the statistics; duplicate IDs
and unknown statuses are rejected.

Blocked records are rejected both inside statistics and in local outcome
sidecars matching `*outcome*.json`, `*outcome*.jsonl`, `*failure*.json`,
`*failure*.jsonl`, or `planner_diagnostics*.json`. Sidecars can contain nested
records, for example `{"episode_id":"17","outcome":"blocked"}` or
`{"blocked_episodes":["17"]}`. A blocked episode cannot be hidden by a complete
metrics count. Preserve core runtime sidecars alongside the worker statistics.
Absence of sidecars is not proof that runtime outcome recording was enabled.
Different group directories may not reuse the same worker-statistics files.

Validation must pass for every supplied group before either report is created.
The output prefix produces `.json` (means, exact IDs, source/sidecar paths) and
`.csv` (one row per group), and refuses existing report files. No results are
fabricated, filled in, or extrapolated. Do not compare incomplete runs.

## Offline tests

```powershell
python -I -B tests/test_experiment_tools.py
```

The tests use stdlib `unittest`, temporary files, and fake subprocess/dependency
probes. They test matched overrides, default dry-run behavior, preflight,
exclusive execution directories, failed-worker handling, raw result
aggregation, invalid/duplicate/missing episodes, blocked outcomes, report
creation, and overwrite refusal. They do not run Habitat or make network calls.
