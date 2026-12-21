# Language Planner Extensions for LaViRA

This package adds two opt-in language-planning capabilities to the original
LaViRA Habitat baseline. Both feature switches default to `False`. Shared
reliability fixes also affect legacy runs, so this package must not be described
as a bit-identical reproduction of the upstream implementation. Keep the original
archive when reporting the historical baseline.

## 1. TODO-list memory

`PLANNER.TODO_LIST_MEMORY=True`

The Language-Action (LA) model first creates a short checklist of pending
subgoals. Later LA calls receive the current checklist and may propose
structured edits in `todo_updates`. Accepted edits can:

- mark an item completed with a concrete observation;
- return an item to pending;
- rewrite or remove a pending item (completed evidence is retained);
- add or insert a new subgoal.

Plan updates are deterministic and validated outside the model. Invalid indices,
empty content, oversized plans, and completions without result text are ignored.
An existing completion is not erased by an invalid edit. Newly inserted items
always start pending. All edit indices refer to the list after previous edits.
Result text is a model-reported claim, NOT independently verified visual evidence.
The checklist is also supplied to the Vision-Action model as read-only context.

## 2. Second-chance backtrack

`PLANNER.SECOND_CHANCE_BACKTRACK=True`

When LA chooses `backtrack to <waypoint_id>`, LaVIRA records the abandoned path
from that waypoint. After the robot has physically returned, the next LA call
uses a dedicated replanning prompt containing:

- navigation history up to the revisited waypoint;
- fresh views at the current position;
- images and actions from the failed path;
- the previous decision made from that waypoint.

The returned direction must be one of the four valid navigation directions.
The context is consumable only after the rollout confirms arrival; timeout
cancels it. Failed-path context retains the original decision and at most eight
records (first and most recent); omission counts are explicit.
Malformed or invalid responses are retried without inventing `STOP` or another
backtrack target. Exhausted replies raise `PlannerDecisionError`, never an
executable fallback direction. Missing panorama images block before a request.

## Configuration

The extensions can be enabled independently through the trailing Habitat config
overrides accepted by `run_mp.py`:

```bash
PLANNER.TODO_LIST_MEMORY True
PLANNER.SECOND_CHANCE_BACKTRACK True
PLANNER.MAX_TODO_ITEMS 12
PLANNER.MAX_RETRIES 2
PLANNER.STRICT_DECISIONS True
PLANNER.LA_TEMPERATURE 0.7
PLANNER.MAX_BACKTRACK_RECORDS 8
```

This supports the ablation matrix:

| Run | TODO memory | Second-chance backtrack |
|---|---:|---:|
| Controlled baseline | False | False |
| TODO only | True | False |
| Backtrack only | False | True |
| Improved planner | True | True |

Use `STRICT_DECISIONS=True` and the same `LA_TEMPERATURE` for all four rows.
The controlled baseline therefore shares validation, retry rules, and the route
history fix with the enhanced variants. The legacy path defaults to strict mode
off and retains upstream LA prompts; it is an additional reference, not the
primary four-way ablation. See `configs/planner/` and `docs/EXPERIMENTS.md`.

## Reliability and diagnostics

Transport requests use a 60-second HTTP timeout and at most two retries with
SDK retries disabled. Permanent 4xx errors are not retried. The timeout is an
HTTP-client timeout, not an absolute episode wall-clock deadline. LA/VA content
validation has a separate two-retry budget. VA requires a valid target and a
nonempty pixel-space box; malformed output is not converted to a center target.
Models using normalized coordinates need an explicit adapter; no format is guessed.

Per-episode `planner_outcomes_<split>_r*_w*.json` stores status, settings,
TODO state and counters without images, credentials, or full prompts. A blocked
episode does not receive fabricated success metrics. The next episode is still
attempted, environments close in `finally`, and the worker ultimately fails if
any episode was blocked. `run_mp.py` refuses to publish a partial aggregate.

## Responsibility boundary

The language planner owns LA prompts, high-level direction/backtrack decisions,
TODO state, failed-path replanning, and safe parsing of those decisions.

It does not own semantic mapping, VA grounding, depth projection, FMM control,
or success metrics. Independent subgoal/STOP evidence verification remains a
separate verifier responsibility.

## Offline tests

The planner tests do not require Habitat, model endpoints, API keys, or a GPU:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The suite includes actual agent methods loaded via AST with dependency stubs,
actual rollout arrival/timeout branches, evaluation cleanup, and mocked transport.
These are offline integration checks, not Habitat or real-model evaluation.
