# Language Planner Extensions for LaViRA

This package adds two opt-in language-planning capabilities to the original
LaViRA Habitat baseline. Both switches default to `False`, so the official
baseline remains directly reproducible for comparison.

## 1. TODO-list memory

`PLANNER.TODO_LIST_MEMORY=True`

The Language-Action (LA) model first creates a short checklist of pending
subgoals. Later LA calls receive the current checklist and may propose
structured edits in `todo_updates`. Accepted edits can:

- mark an item completed with a concrete observation;
- return an item to pending;
- rewrite or remove a pending item;
- add or insert a new subgoal.

Plan updates are deterministic and validated outside the model. Invalid indices,
empty content, oversized plans, and completions without evidence are ignored.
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
Malformed or invalid responses are retried without inventing `STOP` or another
backtrack target.

## Configuration

The extensions can be enabled independently through the trailing Habitat config
overrides accepted by `run_mp.py`:

```bash
PLANNER.TODO_LIST_MEMORY True
PLANNER.SECOND_CHANCE_BACKTRACK True
PLANNER.MAX_TODO_ITEMS 12
PLANNER.MAX_RETRIES 2
```

This supports the ablation matrix:

| Run | TODO memory | Second-chance backtrack |
|---|---:|---:|
| Official baseline | False | False |
| TODO only | True | False |
| Backtrack only | False | True |
| Improved planner | True | True |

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
