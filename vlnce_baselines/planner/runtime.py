"""Stateful, model-agnostic orchestration for language-planning extensions."""

from dataclasses import asdict, dataclass
import math

from .memory import DEFAULT_MAX_TODO_ITEMS, apply_todo_updates, parse_initial_plan
from .navigation import DIRECTIONS, parse_navigation_decision


@dataclass(frozen=True)
class PlannerSettings:
    todo_list_memory: bool = False
    second_chance_backtrack: bool = False
    max_todo_items: int = DEFAULT_MAX_TODO_ITEMS
    max_retries: int = 2
    strict_decisions: bool = False
    la_temperature: float = 0.7
    max_backtrack_records: int = 8

    def __post_init__(self):
        for name in ("todo_list_memory", "second_chance_backtrack", "strict_decisions"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(name + " must be a boolean")
        if type(self.max_todo_items) is not int or self.max_todo_items < 1:
            raise ValueError("max_todo_items must be a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if type(self.max_backtrack_records) is not int or self.max_backtrack_records < 1:
            raise ValueError("max_backtrack_records must be a positive integer")
        if (type(self.la_temperature) not in (float, int)
                or not math.isfinite(self.la_temperature)
                or not 0 <= self.la_temperature <= 2):
            raise ValueError("la_temperature must be a finite number in [0, 2]")

    @property
    def structured(self):
        return self.strict_decisions or self.todo_list_memory or self.second_chance_backtrack


class PlannerRuntime:
    def __init__(self, settings=None):
        self.settings = settings or PlannerSettings()
        self.reset()

    def reset(self):
        self.todo_list = None
        self.pending_backtrack = None
        self.last_error = ""
        self.last_retries = 0
        self.stats = {
            "initial_plans": 0, "decisions": 0, "retries": 0,
            "invalid_decisions": 0, "invalid_initial_plans": 0,
            "backtracks_scheduled": 0, "backtracks_arrived": 0,
            "backtracks_cancelled": 0, "replans": 0,
        }

    def snapshot(self):
        """JSON-serializable diagnostics, deliberately excluding images and prompts."""
        return {
            "settings": asdict(self.settings), "stats": dict(self.stats),
            "todo_list": [dict(item) for item in (self.todo_list or [])],
            "last_error": self.last_error, "last_retries": self.last_retries,
            "backtrack_pending": self.pending_backtrack is not None,
        }

    def build_initial_plan(self, first_output, instruction, generate=None):
        plan = parse_initial_plan(
            first_output, instruction, max_items=self.settings.max_todo_items
        )
        retries = 0
        while not plan.valid and retries < self.settings.max_retries and generate is not None:
            self.last_error = plan.error
            output = generate(retries + 1)
            retries += 1
            plan = parse_initial_plan(
                output, instruction, max_items=self.settings.max_todo_items
            )
        self.todo_list = [dict(item) for item in plan.tasks]
        self.last_retries = retries
        self.last_error = plan.error
        self.stats["initial_plans"] += 1
        self.stats["invalid_initial_plans"] += int(not plan.valid)
        self.stats["retries"] += retries
        return plan

    def format_todo(self):
        if not self.todo_list:
            return "(empty)"
        lines = []
        for index, item in enumerate(self.todo_list):
            line = "[{}] ({}) {}".format(
                index, item.get("status", "pending"), item.get("content", "")
            )
            if item.get("status") == "completed" and item.get("result"):
                line += " => " + item["result"]
            lines.append(line)
        return "\n".join(lines)

    def _accept(self, decision):
        self.last_error = decision.error
        self.stats["decisions"] += 1
        self.stats["invalid_decisions"] += int(not decision.valid)
        if decision.valid:
            if self.settings.todo_list_memory and decision.todo_updates:
                self.todo_list = apply_todo_updates(
                    self.todo_list,
                    decision.todo_updates,
                    max_items=self.settings.max_todo_items,
                )
        return decision

    def parse_decision(self, text, allowed_directions=DIRECTIONS, backtrack_ids=()):
        self.last_retries = 0
        return self._accept(parse_navigation_decision(
            text,
            allowed_directions=allowed_directions,
            backtrack_ids=tuple(value for value in backtrack_ids if type(value) is int),
            max_todo_items=self.settings.max_todo_items,
        ))

    def decide(
        self,
        first_output,
        generate=None,
        allowed_directions=DIRECTIONS,
        backtrack_ids=(),
    ):
        """Validate *first_output*, retrying retryable failures via ``generate``."""
        # Materialize once: generators must not lose allowed IDs after a retry.
        backtrack_ids = tuple(value for value in backtrack_ids if type(value) is int)
        if allowed_directions is not None:
            if isinstance(allowed_directions, str):
                raise ValueError("allowed_directions must not be a string")
            allowed_directions = tuple(allowed_directions)
        decision = parse_navigation_decision(
            first_output,
            allowed_directions=allowed_directions,
            backtrack_ids=tuple(value for value in backtrack_ids if type(value) is int),
            max_todo_items=self.settings.max_todo_items,
        )
        retries = 0
        while decision.retryable and retries < self.settings.max_retries and generate is not None:
            self.last_error = decision.error
            output = generate(retries + 1)
            retries += 1
            decision = parse_navigation_decision(
                output,
                allowed_directions=allowed_directions,
                backtrack_ids=tuple(
                    value for value in backtrack_ids if type(value) is int
                ),
                max_todo_items=self.settings.max_todo_items,
            )
        self.last_retries = retries
        self.stats["retries"] += retries
        return self._accept(decision)

    def set_backtrack_context(self, target_waypoint, failed_path, previous_action="unknown"):
        if not self.settings.second_chance_backtrack:
            return False
        if type(target_waypoint) is not int or target_waypoint < 0:
            raise ValueError("target_waypoint must be a non-negative integer")
        records = [dict(item) for item in failed_path if isinstance(item, dict)]
        total = len(records)
        limit = self.settings.max_backtrack_records
        if total > limit:
            # Keep the first bad choice and recent end-of-path observations.
            records = records[:1] + records[-(limit - 1):] if limit > 1 else records[:1]
        self.pending_backtrack = {
            "target_waypoint": target_waypoint,
            "failed_path": records,
            "previous_action": previous_action if previous_action in DIRECTIONS else "unknown",
            "total_failed_records": total,
            "omitted_failed_records": total - len(records),
            "arrived": False,
        }
        self.stats["backtracks_scheduled"] += 1
        return True

    def mark_backtrack_arrived(self, waypoint):
        if self.pending_backtrack is None or type(waypoint) is not int:
            return False
        if self.pending_backtrack["target_waypoint"] != waypoint:
            return False
        if not self.pending_backtrack["arrived"]:
            self.stats["backtracks_arrived"] += 1
        self.pending_backtrack["arrived"] = True
        return True

    def clear_backtrack_context(self):
        if self.pending_backtrack is not None:
            self.stats["backtracks_cancelled"] += 1
        self.pending_backtrack = None

    def take_backtrack_context(self):
        if self.pending_backtrack is None or not self.pending_backtrack["arrived"]:
            return None
        context = self.pending_backtrack
        self.pending_backtrack = None
        self.stats["replans"] += 1
        return context
