"""Stateful, model-agnostic orchestration for language-planning extensions."""

from dataclasses import dataclass

from .memory import DEFAULT_MAX_TODO_ITEMS, apply_todo_updates, parse_initial_plan
from .navigation import DIRECTIONS, parse_navigation_decision


@dataclass(frozen=True)
class PlannerSettings:
    todo_list_memory: bool = False
    second_chance_backtrack: bool = False
    max_todo_items: int = DEFAULT_MAX_TODO_ITEMS
    max_retries: int = 2

    def __post_init__(self):
        if type(self.max_todo_items) is not int or self.max_todo_items < 1:
            raise ValueError("max_todo_items must be a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")

    @property
    def structured(self):
        return self.todo_list_memory or self.second_chance_backtrack


class PlannerRuntime:
    def __init__(self, settings=None):
        self.settings = settings or PlannerSettings()
        self.reset()

    def reset(self):
        self.todo_list = None
        self.pending_backtrack = None
        self.last_error = ""
        self.last_retries = 0

    def build_initial_plan(self, first_output, instruction, generate=None):
        plan = parse_initial_plan(
            first_output, instruction, max_items=self.settings.max_todo_items
        )
        retries = 0
        while not plan.valid and retries < self.settings.max_retries and generate is not None:
            output = generate(retries + 1)
            retries += 1
            plan = parse_initial_plan(
                output, instruction, max_items=self.settings.max_todo_items
            )
        self.todo_list = [dict(item) for item in plan.tasks]
        self.last_retries = retries
        self.last_error = plan.error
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
        decision = parse_navigation_decision(
            first_output,
            allowed_directions=allowed_directions,
            backtrack_ids=tuple(value for value in backtrack_ids if type(value) is int),
            max_todo_items=self.settings.max_todo_items,
        )
        retries = 0
        while decision.retryable and retries < self.settings.max_retries and generate is not None:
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
        return self._accept(decision)

    def set_backtrack_context(self, target_waypoint, failed_path):
        if not self.settings.second_chance_backtrack:
            return False
        self.pending_backtrack = {
            "target_waypoint": target_waypoint,
            "failed_path": list(failed_path),
        }
        return True

    def clear_backtrack_context(self):
        self.pending_backtrack = None

    def take_backtrack_context(self):
        context = self.pending_backtrack
        self.pending_backtrack = None
        return context
