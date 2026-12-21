import json
from pathlib import Path
import sys
from types import ModuleType
import unittest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The real package initializer imports Habitat and every evaluation dependency.
# Expose only the package path so planner tests stay fully offline.
_package = ModuleType("vlnce_baselines")
_package.__path__ = [str(ROOT / "vlnce_baselines")]
sys.modules.setdefault("vlnce_baselines", _package)

from vlnce_baselines.planner import (  # noqa: E402
    PlannerRuntime,
    PlannerSettings,
    apply_todo_updates,
    parse_initial_plan,
    parse_navigation_decision,
)
from vlnce_baselines.utils import prompts  # noqa: E402


def reply(**changes):
    value = {
        "progress_analysis": "The hallway is visible",
        "reasoning": "The left doorway continues toward the room",
        "action": "navigate to left",
        "todo_updates": [],
    }
    value.update(changes)
    return json.dumps(value)


class NavigationParsingTests(unittest.TestCase):
    def parse(self, text, allowed=("forward", "left", "right", "behind"), ids=()):
        return parse_navigation_decision(
            text, allowed_directions=allowed, backtrack_ids=ids, max_todo_items=4
        )

    def test_valid_direction_from_fenced_reply(self):
        result = self.parse(
            "Reasoning first.\n```json\n"
            + reply(action="  NAVIGATE   TO   RIGHT ")
            + "\n```"
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.to_dict()["action"], "NAVIGATE")
        self.assertEqual(result.direction, "right")
        self.assertEqual(result.progress_analysis, "The hallway is visible")

    def test_plain_direction_and_braces_inside_string_are_supported(self):
        self.assertEqual(self.parse(reply(action="behind")).direction, "behind")
        result = self.parse(reply(reasoning="Avoid the {decoy} door"))
        self.assertTrue(result.valid)
        self.assertEqual(result.reasoning, "Avoid the {decoy} door")

    def test_invalid_ambiguous_or_duplicate_json_is_retryable(self):
        for text in (
            "",
            "not json",
            '{"action":"navigate to left","action":"right"}',
            '{"action":{"text":"left"},"action":"right"}',
            reply() + reply(),
            '{"action":',
        ):
            with self.subTest(text=text):
                result = self.parse(text)
                self.assertFalse(result.valid)
                self.assertTrue(result.retryable)
                self.assertEqual(result.error, "invalid_json")
                self.assertEqual(result.direction, "forward")

    def test_invalid_and_unavailable_direction_are_rejected(self):
        for action in ("jump left", "", "stop", 17, None):
            with self.subTest(action=action):
                self.assertEqual(self.parse(reply(action=action)).error, "invalid_action")
        blocked = self.parse(reply(action="navigate to forward"), allowed=("left", "right"))
        self.assertEqual(blocked.error, "direction_not_allowed")
        self.assertEqual(blocked.direction, "left")

    def test_backtrack_requires_an_available_waypoint(self):
        accepted = self.parse(reply(action="backtrack to waypoint 2"), ids=(0, 2))
        self.assertTrue(accepted.valid)
        self.assertEqual(accepted.action, "BACKTRACK")
        self.assertEqual(accepted.waypoint, 2)
        self.assertEqual(accepted.to_dict()["action"], "BACKTRACK")

        for action in ("backtrack to -1", "backtrack now", "backtrack to two"):
            with self.subTest(action=action):
                self.assertEqual(self.parse(reply(action=action)).error, "invalid_action")
        for waypoint in (1, 3, 99):
            with self.subTest(waypoint=waypoint):
                result = self.parse(reply(action="backtrack to " + str(waypoint)), ids=(0, 2))
                self.assertEqual(result.error, "backtrack_not_allowed")
                self.assertEqual(result.action, "NAVIGATE")

    def test_todo_payload_is_bounded_and_non_objects_are_dropped(self):
        updates = [
            {"index": index, "status": "pending"} for index in range(8)
        ]
        result = self.parse(reply(todo_updates=updates + [None, "bad"]))
        self.assertEqual(len(result.todo_updates), 4)
        self.assertTrue(all(isinstance(item, dict) for item in result.todo_updates))
        self.assertEqual(self.parse(reply(todo_updates={"index": 0})).todo_updates, ())


class PlanMemoryTests(unittest.TestCase):
    def test_initial_plan_is_pending_and_bounded(self):
        text = json.dumps({
            "todos": [
                {"content": " Enter hall ", "status": "completed", "result": "seen"},
                {"content": ""},
                {"content": "Turn toward kitchen"},
                {"content": "Reach fridge"},
            ]
        })
        plan = parse_initial_plan(text, "go to the fridge", max_items=2)
        self.assertTrue(plan.valid)
        self.assertEqual([item["content"] for item in plan.tasks], ["Enter hall", "Turn toward kitchen"])
        self.assertTrue(all(item["status"] == "pending" for item in plan.tasks))

    def test_invalid_initial_plan_gets_one_pending_fallback(self):
        for text in ("", "{}", '{"todos":[]}', '{"todos":[{"content":""}]}'):
            with self.subTest(text=text):
                plan = parse_initial_plan(text, "go to the kitchen")
                self.assertFalse(plan.valid)
                self.assertEqual(plan.tasks[0]["content"], "go to the kitchen")
                self.assertEqual(plan.tasks[0]["status"], "pending")

    def test_completion_requires_evidence_and_input_is_not_mutated(self):
        tasks = [
            {"content": "Enter hall", "status": "pending", "result": ""},
            {"content": "Find chair", "status": "pending", "result": ""},
        ]
        original = [dict(item) for item in tasks]
        result = apply_todo_updates(
            tasks,
            [
                {"index": 0, "status": "completed", "result": "  "},
                {"index": 1, "status": "completed", "result": "Chair by the window"},
            ],
            max_items=4,
        )
        self.assertEqual(tasks, original)
        self.assertEqual(result[0]["status"], "pending")
        self.assertEqual(result[1]["status"], "completed")
        self.assertEqual(result[1]["result"], "Chair by the window")

    def test_bool_indices_and_malformed_operations_are_ignored(self):
        tasks = [{"content": "Enter hall", "status": "pending", "result": ""}]
        result = apply_todo_updates(
            tasks,
            [
                None,
                "bad",
                {"index": False, "status": "completed", "result": "no"},
                {"op": "remove", "index": True},
                {"op": "rewrite", "index": 0, "content": ""},
                {"op": "unknown", "index": 0},
                {"op": "add", "index": 9, "content": "too far"},
                {"op": "add", "index": False, "content": "bool index"},
            ],
            max_items=4,
        )
        self.assertEqual(result, tasks)

    def test_insert_remove_and_rewrite_use_updated_indices(self):
        tasks = [
            {"content": "Enter hall", "status": "completed", "result": "at waypoint one"},
            {"content": "Find chair", "status": "pending", "result": ""},
        ]
        result = apply_todo_updates(
            tasks,
            [
                {"op": "rewrite", "index": 0, "content": "Should not change"},
                {"op": "insert", "index": 1, "content": "Check left door"},
                {"op": "remove", "index": 1},
                {"op": "rewrite", "index": 1, "content": "Find the red chair"},
                {"op": "add", "content": "Approach chair"},
            ],
            max_items=8,
        )
        self.assertEqual(
            [item["content"] for item in result],
            ["Enter hall", "Find the red chair", "Approach chair"],
        )

    def test_plan_limit_blocks_additions_but_allows_edits(self):
        tasks = [
            {"content": "One", "status": "pending", "result": ""},
            {"content": "Two", "status": "pending", "result": ""},
        ]
        result = apply_todo_updates(
            tasks,
            [
                {"op": "add", "content": "Blocked"},
                {"index": 0, "status": "completed", "result": "Observed one"},
            ],
            max_items=2,
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["status"], "completed")


class PlannerRuntimeTests(unittest.TestCase):
    def test_todo_memory_starts_empty_and_is_optional(self):
        off = PlannerRuntime(PlannerSettings())
        self.assertFalse(off.settings.structured)
        self.assertIsNone(off.todo_list)
        self.assertEqual(off.format_todo(), "(empty)")

        on = PlannerRuntime(PlannerSettings(todo_list_memory=True, max_todo_items=3))
        output = json.dumps({"todos": [
            {"content": "Exit room"},
            {"content": "Find elevator"},
            {"content": "Approach elevator"},
            {"content": "Overflow"},
        ]})
        plan = on.build_initial_plan(output, "take the elevator")
        self.assertTrue(plan.valid)
        self.assertEqual(len(on.todo_list), 3)
        self.assertEqual(on.last_retries, 0)
        self.assertEqual(len(on.format_todo().splitlines()), 3)

    def test_initial_plan_retry_is_bounded(self):
        runtime = PlannerRuntime(PlannerSettings(
            todo_list_memory=True, max_retries=1, max_todo_items=3
        ))
        outputs = iter([json.dumps({"todos": [{"content": "Find bed"}]})])
        plan = runtime.build_initial_plan("bad", "find the bed", generate=lambda _n: next(outputs))
        self.assertTrue(plan.valid)
        self.assertEqual(runtime.last_retries, 1)
        self.assertEqual(runtime.todo_list[0]["content"], "Find bed")

    def test_decision_retry_repairs_and_updates_todo_atomically(self):
        runtime = PlannerRuntime(PlannerSettings(todo_list_memory=True, max_retries=2))
        runtime.todo_list = [
            {"content": "Find chair", "status": "pending", "result": ""}
        ]
        good = reply(todo_updates=[
            {"index": False, "status": "completed", "result": "bad index"},
            {"index": 0, "status": "completed", "result": "Chair visible ahead"},
        ])
        decision = runtime.decide("not json", generate=lambda _n: good)
        self.assertTrue(decision.valid)
        self.assertEqual(decision.direction, "left")
        self.assertEqual(runtime.last_retries, 1)
        self.assertEqual(runtime.todo_list[0]["status"], "completed")

    def test_exhausted_retries_fall_back_without_todo_mutation(self):
        runtime = PlannerRuntime(PlannerSettings(todo_list_memory=True, max_retries=2))
        runtime.todo_list = [
            {"content": "Find chair", "status": "pending", "result": ""}
        ]
        calls = []

        def fail(attempt):
            calls.append(attempt)
            return reply(action="navigate to forward", allowed="bad")

        decision = runtime.decide(
            "bad",
            generate=fail,
            allowed_directions=("left", "right"),
            backtrack_ids=(),
        )
        self.assertFalse(decision.valid)
        self.assertEqual(calls, [1, 2])
        self.assertEqual(runtime.last_retries, 2)
        self.assertEqual(decision.direction, "left")
        self.assertEqual(runtime.todo_list[0]["status"], "pending")

    def test_todo_updates_ignored_when_memory_disabled(self):
        runtime = PlannerRuntime(PlannerSettings(second_chance_backtrack=True))
        runtime.todo_list = [
            {"content": "Find chair", "status": "pending", "result": ""}
        ]
        decision = runtime.decide(reply(todo_updates=[
            {"index": 0, "status": "completed", "result": "claimed"}
        ]))
        self.assertTrue(decision.valid)
        self.assertEqual(runtime.todo_list[0]["status"], "pending")

    def test_backtrack_context_is_scheduled_taken_and_reset(self):
        runtime = PlannerRuntime(PlannerSettings(second_chance_backtrack=True))
        failed = [{"step": 20, "description": "wrong door"}]
        self.assertTrue(runtime.set_backtrack_context(1, failed))
        self.assertIsNone(runtime.take_backtrack_context())
        self.assertTrue(runtime.mark_backtrack_arrived(1))
        self.assertEqual(runtime.take_backtrack_context()["target_waypoint"], 1)
        self.assertIsNone(runtime.take_backtrack_context())

        runtime.set_backtrack_context(0, failed)
        runtime.clear_backtrack_context()
        self.assertIsNone(runtime.take_backtrack_context())

        runtime.todo_list = [{"content": "x", "status": "pending", "result": ""}]
        runtime.set_backtrack_context(0, failed)
        runtime.reset()
        self.assertIsNone(runtime.todo_list)
        self.assertIsNone(runtime.pending_backtrack)

        disabled = PlannerRuntime(PlannerSettings())
        self.assertFalse(disabled.set_backtrack_context(0, failed))

    def test_replan_cannot_select_backtrack_without_allowed_ids(self):
        runtime = PlannerRuntime(PlannerSettings(second_chance_backtrack=True))
        decision = runtime.parse_decision(
            reply(action="backtrack to 0"), backtrack_ids=()
        )
        self.assertEqual(decision.action, "NAVIGATE")
        self.assertEqual(decision.error, "backtrack_not_allowed")

    def test_prompt_templates_format_with_literal_json_braces(self):
        generator = prompts.LA_TODO_GENERATOR_PROMPT.format(
            instruction="find the chair", max_items=12
        )
        self.assertIn('"todos"', generator)
        guidance = prompts.LA_TODO_UPDATE_GUIDANCE.format(todo_list="[0] (pending) Find chair")
        self.assertIn("todo_updates", guidance)
        replan = prompts.LA_PROMPT_BACKTRACK_REPLAN.format(
            instruction="find the chair", previous_action="left"
        )
        self.assertIn("second-chance", replan)

    def test_settings_reject_invalid_values(self):
        for kwargs in (
            dict(max_todo_items=0),
            dict(max_todo_items=True),
            dict(max_retries=-1),
            dict(max_retries=False),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    PlannerSettings(**kwargs)


if __name__ == "__main__":
    unittest.main()
