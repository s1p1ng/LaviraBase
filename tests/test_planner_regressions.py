import json
import unittest

from offline_support import PlannerDecisionError, PlannerRuntime, PlannerSettings
from vlnce_baselines.planner import apply_todo_updates, parse_navigation_decision
from vlnce_baselines.planner.json_utils import JsonObjectError, decode_json_object, MAX_REPLY_CHARS
from vlnce_baselines.planner.visual_response import parse_visual_response


def reply(action="navigate to left", **extra):
    return json.dumps(dict(action=action, **extra))


class ReplyRegressionTests(unittest.TestCase):
    def test_arrays_and_incomplete_extra_json_are_rejected(self):
        for value in ('[{"action":"left"}]', reply() + '{"unfinished":',
                      reply() + '}', '{"a":[1,2}', '{"a":NaN}', '{"a":Infinity}'):
            with self.subTest(value=value), self.assertRaises(JsonObjectError):
                decode_json_object(value)

    def test_reply_size_and_nesting_are_bounded(self):
        for value in ('x' * (MAX_REPLY_CHARS + 1), '{"x":' * 66 + '0' + '}' * 66):
            with self.assertRaises(JsonObjectError):
                decode_json_object(value)

    def test_escaped_quotes_and_nested_valid_json(self):
        value = {"a": {"b": ['text } \\"', "中文"]}}
        self.assertEqual(decode_json_object('Here is the "reply":\n' + json.dumps(value)), value)

    def test_invalid_decision_cannot_become_an_executable_action(self):
        decision = parse_navigation_decision('bad')
        self.assertFalse(decision.valid)
        with self.assertRaises(PlannerDecisionError):
            decision.to_dict()

    def test_empty_allowed_directions_do_not_enable_navigation(self):
        for allowed in ([], (), ['typo']):
            decision = parse_navigation_decision(reply(), allowed_directions=allowed)
            self.assertFalse(decision.valid)
            self.assertEqual(decision.direction, '')

    def test_giant_backtrack_id_is_rejected_without_integer_conversion(self):
        decision = parse_navigation_decision(reply('backtrack to ' + '9' * 5000), backtrack_ids=(0, 1))
        self.assertEqual(decision.error, 'backtrack_not_allowed')

    def test_retry_preserves_generator_waypoints_and_directions(self):
        runtime = PlannerRuntime(PlannerSettings(strict_decisions=True))
        decision = runtime.decide('bad', generate=lambda _: reply('backtrack to 2'),
                                  backtrack_ids=(i for i in (0, 2)),
                                  allowed_directions=(i for i in ('left', 'right')))
        self.assertTrue(decision.valid)
        self.assertEqual(decision.waypoint, 2)

    def test_boolean_switches_and_nonfinite_temperature_are_rejected(self):
        for settings in ({'todo_list_memory': 'False'}, {'strict_decisions': 1},
                         {'la_temperature': float('nan')}, {'la_temperature': True},
                         {'la_temperature': 3}, {'max_backtrack_records': 0}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                PlannerSettings(**settings)


class MemoryRegressionTests(unittest.TestCase):
    def test_completed_evidence_survives_invalid_update_and_removal(self):
        tasks = [{'content': 'Find chair', 'status': 'completed', 'result': 'Chair visible'}]
        result = apply_todo_updates(tasks, [
            {'index': 0, 'status': 'completed', 'result': ''},
            {'op': 'remove', 'index': 0}, {'op': 'rewrite', 'index': 0, 'content': 'Erase evidence'},
        ])
        self.assertEqual(result, tasks)

    def test_inserted_goals_start_pending_and_oversized_text_is_rejected(self):
        result = apply_todo_updates([], [
            {'op': 'add', 'content': 'New goal', 'status': 'completed', 'result': 'claimed'},
            {'op': 'add', 'content': 'x' * 513},
        ])
        self.assertEqual(result, [{'content': 'New goal', 'status': 'pending', 'result': ''}])

    def test_backtrack_snapshot_is_bounded_and_does_not_alias_metadata(self):
        runtime = PlannerRuntime(PlannerSettings(second_chance_backtrack=True, max_backtrack_records=3))
        records = [{'step': i, 'description': str(i)} for i in range(10)]
        runtime.set_backtrack_context(0, records, 'left')
        records[0]['description'] = 'mutated'
        self.assertIsNone(runtime.take_backtrack_context())
        self.assertFalse(runtime.mark_backtrack_arrived(1))
        self.assertTrue(runtime.mark_backtrack_arrived(0))
        context = runtime.take_backtrack_context()
        self.assertEqual([item['step'] for item in context['failed_path']], [0, 8, 9])
        self.assertEqual(context['failed_path'][0]['description'], '0')
        self.assertEqual(context['omitted_failed_records'], 7)
        self.assertEqual(context['previous_action'], 'left')
        self.assertIsNone(runtime.take_backtrack_context())

    def test_snapshots_do_not_expose_images_or_mutable_internal_state(self):
        runtime = PlannerRuntime(PlannerSettings(todo_list_memory=True))
        runtime.build_initial_plan('{"todos":[{"content":"Find door"}]}', 'find door')
        snapshot = runtime.snapshot()
        snapshot['todo_list'][0]['content'] = 'changed'
        snapshot['stats']['decisions'] = 100
        self.assertEqual(runtime.todo_list[0]['content'], 'Find door')
        self.assertEqual(runtime.stats['decisions'], 0)
        json.dumps(snapshot, allow_nan=False)


class VisualContractTests(unittest.TestCase):
    def test_valid_pixel_target(self):
        result = parse_visual_response(json.dumps({
            'action': 'NAVIGATE', 'bbox_2d': [10, 20, 50, 60], 'target': 'door'}), 100, 100)
        self.assertEqual(result['bbox_2d'], [10, 20, 50, 60])

    def test_invalid_targets_are_not_replaced_by_a_center_box(self):
        for bbox in (None, [1, 2], [True, 2, 5, 6], [4, 3, 2, 1],
                     [-1, 0, 20, 30], [1, 2, 101, 5], [1, 2, float('nan'), 5]):
            with self.subTest(bbox=bbox), self.assertRaises(PlannerDecisionError):
                parse_visual_response(json.dumps({'action': 'NAVIGATE', 'bbox_2d': bbox,
                                                  'target': 'door'}), 100, 100)

    def test_unknown_action_and_missing_target_are_rejected(self):
        for value in ({'action': 'JUMP', 'bbox_2d': [0, 0, 20, 20], 'target': 'door'},
                      {'action': 'STOP', 'bbox_2d': [0, 0, 20, 20]}):
            with self.assertRaises(PlannerDecisionError):
                parse_visual_response(json.dumps(value), 100, 100)


if __name__ == '__main__':
    unittest.main()
