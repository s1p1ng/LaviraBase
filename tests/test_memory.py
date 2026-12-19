import json
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from extensions.backtrack import capture_failure
from extensions.memory import MemoryOptions, NavigationMemory
from extensions.stop import DepthSettings


def waypoint(step, heading=0.0):
    image = np.full((24, 32, 3), step, dtype=np.uint8)
    depth = np.full((24, 32, 1), 0.1, dtype=np.float32)
    frames = []
    for angle in (0, 90, 180, 270):
        frames.append(dict(rgb=image, depth=depth, angle=angle))
    return dict(step=step, heading=heading, panorama_frames=frames, init_image=image,
                dir_image=image, direction_decision="left", world_coords=(step, step))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(todos=[dict(content="Enter the lounge", status="completed"),
                               dict(content="Stop by the sofa")])
        self.claim = dict(index=0, status="completed", result="Planner observation")
        self.check = dict(index=0, supported=True, observation="Sofa and rug inside", view="left")
        self.endpoint = dict(decision="STOP", at_endpoint=True, view="forward",
                             observation="Sofa is immediately ahead")
        self.object_stop = dict(decision="STOP", visible=True, view="right", bbox_2d=[0, 0, 1000, 1000])
        self.points = [waypoint(12)]
        self.frames = self.points[0]["panorama_frames"]

    def start(self, *responses, **options):
        messages = []
        for response in responses:
            if isinstance(response, Exception):
                messages.append(response)
            else:
                messages.append(json.dumps(response))
        self.generate = Mock(side_effect=messages)
        self.memory = NavigationMemory(MemoryOptions(**options), self.generate, Mock(return_value="png"))
        self.memory.reset("a", "Cross the lounge and stop by the sofa.")
        return self.memory

    def test_initialization_once_and_reuse_without_extra_calls(self):
        memory = self.start(self.plan, todo=True)
        text = memory.planning_context(self.points)[-1]["text"]
        self.assertIn("[0] pending | Enter the lounge", text)
        self.assertIn("todo_updates", text)
        memory.apply_updates(self.points, [self.claim])
        text = memory.planning_context(self.points)[-1]["text"]
        self.assertIn("[0] completed | Enter the lounge | Planner observation", text)
        self.generate.assert_called_once()
        request = self.generate.call_args.kwargs
        self.assertTrue(request["use_la"])
        self.assertEqual(len(request["messages"][0]["content"]), 9)

    def test_invalid_initialization_falls_back_to_instruction(self):
        for response in ({}, dict(todos=[None, 7]), dict(todos="bad"), []):
            memory = self.start(response, todo=True)
            memory.planning_context(self.points)
            self.assertEqual(memory.tasks, [dict(content=memory.instruction, status="pending", result="")])

    def test_all_valid_flag_combinations(self):
        for todo, scb, review, stop in product((False, True), repeat=4):
            options = dict(todo=todo, second_chance=scb, verify_subgoals=review, verify_stop=stop)
            with self.subTest(**options):
                if review and not todo:
                    with self.assertRaises(ValueError):
                        MemoryOptions(**options)
                    continue
                responses = []
                if todo:
                    responses.append(self.plan)
                if review:
                    responses.append(dict(checks=[self.check]))
                if stop:
                    responses.append(dict(decision="CONTINUE"))
                memory = self.start(*responses, **options)
                self.assertEqual(bool(memory.planning_context(self.points)), todo)
                memory.apply_updates(self.points, [self.claim])
                if todo:
                    expected = self.check["observation"] if review else self.claim["result"]
                    self.assertEqual(memory.tasks[0]["result"], expected)
                memory.begin_backtrack(self.points + [waypoint(22)], 0)
                self.assertEqual(memory.returning, scb)
                self.assertEqual(memory.confirm_stop(self.frames, 30), not stop)
                self.assertEqual(self.generate.call_count, len(responses))

    def test_batch_review_hides_planner_claims(self):
        checks = [self.check, dict(self.check, index=1, supported=False)]
        memory = self.start(self.plan, dict(checks=checks), todo=True, verify_subgoals=True)
        memory.planning_context(self.points)
        memory.apply_updates(self.points, [self.claim, dict(self.claim, index=1)])
        self.assertEqual(self.generate.call_count, 2)
        prompt = self.generate.call_args.kwargs["messages"][0]["content"][0]["text"]
        self.assertNotIn(self.claim["result"], prompt)
        self.assertEqual(memory.tasks[1]["status"], "pending")
        self.assertIn("Subgoals 1 remain pending", memory.planning_context(self.points)[-1]["text"])
        self.assertNotIn("remain pending", memory.planning_context(self.points)[-1]["text"])

    def test_replayed_view_cannot_attest_current_location(self):
        memory = self.start(self.plan, todo=True, verify_subgoals=True)
        memory.planning_context(self.points)
        self.points[0]["is_revisit"] = True
        memory.apply_updates(self.points, [self.claim])
        self.assertEqual(memory.events[-1]["reason"], "missing_views")
        self.generate.assert_called_once()

    def test_timeout_is_not_positive_evidence(self):
        memory = self.start(self.plan, TimeoutError(), ConnectionError(),
                            todo=True, verify_subgoals=True, verify_stop=True)
        memory.planning_context(self.points)
        with self.assertLogs("extensions.memory", level="WARNING"):
            memory.apply_updates(self.points, [self.claim])
            self.assertFalse(memory.confirm_stop(self.frames, 44))
        self.assertEqual(memory.tasks[0]["status"], "pending")

    def test_stop_requires_route_endpoint(self):
        memory = self.start(self.object_stop, dict(self.endpoint, view="history_1"),
                            dict(self.endpoint, at_endpoint="yes"), self.endpoint, verify_stop=True)
        for step in (12, 15, 18):
            self.assertFalse(memory.confirm_stop(self.frames, step))
        self.assertEqual(memory.events[-1]["recovery"], "REPLAN")
        self.assertTrue(memory.confirm_stop(self.frames, 21))
        self.assertEqual(memory.stop.failures, 0)
        self.assertEqual(memory.stop.feedback, "")

    def test_object_stop_uses_matching_depth(self):
        memory = self.start(self.object_stop, self.object_stop, self.object_stop,
                            verify_stop=True, object_depth=DepthSettings())
        self.frames[-1]["depth"][:] = 0.5
        self.assertFalse(memory.confirm_stop(self.frames, 20))
        self.assertEqual(memory.events[-1]["reason"], "too_far")
        self.frames[-1]["depth"][:] = 0.1
        self.assertTrue(memory.confirm_stop(self.frames, 32))
        self.assertAlmostEqual(memory.events[-1]["distance_m"], 0.59, places=5)
        del self.frames[-1]["depth"]
        self.assertFalse(memory.confirm_stop(self.frames, 44))
        self.assertEqual(memory.events[-1]["reason"], "missing_depth")

    def test_no_images_no_review(self):
        memory = self.start(verify_stop=True)
        self.assertFalse(memory.confirm_stop([], 14))
        self.generate.assert_not_called()

    def test_expired_stop_request_and_single_feedback(self):
        memory = self.start(verify_stop=True)
        self.assertFalse(memory.timeout(43, True))
        self.assertEqual(memory.events[-1]["reason"], "target_timeout")
        self.assertIn("timed out", memory.planning_context(self.points)[0]["text"])
        self.assertEqual(memory.planning_context(self.points), [])
        self.generate.assert_not_called()

    def test_disabled_verifier_preserves_original_stop(self):
        memory = self.start()
        self.assertTrue(memory.timeout(43, True))
        self.assertFalse(memory.timeout(43, False))
        self.assertEqual(memory.events, [])

    def test_config_switches_and_depth_units(self):
        original = SimpleNamespace(EVAL=SimpleNamespace())
        self.assertEqual(MemoryOptions.from_config(original), MemoryOptions())
        switches = SimpleNamespace(USE_TODO_LIST=True, BACKTRACK_SECOND_CHANCE=True,
                                   USE_STOP_VERIFIER=True, USE_SUBGOAL_VERIFIER=True)
        config = SimpleNamespace(EVAL=switches)
        self.assertIsNone(MemoryOptions.from_config(config).object_depth)
        sensor = SimpleNamespace(MIN_DEPTH=0.2, MAX_DEPTH=8.0, NORMALIZE_DEPTH=False)
        config.TASK_TYPE = "OBJNAV"
        config.TASK_CONFIG = SimpleNamespace(
            SIMULATOR=SimpleNamespace(DEPTH_SENSOR=sensor), TASK=SimpleNamespace(SUCCESS_DISTANCE=0.9)
        )
        self.assertEqual(MemoryOptions.from_config(config).object_depth, DepthSettings(0.2, 8., False, 0.9))

    def test_episode_reset(self):
        memory = self.start(self.plan, self.plan, todo=True, second_chance=True, verify_stop=True)
        memory.planning_context(self.points)
        memory.apply_updates(self.points, [dict(self.claim, result="")])
        memory.timeout(18, True)
        memory.begin_backtrack(self.points + [waypoint(25)], 0)
        memory.reset("b", "Walk to the door")
        self.assertIsNone(memory.tasks)
        self.assertIsNone(memory.failed_path)
        self.assertFalse(memory.returning)
        self.assertEqual(memory.events, [])
        self.assertEqual(memory.stop.failures, 0)
        self.assertFalse(memory.todo_feedback)
        self.assertFalse(memory.stop.feedback)
        memory.planning_context(self.points)
        self.assertEqual(memory.events[0]["episode_id"], "b")
        self.assertEqual(self.generate.call_count, 2)


class BacktrackTests(unittest.TestCase):
    def setUp(self):
        self.points = [waypoint(i) for i in range(12)]
        self.memory = NavigationMemory(MemoryOptions(second_chance=True), Mock(), Mock(return_value="png"))

    def test_invalid_target_is_rejected(self):
        for index in (-1, True, 11, 12, "0", None):
            self.assertIsNone(capture_failure(self.points, index))
        self.points[2]["direction_decision"] = "up"
        self.assertIsNone(capture_failure(self.points, 2))

    def test_bounded_snapshot_keeps_ends_in_order(self):
        path = capture_failure(self.points, 2)
        self.assertEqual(len(path.images), 10)
        self.points[2]["dir_image"][:] = 99
        self.points.clear()
        values = [img[0, 0, 0] for name, img in path.images.items() if name.startswith("failed_")]
        self.assertEqual(values, sorted(values))
        self.assertEqual((values[0], values[-1]), (2, 11))
        self.assertEqual(path.images["departure_left"][0, 0, 0], 2)

    def test_replan_after_arrival_only(self):
        self.memory.begin_backtrack(self.points, 3)
        self.assertEqual(self.memory.planning_context(self.points), [])
        self.assertEqual(len(self.points), 12)
        self.memory.arrived(self.points)
        self.assertEqual(len(self.points), 3)
        self.points.append(waypoint(17, heading=90))
        self.assertEqual(self.points[3]["step"], 17)
        content = self.memory.planning_context(self.points)
        self.assertIn("waypoint 3", content[-1]["text"])
        self.assertIn("now at 0 degrees", content[-1]["text"])
        self.assertEqual(self.memory.planning_context(self.points), [])
        self.assertIsNone(self.memory.failed_path)

    def test_timed_out_backtrack_preserves_original_history(self):
        self.memory.begin_backtrack(self.points, 1)
        self.memory.timeout(44, False)
        self.assertFalse(self.memory.returning)
        self.assertIsNone(self.memory.failed_path)
        self.assertEqual(self.memory.planning_context(self.points), [])
        self.assertEqual(len(self.points), 12)
        self.assertEqual(self.memory.events[-1]["kind"], "backtrack_timeout")

    def test_forward_sampling_skips_turns_and_return_path(self):
        leg = self.points[:1]
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.memory.observe_action(leg, 2, image)
        self.assertNotIn("forward_moves", leg[0])
        for i in range(1, 16):
            image[:] = i
            self.memory.observe_action(leg, 1, image)
        frames = leg[0]["progress_frames"]
        self.assertEqual(len(frames), 3)
        self.assertEqual(frames[0].size, (320, 240))
        self.assertEqual([f.getpixel((0, 0))[0] for f in frames], [3, 12, 15])

        leg.append(waypoint(20))
        self.memory.begin_backtrack(leg, 0)
        trace = self.memory.failed_path.images
        self.assertEqual(trace["failed_1"].getpixel((0, 0))[0], 3)
        self.assertEqual(trace["failed_4"][0, 0, 0], 20)
        self.memory.observe_action(leg, 1, image)
        self.assertNotIn("forward_moves", leg[1])
