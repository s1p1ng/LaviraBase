import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from offline_support import (
    FakeImage, ModelAPIError, PlannerDecisionError, execute_nodes, load_main_class,
    main_namespace, make_agent, rollout_branch, views, waypoint,
)


def action(direction='left'):
    return json.dumps({'action': 'navigate to ' + direction, 'reasoning': 'visible doorway'})


class AgentIntegrationTests(unittest.TestCase):
    def test_each_feature_combination_keeps_same_sampling_parameters(self):
        for todo, backtrack in ((False, False), (True, False), (False, True), (True, True)):
            agent = make_agent(strict_decisions=True, todo_list_memory=todo,
                               second_chance_backtrack=backtrack, la_temperature=0.7)
            if todo:
                agent.model.generate.side_effect = ['{"todos":[{"content":"Find door"}]}', action()]
            else:
                agent.model.generate.return_value = action()
            self.assertEqual(agent.navigate_or_backtrack('find door', [waypoint()])['direction'], 'left')
            self.assertEqual(agent.model.generate.call_args[1]['temperature'], 0.7)
            self.assertTrue(agent.model.generate.call_args[1]['use_la'])

    def test_invalid_la_reply_is_bounded_and_never_yields_movement(self):
        agent = make_agent(strict_decisions=True, max_retries=2)
        agent.model.generate.return_value = 'not JSON'
        with self.assertRaises(PlannerDecisionError):
            agent.navigate_or_backtrack('find door', [waypoint()])
        self.assertEqual(agent.model.generate.call_count, 3)
        self.assertIn('invalid_json', agent.model.generate.call_args[1]['messages'][-1]['content'])

    def test_legacy_no_json_loop_is_also_bounded(self):
        agent = make_agent(max_retries=0)
        agent.model.generate.return_value = 'not JSON'
        with self.assertRaises(PlannerDecisionError):
            agent.navigate_or_backtrack('find door', [waypoint()])
        self.assertEqual(agent.model.generate.call_count, 1)

    def test_missing_views_block_before_any_model_request(self):
        agent = make_agent(strict_decisions=True, todo_list_memory=True)
        for frames in ([], views()[:3], [views()[0]] * 4):
            record = waypoint()
            record['panorama_frames'] = frames
            with self.assertRaises(PlannerDecisionError):
                agent.navigate_or_backtrack('find door', [record])
        agent.model.generate.assert_not_called()

    def test_view_labels_use_actual_angles(self):
        agent = make_agent(strict_decisions=True)
        agent.model.generate.return_value = action()
        record = waypoint()
        record['panorama_frames'] = list(reversed(views()))
        agent.navigate_or_backtrack('find door', [record])
        self.assertEqual([view['angle'] for view in record['panorama_frames']], [0, 90, 180, 270])

    def test_backtrack_prompt_uses_failed_action_only_after_arrival_once(self):
        agent = make_agent(second_chance_backtrack=True)
        agent.model.generate.return_value = action('right')
        anchor = waypoint('left')
        agent.set_backtrack_context(0, [anchor, waypoint(x=10)], previous_action='left')
        agent.mark_backtrack_arrived(0)
        agent.navigate_or_backtrack('find door', [anchor, waypoint(x=0)])
        content = agent.model.generate.call_args[1]['messages'][0]['content']
        text = '\n'.join(item.get('text', '') for item in content)
        self.assertIn('second-chance', text)
        self.assertIn('previous choice from this waypoint was: left', text)
        self.assertIn('Abandoned path', text)
        agent.navigate_or_backtrack('find door', [waypoint()])
        text = str(agent.model.generate.call_args[1]['messages'])
        self.assertNotIn('second-chance', text)

    def test_visual_no_json_reply_is_bounded_and_no_box_is_fabricated(self):
        for strict in (False, True):
            agent = make_agent(strict_decisions=strict, max_retries=1)
            agent.model.generate.return_value = 'not JSON'
            records = [waypoint()]
            with self.assertRaises(PlannerDecisionError):
                agent.query_llm('find door', records, FakeImage(), 100, 100, 3)
            self.assertEqual(agent.model.generate.call_count, 2)
            agent.visualizer._save_rgb_with_bbox.assert_not_called()
            self.assertNotIn('bbox', records[0])

    def test_visual_retry_and_history_update_happen_only_for_valid_response(self):
        agent = make_agent(strict_decisions=True, max_retries=1)
        agent.model.generate.side_effect = ['{"action":"NAVIGATE"}', json.dumps({
            'action': 'NAVIGATE', 'bbox_2d': [5, 10, 40, 60], 'target': 'red door'})]
        records = [waypoint()]
        result = agent.query_llm('find door', records, FakeImage(), 100, 100, 3)
        self.assertEqual(result['target'], 'red door')
        self.assertEqual(records[0]['description'], 'red door')
        agent.visualizer._save_rgb_with_bbox.assert_called_once()

    def test_model_transport_failure_is_not_swallowed_into_a_fallback(self):
        agent = make_agent(strict_decisions=True)
        agent.model.generate.side_effect = ModelAPIError('offline failure')
        with self.assertRaises(ModelAPIError):
            agent.query_llm('find door', [waypoint()], FakeImage(), 100, 100, 3)


class RolloutBranchTests(unittest.TestCase):
    def test_backtrack_timer_arrival_and_replacement_route_survive(self):
        agent = make_agent(strict_decisions=True, second_chance_backtrack=True)
        anchor, failed, current = waypoint('left'), waypoint('forward', 10), waypoint('behind', 20)
        trainer = SimpleNamespace(agent=agent, visited_targets=[anchor, failed, current], target_reached_threshold=1)
        ns = main_namespace()
        ns.update(self=trainer, decision={'action': 'BACKTRACK', 'waypoint': 0},
                  step=20, target_set_step=None, going_to_stop=True, panorama_got=False)
        execute_nodes([rollout_branch("decision.get('action', 'NAVIGATE') == 'BACKTRACK'")], ns, 'rollout backtrack')
        self.assertEqual(ns['target_set_step'], 20)
        self.assertEqual(ns['backtracking_to'], 0)
        self.assertIsNone(agent.planner.take_backtrack_context())
        ns.update(distance_to_target=0, navigate_or_not=False)
        execute_nodes([rollout_branch('distance_to_target < self.target_reached_threshold')], ns, 'rollout arrival')
        self.assertTrue(agent.planner.pending_backtrack['arrived'])
        replacement = waypoint('right')
        trainer.visited_targets.append(replacement)
        ns.update(distance_to_target=0, backtracking_to=None)
        execute_nodes([rollout_branch('distance_to_target < self.target_reached_threshold')], ns, 'rollout arrival')
        self.assertIs(trainer.visited_targets[-1], replacement)
        self.assertEqual(trainer.visited_targets[-1]['direction_decision'], 'right')

    def test_backtrack_timeout_cancels_replanning_context(self):
        agent = make_agent(strict_decisions=True, second_chance_backtrack=True)
        agent.set_backtrack_context(0, [waypoint()], 'left')
        trainer = SimpleNamespace(agent=agent, visited_targets=[waypoint()])
        ns = main_namespace()
        ns.update(self=trainer, steps_since_target_set=31, max_steps_to_target=30,
                  backtracking_to=0, target_map_x=10, target_map_y=20,
                  target_set_step=5, panorama_got=True, navigate_or_not=True)
        execute_nodes([rollout_branch('steps_since_target_set >= max_steps_to_target')], ns, 'rollout timeout')
        self.assertIsNone(agent.planner.pending_backtrack)
        self.assertIsNone(ns['target_map_x'])
        self.assertEqual(agent.planner.stats['backtracks_cancelled'], 1)


class EvaluationCleanupTests(unittest.TestCase):
    def test_failed_episode_is_recorded_next_episode_runs_and_environment_closes(self):
        cls = load_main_class('LaViRA')
        trainer = cls.__new__(cls)
        for name in ('_set_eval_config', '_init_envs', '_collect_val_traj', '_initialize_policy'):
            setattr(trainer, name, Mock())
        trainer.agent = make_agent(strict_decisions=True)
        trainer.agent.model.print_usage_stats.return_value = {}
        trainer.envs = SimpleNamespace(number_of_episodes=[2], close=Mock())
        trainer.local_rank, trainer.world_size = 0, 1
        trainer.reset = trainer.agent.reset
        count = [0]

        def rollout():
            count[0] += 1
            trainer.current_episode_id = str(count[0])
            if count[0] == 1:
                raise PlannerDecisionError('invalid_json')
            trainer.state_eps['2'] = {'success': 1.0}

        trainer.rollout = rollout
        with tempfile.TemporaryDirectory() as directory:
            trainer.config = SimpleNamespace(EVAL=SimpleNamespace(EPISODE_COUNT=2),
                TASK_CONFIG=SimpleNamespace(DATASET=SimpleNamespace(SPLIT='val_unseen')),
                EVAL_CKPT_PATH_DIR=directory)
            with self.assertRaises(PlannerDecisionError):
                trainer.eval()
            self.assertEqual(count[0], 2)
            trainer.envs.close.assert_called_once()
            records = json.loads(next(Path(directory).glob('planner_outcomes_*.json')).read_text())
            self.assertEqual(records['1']['status'], 'blocked')
            self.assertEqual(records['2']['status'], 'covered')
            metrics = json.loads(next(Path(directory).glob('stats_ep_ckpt_*.json')).read_text())
            self.assertEqual(set(metrics), {'2'})


if __name__ == '__main__':
    unittest.main()
