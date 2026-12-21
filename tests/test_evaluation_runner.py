import ast
from copy import deepcopy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from offline_support import ROOT, execute_nodes


class EvaluationRunnerTests(unittest.TestCase):
    def setup_runner(self, devices=1, episodes=('1', '2'), results=(True, False)):
        path = ROOT / 'run_mp.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_exp')
        config = SimpleNamespace(
            TENSORBOARD_DIR='data/tensorboard/', CHECKPOINT_FOLDER='data/checkpoints/',
            EVAL_CKPT_PATH_DIR='data/checkpoints/', RESULTS_DIR='data/results/', VIDEO_DIR='data/videos/',
            LOG_FILE='test.log', EVAL=SimpleNamespace(),
            TASK_CONFIG=SimpleNamespace(DATASET=SimpleNamespace()),
            defrost=Mock(), freeze=Mock(),
        )
        pool = Mock()
        pool.map_async.return_value.get.return_value = list(results)
        namespace = {
            'get_config': lambda *args: config, 'deepcopy': deepcopy,
            'os': SimpleNamespace(makedirs=Mock(), system=Mock(), path=os.path),
            'logger': Mock(), 'torch': SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: devices)),
            'get_episode_ids_from_config': lambda _: list(episodes),
            '_is_rxr_dataset': lambda _: False, 'Pool': Mock(return_value=pool),
            'time': SimpleNamespace(time=lambda: 0), 'worker': Mock(),
        }
        execute_nodes([function], namespace, str(path))
        return namespace, pool

    def test_failed_worker_cannot_be_aggregated_as_success(self):
        namespace, pool = self.setup_runner()
        with patch('builtins.print'), self.assertRaisesRegex(RuntimeError, 'refusing a partial aggregate'):
            namespace['run_exp']('test', 'test.yaml', 'eval', 2)
        pool.terminate.assert_called_once()

    def test_worker_timeout_propagates_after_pool_cleanup(self):
        namespace, pool = self.setup_runner()
        pool.map_async.return_value.get.side_effect = TimeoutError('worker timeout')
        with patch('builtins.print'), self.assertRaises(TimeoutError):
            namespace['run_exp']('test', 'test.yaml', 'eval', 2)
        pool.terminate.assert_called_once()
        pool.join.assert_called_once()

    def test_missing_gpu_empty_selection_and_zero_workers_fail_explicitly(self):
        for devices, episodes, workers in ((0, ('1',), 1), (1, (), 1), (1, ('1',), 0)):
            namespace, pool = self.setup_runner(devices=devices, episodes=episodes)
            with self.subTest(devices=devices, episodes=episodes, workers=workers):
                with patch('builtins.print'), self.assertRaises((ValueError, RuntimeError)):
                    namespace['run_exp']('test', 'test.yaml', 'eval', workers)
                namespace['Pool'].assert_not_called()


if __name__ == '__main__':
    unittest.main()
