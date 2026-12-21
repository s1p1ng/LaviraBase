from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from offline_support import API, FakeImage, ModelAPIError


def response():
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"left"}'))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15))


class TransportFailure(Exception):
    def __init__(self, status):
        self.status_code = status


class ModelAPITests(unittest.TestCase):
    def make_api(self, **kwargs):
        return API['LaViRA_API'](la_api_key='offline-placeholder', va_model_name='offline-vision', **kwargs)

    def test_sdk_retries_are_disabled_and_timeout_is_set(self):
        API['OpenAI'].reset_mock()
        self.make_api(request_timeout=12)
        self.assertEqual(API['OpenAI'].call_args[1]['timeout'], 12)
        self.assertEqual(API['OpenAI'].call_args[1]['max_retries'], 0)

    def test_permanent_errors_fail_after_one_attempt_without_sleep(self):
        for status in (400, 401, 403, 404, 422):
            api = self.make_api()
            api.la_client = Mock()
            api.la_client.chat.completions.create.side_effect = TransportFailure(status)
            with patch.object(API['time'], 'sleep') as sleep, self.assertRaises(ModelAPIError):
                api.generate([], use_la=True)
            self.assertEqual(api.la_client.chat.completions.create.call_count, 1)
            sleep.assert_not_called()

    def test_transient_errors_stop_at_budget(self):
        api = self.make_api(max_retries=2)
        api.la_client = Mock()
        api.la_client.chat.completions.create.side_effect = TransportFailure(503)
        with patch.object(API['time'], 'sleep') as sleep, self.assertRaises(ModelAPIError):
            api.generate([], use_la=True)
        self.assertEqual(api.la_client.chat.completions.create.call_count, 3)
        self.assertEqual([call[0][0] for call in sleep.call_args_list], [1, 2])
        stats = api.get_usage_stats()['Language Action Model']
        self.assertEqual((stats['attempts'], stats['failures'], stats['calls']), (3, 3, 0))

    def test_transient_retry_can_recover_and_usage_is_recorded_once(self):
        api = self.make_api()
        api.la_client = Mock()
        api.la_client.chat.completions.create.side_effect = [TimeoutError(), response()]
        with patch.object(API['time'], 'sleep'):
            self.assertIn('action', api.generate([], use_la=True, temperature=0.7))
        stats = api.get_usage_stats()['Language Action Model']
        self.assertEqual((stats['attempts'], stats['calls'], stats['total_tokens']), (2, 1, 15))

    def test_refusal_or_empty_choices_do_not_create_fallback_actions(self):
        api = self.make_api(max_retries=0)
        api.la_client = Mock()
        for value in (SimpleNamespace(choices=[]),
                      SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])):
            api.la_client.chat.completions.create.return_value = value
            with self.assertRaises(ModelAPIError):
                api.generate([], use_la=True)

    def test_stats_are_copied_and_image_helper_has_required_imports(self):
        api = self.make_api()
        stats = api.get_usage_stats()
        stats['Language Action Model']['calls'] = 99
        self.assertEqual(api.get_usage_stats()['Language Action Model']['calls'], 0)
        self.assertIsInstance(api.image_to_base64(FakeImage()), str)

    def test_unknown_local_error_is_not_retried(self):
        api = self.make_api()
        api.la_client = Mock()
        api.la_client.chat.completions.create.side_effect = ValueError('local error')
        with patch.object(API['time'], 'sleep') as sleep, self.assertRaises(ModelAPIError):
            api.generate([], use_la=True)
        sleep.assert_not_called()

    def test_request_limits_reject_invalid_configuration(self):
        for config in ({'max_retries': -1}, {'max_retries': True},
                       {'request_timeout': 0}, {'request_timeout': float('nan')},
                       {'retry_delay': -1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.make_api(**config)


if __name__ == '__main__':
    unittest.main()
