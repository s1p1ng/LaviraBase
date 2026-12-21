import base64
from copy import deepcopy
import io
import math
import time

from openai import OpenAI
from PIL import Image
from habitat import logger


class ModelAPIError(RuntimeError):
    """A bounded model request failed; do not synthesize a navigation action."""


class LaViRA_API:

    def __init__(self, la_api_key=None, la_base_url=None, la_model_name="gpt-4-vision-preview",
                 va_model_name=None, va_api_key=None, va_base_url=None,
                 request_timeout=60.0, max_retries=2, retry_delay=1.0):
        if type(max_retries) is not int or not 0 <= max_retries <= 10:
            raise ValueError("max_retries must be an integer in [0, 10]")
        for name, value, upper in (("request_timeout", request_timeout, 300),
                                   ("retry_delay", retry_delay, 60)):
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or value > upper or (name == "request_timeout" and value == 0)):
                raise ValueError("invalid " + name)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.la_client = OpenAI(
            api_key=la_api_key,
            base_url=la_base_url,
            timeout=request_timeout, max_retries=0,
        )
        self.la_model_name = la_model_name

        if va_model_name:
            self.va_client = OpenAI(
                api_key=va_api_key,
                base_url=va_base_url,
                timeout=request_timeout, max_retries=0,
            )
            self.va_model_name = va_model_name
        else:
            self.va_client = None
            self.va_model_name = None

        # 统计信息
        self.reset_stats()

    def image_to_base64(self, image):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode()

    def generate(self, messages, images=None, max_new_tokens=1024, temperature=0.7, use_la=False, **kwargs):
        t = time.time()
        if use_la:
            client = self.la_client
            model_name = self.la_model_name
            stats_key = 'Language Action Model'
        else:
            client = self.va_client
            model_name = self.va_model_name
            stats_key = 'Vision Action Model'

        if client is None:
            raise ModelAPIError("Requested model client is not configured")
        for attempt in range(self.max_retries + 1):
            self.stats[stats_key]['attempts'] += 1
            try:
                response = client.chat.completions.create(
                    model=model_name, messages=messages,
                    max_tokens=max_new_tokens, temperature=temperature, **kwargs
                )
            except Exception as error:
                self.stats[stats_key]['failures'] += 1
                status = getattr(error, 'status_code', None)
                transient = (
                    status in (408, 409, 429)
                    or (isinstance(status, int) and 500 <= status <= 599)
                    or isinstance(error, (TimeoutError, ConnectionError))
                    or type(error).__name__ in ('APITimeoutError', 'APIConnectionError')
                )
                # Do not log error bodies: providers may echo credentials or payloads.
                summary = '{} status={}'.format(type(error).__name__, status)
                if not transient or attempt == self.max_retries:
                    raise ModelAPIError(
                        '{} failed after {} attempt(s): {}'.format(stats_key, attempt + 1, summary)
                    ) from None
                logger.warning("Model request retry %d: %s", attempt + 1, summary)
                time.sleep(min(self.retry_delay * (2 ** attempt), 8.0))
                continue

            if not getattr(response, 'choices', None):
                self.stats[stats_key]['failures'] += 1
                raise ModelAPIError("Model response has no choices")
            content = getattr(getattr(response.choices[0], 'message', None), 'content', None)
            if not isinstance(content, str):
                self.stats[stats_key]['failures'] += 1
                raise ModelAPIError("Model response has no text (possibly refused)")
            self.stats[stats_key]['calls'] += 1
            usage = getattr(response, 'usage', None)
            if usage:
                for field, attribute in (('input_tokens', 'prompt_tokens'),
                                         ('output_tokens', 'completion_tokens'),
                                         ('total_tokens', 'total_tokens')):
                    self.stats[stats_key][field] += getattr(usage, attribute, 0) or 0
            logger.info('Generating uses %.2f seconds.', time.time() - t)
            return content

    def get_usage_stats(self):
        return deepcopy(self.stats)

    def print_usage_stats(self):
        total_calls = self.stats['Language Action Model']['calls'] + self.stats['Vision Action Model']['calls']
        total_tokens = self.stats['Language Action Model']['total_tokens'] + self.stats['Vision Action Model']['total_tokens']
        if self.la_client:
            logger.info("=== MODEL USAGE STATISTICS ===")
            logger.info(f"Language Action Model ({self.la_model_name}):")
            logger.info(f"  - Calls: {self.stats['Language Action Model']['calls']}")
            logger.info(f"  - Input tokens: {self.stats['Language Action Model']['input_tokens']:,}")
            logger.info(f"  - Output tokens: {self.stats['Language Action Model']['output_tokens']:,}")
            logger.info(f"  - Total tokens: {self.stats['Language Action Model']['total_tokens']:,}")

        if self.va_client:
            logger.info(f"Vision Action Model ({self.va_model_name}):")
            logger.info(f"  - Calls: {self.stats['Vision Action Model']['calls']}")
            logger.info(f"  - Input tokens: {self.stats['Vision Action Model']['input_tokens']:,}")
            logger.info(f"  - Output tokens: {self.stats['Vision Action Model']['output_tokens']:,}")
            logger.info(f"  - Total tokens: {self.stats['Vision Action Model']['total_tokens']:,}")

        logger.info(f"TOTAL:")
        logger.info(f"  - Total calls: {total_calls}")
        logger.info(f"  - Total tokens: {total_tokens:,}")
        logger.info("===============================")

        return {
            'la': self.stats['Language Action Model'].copy(),
            'va': self.stats['Vision Action Model'].copy(),
            'total_calls': total_calls,
            'total_tokens': total_tokens
        }

    def reset_stats(self):
        self.stats = {
            'Language Action Model': {
                'attempts': 0,
                'failures': 0,
                'calls': 0,
                'input_tokens': 0,
                'output_tokens': 0,
                'total_tokens': 0
            },
            'Vision Action Model': {
                'attempts': 0,
                'failures': 0,
                'calls': 0,
                'input_tokens': 0,
                'output_tokens': 0,
                'total_tokens': 0
            }
        }

    def eval(self):
        pass
