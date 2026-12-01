import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from skillopt.model import azure_openai as api


class CompatibleOutputLimitsTests(unittest.TestCase):
    def test_role_budget_reaches_chat_and_messages_requests(self):
        choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
        create = Mock(return_value=SimpleNamespace(choices=[choice], usage=None))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        messages = [{"role": "user", "content": "question"}]
        requests = [
            (api.chat_optimizer, ("system", "question"), 2048, 131072),
            (api.chat_optimizer_messages, (messages,), 4096, 131072),
            (api.chat_with_deployment, ("custom", "system", "question"), 64000, 131072),
            (api.chat_messages_with_deployment, ("custom", messages), 64000, 131072),
            (api.chat_target, ("system", "question"), 16384, 32768),
            (api.chat_target_messages, (messages,), 16384, 32768),
        ]
        with (
            patch.dict(os.environ, {
                "OPENAI_COMPATIBLE_TOKEN_PARAM": "max_tokens",
                "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS": "131072",
                "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS": "32768",
            }),
            patch.object(api, "OPTIMIZER_AUTH_MODE", "openai_compatible"),
            patch.object(api, "TARGET_AUTH_MODE", "openai_compatible"),
            patch.object(api, "OPTIMIZER_DEPLOYMENT", "optimizer"),
            patch.object(api, "TARGET_DEPLOYMENT", "target"),
            patch.object(api, "get_optimizer_client", return_value=client),
            patch.object(api, "get_target_client", return_value=client),
        ):
            for call, args, stage_limit, expected in requests:
                with self.subTest(call=call.__name__):
                    call(*args, max_completion_tokens=stage_limit, retries=1)
                    self.assertEqual(create.call_args.kwargs["max_tokens"], expected)
                    self.assertNotIn("max_completion_tokens", create.call_args.kwargs)

    def test_defaults_and_other_backends_retain_stage_budget(self):
        key = "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS"
        with patch.dict(os.environ), patch.object(api, "OPTIMIZER_AUTH_MODE", "compat"):
            os.environ.pop(key, None)
            self.assertEqual(api._role_output_limit("optimizer", 2048), 2048)
            for value in ("", "0", "-1", "4.5"):
                with self.subTest(value=value):
                    os.environ[key] = value
                    with self.assertRaisesRegex(ValueError, key):
                        api._role_output_limit("optimizer", 2048)
        with patch.dict(os.environ, {key: "131072"}), patch.object(api, "OPTIMIZER_AUTH_MODE", "api_key"):
            self.assertEqual(api._role_output_limit("optimizer", 2048), 2048)
