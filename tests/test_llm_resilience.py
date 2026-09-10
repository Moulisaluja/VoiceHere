import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("PLIVO_AUTH_ID", "test")
os.environ.setdefault("PLIVO_AUTH_TOKEN", "test")
os.environ.setdefault("DEEPGRAM_API_KEY", "test")
os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("SERVER_URL", "https://example.com")
os.environ.setdefault("ESCALATION_PHONE", "1234567890")

import llm  # noqa: E402


def _mock_response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class LLMResilienceTests(unittest.IsolatedAsyncioTestCase):
    async def test_json_failure_retry_then_plaintext_fallback(self):
        history = []
        side_effects = [
            Exception("json_validate_failed: max completion tokens reached before generating a valid document"),
            _mock_response('{"reply": "incomplete"'),
            _mock_response("Could you repeat that once more?"),
        ]

        with patch.object(llm.groq_client.chat.completions, "create", side_effect=side_effects):
            reply, escalate = await llm.get_llm_response_dynamic("hello", history)

        self.assertEqual(reply, "Could you repeat that once more?")
        self.assertFalse(escalate)

    async def test_invalid_json_schema_returns_safe_fallback(self):
        history = []
        with patch.object(
            llm.groq_client.chat.completions,
            "create",
            return_value=_mock_response('{"message":"hi"}'),
        ):
            reply, escalate = await llm.get_llm_response_dynamic("hello", history)

        self.assertEqual(reply, "I am sorry, I missed that. Could you repeat?")
        self.assertFalse(escalate)

    async def test_history_trim_and_token_cap_applied(self):
        history = [{"role": "user", "content": f"u{i}"} for i in range(20)]
        call_kwargs = []

        def _capture(**kwargs):
            call_kwargs.append(kwargs)
            return _mock_response('{"reply":"ok","escalate":false}')

        with (
            patch.object(llm.groq_client.chat.completions, "create", side_effect=_capture),
            patch.object(llm, "GROQ_TOKEN_HARD_CAP", 64),
            patch.object(llm, "GROQ_JSON_MAX_TOKENS", 9999),
            patch.object(llm, "GROQ_HISTORY_MAX_MESSAGES", 4),
        ):
            reply, escalate = await llm.get_llm_response_dynamic("hello", history)

        self.assertEqual(reply, "ok")
        self.assertFalse(escalate)
        self.assertEqual(call_kwargs[0]["max_tokens"], 64)
        self.assertEqual(len(call_kwargs[0]["messages"]), 6)  # system + 4 history + current user


if __name__ == "__main__":
    unittest.main()
