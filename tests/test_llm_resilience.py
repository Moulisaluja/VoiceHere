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


if __name__ == "__main__":
    unittest.main()
