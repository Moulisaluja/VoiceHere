import os
import unittest
from unittest.mock import AsyncMock

os.environ.setdefault("PLIVO_AUTH_ID", "test")
os.environ.setdefault("PLIVO_AUTH_TOKEN", "test")
os.environ.setdefault("DEEPGRAM_API_KEY", "test")
os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("SERVER_URL", "https://example.com")
os.environ.setdefault("ESCALATION_PHONE", "1234567890")

import main  # noqa: E402


class CancellationPlaybackTests(unittest.IsolatedAsyncioTestCase):
    async def test_inactive_call_skips_tts_emission(self):
        main.text_to_speech = AsyncMock(return_value=b"audio")
        main.send_audio_to_caller = AsyncMock()

        result = await main.play_response_audio_if_active(
            websocket=object(),
            response_text="hello",
            state={"call_active": False, "is_speaking": False, "speaking_timer": None},
        )

        self.assertFalse(result)
        main.text_to_speech.assert_not_awaited()
        main.send_audio_to_caller.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
