import json
import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoplanner.llm import llm_response_text, parse_llm_http_response


class LlmResponseTests(unittest.TestCase):
    def test_chat_sse_ignores_ping_and_supports_content_blocks(self):
        def chunk(content, model=None):
            delta = {"content": content}
            payload = {"choices": [{"delta": delta}]}
            if model:
                payload["model"] = model
            return "data: " + json.dumps(payload) + "\n\n"

        raw = (
            ": ping\n\n"
            + chunk(None, "gpt-5.6-sol")
            + chunk([{"type": "text", "text": "{\"ok\":"}])
            + chunk("true}")
            + "data: [DONE]\n"
        )

        body = parse_llm_http_response(raw)

        self.assertEqual("{\"ok\":true}", llm_response_text(body))
        self.assertEqual("gpt-5.6-sol", body["model"])

    def test_chat_sse_accepts_missing_blank_line_and_reasoning_content(self):
        def reasoning_chunk(text):
            return "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": text}}]}) + "\n"

        raw = (
            reasoning_chunk("prefix ")
            + reasoning_chunk("{\"ok\":")
            + reasoning_chunk("true}")
            + "data: [DONE]\n"
        )

        body = parse_llm_http_response(raw)

        self.assertEqual("prefix {\"ok\":true}", llm_response_text(body))


if __name__ == "__main__":
    unittest.main()
