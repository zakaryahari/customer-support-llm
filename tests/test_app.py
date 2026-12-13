"""Exercise the real OpenAI client and UI using test-only SSE replies."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class ChatHandler(BaseHTTPRequestHandler):
    status = 200
    requests = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        self.send_response(self.status)
        if self.status != 200:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"Test error","type":"test"}}')
            return
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for content in ("Test ", "reply."):
            chunk = {"id": "test", "object": "chat.completion.chunk", "created": 0,
                     "model": "customer-support", "choices": [
                         {"index": 0, "delta": {"content": content}, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b'data: [DONE]\n\n')


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        ChatHandler.status = 200
        ChatHandler.requests = []
        self.env = patch.dict(os.environ, {
            "VLLM_BASE_URL": f"http://127.0.0.1:{self.server.server_port}/v1",
            "VLLM_API_KEY": "test", "VLLM_MODEL": "customer-support",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=30).run()

    def test_stream_history_and_clear(self):
        self.app.chat_input[0].set_value("Cancel my order").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state.messages[-1]["content"], "Test reply.")
        self.app.chat_input[0].set_value("What about refunds?").run()
        self.assertEqual(len(self.app.session_state.messages), 4)
        sent = ChatHandler.requests[-1]
        self.assertTrue(sent["stream"])
        self.assertEqual(sent["model"], "customer-support")
        self.assertEqual([m["role"] for m in sent["messages"]],
                         ["system", "user", "assistant", "user"])
        self.app.sidebar.button[0].click().run()
        self.assertEqual(self.app.session_state.messages, [])

    def test_server_error_does_not_save_exchange(self):
        ChatHandler.status = 503
        self.app.chat_input[0].set_value("Hello").run()
        self.assertFalse(self.app.exception)
        self.assertIn("model server", self.app.error[0].value)
        self.assertEqual(self.app.session_state.messages, [])

    def test_context_error(self):
        ChatHandler.status = 400
        self.app.chat_input[0].set_value("Hello").run()
        self.assertFalse(self.app.exception)
        self.assertIn("shorter question", self.app.error[0].value)

    def test_connection_error(self):
        from openai import APIConnectionError
        import httpx
        with patch("openai.OpenAI", side_effect=APIConnectionError(
            request=httpx.Request("POST", "http://localhost/v1"))):
            self.app.chat_input[0].set_value("Hello").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.error)
        self.assertEqual(self.app.session_state.messages, [])

    def test_interrupted_stream(self):
        import httpx
        with patch("openai.OpenAI", side_effect=httpx.ReadError("Test interruption")):
            self.app.chat_input[0].set_value("Hello").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.error)


if __name__ == "__main__":
    unittest.main()
