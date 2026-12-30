import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from magma.server import make_handler


class ServerChecks(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(
            cfg=SimpleNamespace(name="offline", arch="muse-glimmer"), max_ctx=262144,
            tokenizer=SimpleNamespace(encode=lambda text: list(text), decode=lambda ids, **kw:"ok"),
            generate_tokens=lambda *a, **kw: iter([1, 2]), last_stats={})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.engine, threading.Lock()))
        thread = threading.Thread(target=self.server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def send(self, method, path, data=None, **headers):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=4)
        try:
            conn.request(method, path, None if data is None else json.dumps(data),
                         headers={"Content-Type":"application/json", **headers})
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            conn.close()

    def test_identity(self):
        status, data = self.send("GET","/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(data["data"][0]["context_length"], 262144)
        self.assertEqual(data["data"][0]["owned_by"], "magma-amd")

    def test_validation(self):
        for data in ([], {"prompt":"hello","max_tokens":0}, {"prompt":"a","max_tokens":262144},
                     {"prompt":"hello","max_tokens":1.25}, {"prompt":"hello","temperature":"bad"}):
            with self.subTest(data=data):
                self.assertEqual(self.send("POST","/v1/completions",data)[0], 400)
        self.assertEqual(self.send("POST","/v1/chat/completions",{"messages":["invalid"]})[0], 400)
        self.assertEqual(self.send("POST","/v1/completions",{"prompt":"x"},Origin="https://example.org")[0],403)

    def test_completion(self):
        status, data = self.send("POST","/v1/completions",{"prompt":"hello","max_tokens":2})
        self.assertEqual(status,200)
        self.assertEqual(data["choices"][0]["text"],"ok")
        self.assertEqual(data["usage"]["total_tokens"],7)
