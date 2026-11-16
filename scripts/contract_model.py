"""CI 专用 HTTP 协议替身；不加载真实模型，不参与效果与负载测试。"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FACT = "差旅结束后须在 24 小时内提交报销单。"


class Handler(BaseHTTPRequestHandler):
    def reply(self, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.reply({"status": "contract-fixture"})

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            self.reply(
                {
                    "data": [
                        {"index": i, "embedding": [1.0] + [0.0] * 15}
                        for i, _ in enumerate(payload["input"])
                    ]
                }
            )
        elif self.path == "/v1/chat/completions":
            user = payload["messages"][-1]["content"]
            claims = [{"text": FACT, "citations": ["S1"]}] if FACT in user else []
            self.reply({"choices": [{"message": {"content": json.dumps({"claims": claims})}}]})
        else:
            self.send_error(404)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
