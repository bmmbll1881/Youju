"""通过实际 HTTP 接口验收容器；仅使用标准库，可在 app 容器中执行。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--models", action="store_true", help="包含摄取、问答与缓存验收")
    parser.add_argument("--state", type=Path, help="保存验收资源，重启后复查同一份数据")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    key = os.environ["YOUJU_BOOTSTRAP_API_KEY"]

    def request(path, *, method="GET", payload=None, raw=None, headers=None, auth=True):
        supplied = dict(headers or {})
        if auth:
            supplied["X-API-Key"] = key
        body = raw
        if payload is not None:
            body = json.dumps(payload).encode()
            supplied["Content-Type"] = "application/json"
        req = Request(args.base_url + path, data=body, method=method, headers=supplied)
        try:
            with urlopen(req, timeout=180) as response:
                return response.status, response.read(), response.headers
        except HTTPError as error:
            return error.code, error.read(), error.headers

    def json_request(path, expected=200, **kwargs):
        status, body, _ = request(path, **kwargs)
        if status != expected:
            raise RuntimeError(f"{path}: expected {expected}, got {status}: {body[:300]!r}")
        return json.loads(body)

    ready = json_request("/health/ready")
    assert ready["dependencies"] == {"postgres": True, "redis": True}
    assert request("/docs")[0] == 200
    assert b"youju_requests_total" in request("/metrics")[1]
    if args.resume:
        if args.state is None:
            parser.error("--resume requires --state")
        state = json.loads(args.state.read_text())
        original = request(f"/v1/documents/{state['document_id']}/content")
        assert original[0] == 200
        assert hashlib.sha256(original[1]).hexdigest() == state["sha256"]
        replay = json_request(f"/v1/runs/{state['run_id']}")
        assert replay["trace_id"] == state["trace_id"]
        result = json_request("/v1/query", method="POST", payload=state["query"])
        assert result["status"] == "success" and result["evidence"]
        assert result["usage"].get("cache") == "hit"
        assert result["run_id"] != state["run_id"]
        print("CONTAINER_RESTART_PERSISTENCE_PASSED")
        return
    json_request(
        "/v1/knowledge-bases",
        expected=401,
        method="POST",
        payload={"name": "unauthorized"},
        auth=False,
    )
    kb = json_request(
        "/v1/knowledge-bases",
        expected=201,
        method="POST",
        payload={"name": "smoke-" + uuid.uuid4().hex},
    )["knowledge_base_id"]
    if args.models:
        document = "差旅结束后须在 24 小时内提交报销单。".encode()
        boundary = uuid.uuid4().hex
        raw = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            'filename="travel.md"\r\nContent-Type: text/markdown\r\n\r\n'
        ).encode()
        raw += document + f"\r\n--{boundary}--\r\n".encode()
        saved = json_request(
            f"/v1/knowledge-bases/{kb}/documents",
            method="POST",
            raw=raw,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        status, content, headers = request(f"/v1/documents/{saved['document_id']}/content")
        assert status == 200 and content == document
        assert headers["X-Content-Sha256"] == hashlib.sha256(document).hexdigest()
        query = {"knowledge_base_id": kb, "question": "差旅结束后多久内要提交报销单？"}
        first = json_request("/v1/query", method="POST", payload=query)
        second = json_request("/v1/query", method="POST", payload=query)
        assert first["status"] == second["status"] == "success", (first, second)
        assert first["evidence"] == second["evidence"] and second["citations"]
        assert first["run_id"] != second["run_id"]
        assert second["usage"]["cache"] == "hit"
        replay = json_request(f"/v1/runs/{second['run_id']}")
        assert replay["trace_id"] == second["trace_id"]
        if args.state:
            args.state.write_text(
                json.dumps(
                    {
                        "document_id": saved["document_id"],
                        "sha256": hashlib.sha256(document).hexdigest(),
                        "run_id": second["run_id"],
                        "trace_id": second["trace_id"],
                        "query": query,
                    }
                )
            )
    print(json.dumps({"result": "CONTAINER_SMOKE_PASSED", "models": args.models}))


if __name__ == "__main__":
    main()
