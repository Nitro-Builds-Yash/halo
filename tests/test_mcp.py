"""The `halo mcp` server: JSON-RPC over stdio."""
import io
import json


def test_mcp_protocol_roundtrip(monkeypatch):
    from halo.api import mcp as mcp_server

    monkeypatch.setitem(mcp_server.HANDLERS, "ask", lambda a: f"answer to {a['question']}")
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ask", "arguments": {"question": "hi"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope"}},
        {"jsonrpc": "2.0", "id": 5, "method": "bogus"},
    ]
    out = io.StringIO()
    mcp_server.serve(io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n"), out)
    resp = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r["id"] for r in resp] == [1, 2, 3, 4, 5, None]          # no reply to the notification
    assert resp[0]["result"]["protocolVersion"] == "2024-11-05"
    assert {t["name"] for t in resp[1]["result"]["tools"]} == {"ask", "search", "list_documents"}
    assert resp[2]["result"]["content"][0]["text"] == "answer to hi" and not resp[2]["result"]["isError"]
    assert resp[3]["error"]["code"] == -32602 and resp[4]["error"]["code"] == -32601
    assert resp[5]["error"]["code"] == -32700


def test_mcp_tool_errors_are_results():
    from halo.api import mcp as mcp_server

    r = mcp_server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                           "params": {"name": "search", "arguments": {"query": ""}}})
    assert r["result"]["isError"] and "query is required" in r["result"]["content"][0]["text"]
