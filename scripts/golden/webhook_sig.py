#!/usr/bin/env python3
"""Capture both pinned Python webhook HMAC formats over exact payload bytes."""

import ast
import hashlib
import hmac

from common import API, ROOT, check_mode, json_text, write_outputs

GOLDEN = ROOT / "crates/hs-engine/tests/golden/webhook_signatures.json"


def main():
    check = check_mode(__doc__)
    source = API / "webhooks/manager.py"
    names = {"_sign_payload", "_sign_payload_v2"}
    cls = next(node for node in ast.parse(source.read_text()).body
               if isinstance(node,ast.ClassDef) and node.name == "WebhookManager")
    functions = [node for node in cls.body
                 if isinstance(node,ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names:
        raise RuntimeError("The pinned webhook signature functions changed")
    namespace = dict(hashlib=hashlib,hmac=hmac)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),"exec"),namespace)
    cases = [
        ("key", b"The quick brown fox jumps over the lazy dog", 1700000000),
        ("secret", b"", 0),
        ("会話🔑", '{"note":"café 東京"}\r\n'.encode(), 1720000012),
        ("dummy", bytes(range(256)), 2147483648),
        ("long-"*20, b"\n\x00\xff", 1700000001),
    ]
    rows = [
        dict(secret=secret,body_hex=body.hex(),timestamp=timestamp,
             legacy=namespace["_sign_payload"](None,secret,body),
             versioned=namespace["_sign_payload_v2"](None,secret,body,timestamp))
        for secret,body,timestamp in cases
    ]
    write_outputs({GOLDEN:json_text(rows)},check)


if __name__ == "__main__":
    main()
