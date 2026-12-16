"""Regenerate W0 counts via the vendored Python token_encoding implementation."""

import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "hindsight/hindsight-api-slim"
ENCODINGS = ("o200k_base", "cl100k_base")
SAMPLES = (
    "", "The quick brown fox jumps over the lazy dog.", "  hello\tworld\r\n",
    "Résumé déjà vu — café ☕", "El pingüino camina por la ciudad.", "Fünf große Bücher.",
    "Olá, mundo! Até amanhã.", "Καλημέρα κόσμε!", "Доброе утро, мир!",
    "שלום עולם — זיכרון", "مَرْحَبًا بالعالم", "नमस्ते दुनिया", "বাংলা ভাষা সুন্দর",
    "你好世界，今天下雨。", "今日はいい天気ですね。", "안녕하세요, 세계!",
    "สวัสดีชาวโลก", "👩🏽‍💻❤️‍🔥🫠🇮🇱 ⚙️", "e\u0301 vs é; n\u0303 vs ñ",
    '<|endoftext|> <|endofprompt|> \n JSON: {"bank_id": "demo-123"}',
)


def main():
    # Load the standalone tokenizer module without the engine's model providers.
    sys.path.insert(0, str(REFERENCE))
    sys.modules["hindsight_api.engine"] = types.ModuleType("hindsight_api.engine")
    spec = importlib.util.spec_from_file_location(
        "hindsight_api.engine.token_encoding",
        REFERENCE / "hindsight_api/engine/token_encoding.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    fixtures = ROOT / "crates/hs-core/tests/golden"
    counts = [
        {"text": text, **{
            encoding: module.count_tokens(text, encoding) for encoding in ENCODINGS
        }}
        for text in SAMPLES
    ]
    (fixtures / "token_counts.json").write_text(
        json.dumps(counts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cuts = [
        {"encoding": encoding, "text": text, "limit": limit,
         "prefix": module.truncate_to_tokens(text, limit, encoding).text}
        for encoding in ENCODINGS
        for text in (SAMPLES[9], SAMPLES[17])
        for limit in range(8)
    ]
    (fixtures / "token_truncations.json").write_text(
        json.dumps(cuts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
