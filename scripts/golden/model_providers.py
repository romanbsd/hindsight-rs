#!/usr/bin/env python3
"""Generate the doc 04 local model parity fixture with the Python reference."""

import argparse
import json
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

TOPICS = (
    ("Kyoto", ("temple visits", "train travel", "autumn gardens", "tea ceremony", "river walks")),
    ("PostgreSQL", ("vector search", "index maintenance", "concurrent writes", "backup recovery", "query plans")),
    ("orchard", ("apple harvest", "winter pruning", "soil testing", "spring blossoms", "irrigation")),
    ("bicycle", ("brake pads", "tire pressure", "chain cleaning", "hill climbs", "seat adjustment")),
    ("astronomy", ("moon phases", "star maps", "meteor showers", "eclipses", "telescope optics")),
    ("Madrid", ("museos", "viajes en tren", "jardines", "mercados", "teatro")),
    ("Paris", ("quartiers", "cafés", "bibliothèques", "métro", "expositions")),
    ("Berlin", ("Museen", "Stadtparks", "Bahnreisen", "Wochenmärkte", "Konzertsäle")),
    ("東京", ("庭園", "地下鉄", "図書館", "美術館", "市場")),
    ("서울", ("박물관", "정원", "기차", "도서관", "시장")),
)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--embedding-model", type=Path, required=True)
    args.add_argument("--reranker", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    settings = args.parse_args()
    torch.set_num_threads(2)
    texts = [f"{topic} — {detail}" for topic, details in TOPICS for detail in details]
    query = "Which Kyoto sites are known for temples and gardens?"
    embeddings = SentenceTransformer(str(settings.embedding_model), device="cpu", local_files_only=True)
    reranker = CrossEncoder(str(settings.reranker), device="cpu", local_files_only=True)
    result = {
        "texts": texts,
        "query": query,
        "embeddings": embeddings.encode_document(texts, show_progress_bar=False).tolist(),
        "scores": reranker.predict([(query, text) for text in texts], show_progress_bar=False).tolist(),
    }
    settings.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
