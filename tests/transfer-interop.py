"""Optional Doc 14 reverse transfer test using the pinned Python reference.

Run from the ignored Rust codec test with the reference's slim package installed
in a separate Python environment and HINDSIGHT_STORAGE_TEST_URL pointing at the
isolated local PostgreSQL 18 fixture.
"""

import asyncio
import os
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

archive = Path(sys.argv[1])
admin_dsn = os.environ["HINDSIGHT_STORAGE_TEST_URL"]
parsed = urlsplit(admin_dsn)
if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
    raise ValueError("This fixture requires a local PostgreSQL instance")
database = "doc14_py_" + uuid.uuid4().hex
dsn = urlunsplit(parsed._replace(path=f"/{database}"))
os.environ.update(
    HINDSIGHT_API_DATABASE_URL=dsn,
    HINDSIGHT_API_DATABASE_SCHEMA="public",
    HINDSIGHT_API_EMBEDDINGS_PROVIDER="tei",
    HINDSIGHT_API_LLM_PROVIDER="none",
    HINDSIGHT_API_SKIP_LLM_VERIFICATION="true",
    HINDSIGHT_API_QUERY_ANALYZER="dateparser",
    HINDSIGHT_API_RERANKER_PROVIDER="rrf",
    HINDSIGHT_API_VECTOR_EXTENSION="pgvector",
    HINDSIGHT_API_TEXT_SEARCH_EXTENSION="native",
)

import asyncpg

from hindsight_api.config_resolver import ConfigResolver
from hindsight_api.engine.db.postgresql import PostgreSQLBackend
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.engine.memories import set_memories
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.memories.pg.entity_resolver import EntityResolver
from hindsight_api.engine.retain.bank_utils import create_bank_row_on_conn
from hindsight_api.engine.retain.embedding_processing import format_readable_date
from hindsight_api.engine.transfer.importer import import_documents
from hindsight_api.migrations import run_migrations


class TestEmbeddings(Embeddings):
    """The importer must embed every input without calling a model provider."""

    @property
    def provider_name(self):
        return "fixture"

    @property
    def dimension(self):
        return 384

    async def initialize(self):
        pass

    async def encode(self, texts):
        return [[1.0] + [0.0] * (self.dimension - 1) for _ in texts]


async def main():
    admin = await asyncpg.connect(admin_dsn)
    backend = PostgreSQLBackend()
    created = False
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
        created = True
        run_migrations(dsn, schema="public")

        async def init(conn):
            await conn.execute("SET jit=off")

        await backend.initialize(dsn, min_size=1, max_size=3, init_callback=init)
        set_memories(PostgresMemories({}))
        bank = "rust-archive"
        async with backend.acquire() as conn:
            await create_bank_row_on_conn(conn, bank, ops=backend.ops)
        config = await ConfigResolver(backend).resolve_full_config(bank)
        result = await import_documents(
            backend=backend,
            embeddings_model=TestEmbeddings(),
            entity_resolver=EntityResolver(backend, entity_lookup="full"),
            config=config,
            format_date_fn=format_readable_date,
            bank_id=bank,
            archive=archive.read_bytes(),
        )
        assert result.documents_imported == 1, result
        assert result.facts_imported == 2, result
        assert result.observations_imported == 1, result
        async with backend.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, fact_type, text, source_memory_ids,"
                " vector_dims(embedding) AS dimension FROM public.memory_units"
                " WHERE bank_id=$1 ORDER BY fact_type,text",
                bank,
            )
            assert [(row["fact_type"], row["text"]) for row in rows] == [
                ("experience", "Alice brews tea"),
                ("observation", "Alice likes and brews tea"),
                ("world", "Alice likes tea"),
            ], rows
            assert all(row["dimension"] == 384 for row in rows), rows
            by_type = {row["fact_type"]: row for row in rows}
            cause, effect = by_type["world"]["id"], by_type["experience"]["id"]
            assert set(by_type["observation"]["source_memory_ids"]) == {cause, effect}
            causal = await conn.fetch(
                "SELECT from_unit_id, to_unit_id FROM public.memory_links"
                " WHERE bank_id=$1 AND link_type='caused_by'",
                bank,
            )
            assert [(edge["from_unit_id"], edge["to_unit_id"]) for edge in causal] == [(effect, cause)], causal
        print(f"Reference importer restored {result.documents_imported} document, "
              f"{result.facts_imported} facts, {result.observations_imported} observation "
              f"and {len(causal)} causal link")
    finally:
        if backend.is_ready:
            await backend.shutdown()
        set_memories(None)
        if created:
            await admin.execute(f'DROP DATABASE "{database}" WITH (FORCE)')
        await admin.close()


if __name__ == "__main__":
    asyncio.run(main())
