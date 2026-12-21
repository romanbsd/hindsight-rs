#!/usr/bin/env python3
"""Paired PostgreSQL architecture measurements on the disposable seeded database."""
import argparse
import asyncio
import json
import os
import statistics
import time

import asyncpg


async def explain(db, query, *args):
    raw = await db.fetchval("EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) " + query, *args)
    plan = json.loads(raw)[0]
    def index_names(node):
        names = {node["Index Name"]} if "Index Name" in node else set()
        for child in node.get("Plans", []):
            names.update(index_names(child))
        return names

    root = plan["Plan"]
    blocks = sum(root.get(k, 0) for k in ("Shared Hit Blocks", "Shared Read Blocks", "Local Hit Blocks", "Local Read Blocks"))
    return plan["Planning Time"], plan["Execution Time"], blocks, sorted(index_names(root))


async def paired(db, label, queries, runs=9):
    for query in queries:
        await explain(db, query)
    results = [[] for _ in queries]
    for run in range(runs):
        order = range(len(queries)) if run % 2 == 0 else reversed(range(len(queries)))
        for i in order:
            results[i].append(await explain(db, queries[i]))
    for i, samples in enumerate(results):
        print(label, i, "planning_ms", round(statistics.median(x[0] for x in samples), 4), "execution_ms", round(statistics.median(x[1] for x in samples), 4), "blocks", round(statistics.median(x[2] for x in samples)), "indexes", ",".join(samples[0][3]), flush=True)


async def index_overhead(db):
    await db.execute("CREATE TEMP TABLE bench_write_source AS SELECT * FROM memory_units WHERE bank_id BETWEEN 'small-0001' AND 'small-0020' ORDER BY id")
    for table in ("bench_write_full", "bench_write_thin"):
        await db.execute(f"CREATE TEMP TABLE {table} (LIKE memory_units INCLUDING ALL)")
    indexes = await db.fetch("""SELECT indexrelid::regclass::text AS name, a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=i.indkey[0] WHERE i.indrelid='pg_temp.bench_write_thin'::regclass AND i.indnkeyatts=1 AND a.attname IN ('bank_id','fact_type','event_date') AND NOT i.indisunique AND i.indpred IS NULL""")
    assert {row["attname"] for row in indexes} == {"bank_id", "fact_type", "event_date"}, indexes
    for row in indexes:
        # Names come from the catalog of the temporary table created above.
        await db.execute(f"DROP INDEX {row['name']}")
    timings = [[], []]
    tables = ("bench_write_full", "bench_write_thin")
    for repetition in range(6):
        for i in range(2) if repetition % 2 == 0 else (1, 0):
            table = tables[i]
            await db.execute(f"TRUNCATE {table}")
            start = time.perf_counter()
            result = await db.execute(f"INSERT INTO {table} SELECT * FROM bench_write_source")
            assert result == "INSERT 0 20000", result
            if repetition:
                timings[i].append((time.perf_counter() - start) * 1000)
    for i, table in enumerate(tables):
        await db.execute(f"ANALYZE {table}")
        size = await db.fetchval("SELECT pg_total_relation_size($1::text::regclass)", table)
        print("B1_writes", table, "median_ms", round(statistics.median(timings[i]), 3), "bytes", size, flush=True)
    same = await db.fetchval("SELECT NOT EXISTS((SELECT id FROM bench_write_full EXCEPT SELECT id FROM bench_write_thin) UNION ALL (SELECT id FROM bench_write_thin EXCEPT SELECT id FROM bench_write_full))")
    assert same
    for predicate in ("bank_id='small-0001'", "fact_type='world'", "event_date >= '2025-01-01T00:00:00Z' AND event_date < '2025-01-02T00:00:00Z'"):
        queries = [f"SELECT count(*) FROM {table} WHERE {predicate}" for table in tables]
        assert await db.fetchval(queries[0]) == await db.fetchval(queries[1])
        await paired(db, "B1_reads_" + predicate, queries)


async def corpus_seed_reuse(db):
    # Fifty simulated banks share 1,000 unique texts. Include preparation of the
    # cached tsvectors in the paired wall-clock measurement.
    await db.execute("CREATE TEMP TABLE bench_corpus_source AS SELECT text FROM memory_units WHERE bank_id='small-0001'")
    timings = [[], []]
    for trial in range(6):
        for mode in (0, 1) if trial % 2 == 0 else (1, 0):
            start = time.perf_counter()
            if mode == 0:
                await db.execute("CREATE TEMP TABLE bench_corpus_result_0 AS SELECT b AS bank,text,to_tsvector('english',text) AS search FROM bench_corpus_source CROSS JOIN generate_series(1,50) b")
            else:
                await db.execute("CREATE TEMP TABLE bench_corpus_cached AS SELECT text,to_tsvector('english',text) AS search FROM bench_corpus_source")
                await db.execute("CREATE TEMP TABLE bench_corpus_result_1 AS SELECT b AS bank,text,search FROM bench_corpus_cached CROSS JOIN generate_series(1,50) b")
            elapsed = (time.perf_counter()-start)*1000
            if trial:
                timings[mode].append(elapsed)
        assert await db.fetchval("SELECT count(*) FROM bench_corpus_result_0") == 50000
        assert await db.fetchval("SELECT count(*) FROM bench_corpus_result_1") == 50000
        assert await db.fetchval("SELECT NOT EXISTS ((SELECT * FROM bench_corpus_result_0 EXCEPT ALL SELECT * FROM bench_corpus_result_1) UNION ALL (SELECT * FROM bench_corpus_result_1 EXCEPT ALL SELECT * FROM bench_corpus_result_0))")
        await db.execute("DROP TABLE bench_corpus_result_0,bench_corpus_result_1,bench_corpus_cached")
    print("fixture_corpus_search_vectors", "repeated_ms",round(statistics.median(timings[0]),3),"cached_ms",round(statistics.median(timings[1]),3),flush=True)


async def link_seed_indexes(db):
    # A reproducible fixture-loader comparison: identical 50k committed links
    # and index definitions, either maintained incrementally or built in bulk.
    await db.execute("""CREATE TEMP TABLE bench_links_source AS SELECT * FROM memory_links WHERE bank_id='large-01' ORDER BY from_unit_id,to_unit_id,link_type LIMIT 50000""")
    definitions = await db.fetch("SELECT indexdef FROM pg_indexes WHERE schemaname='public' AND tablename='memory_links' ORDER BY indexname")
    timings = [[], []]
    for trial in range(6):
        for mode in (0, 1) if trial % 2 == 0 else (1, 0):
            table = f"bench_links_{mode}"
            options = "INCLUDING ALL" if mode == 0 else "INCLUDING DEFAULTS INCLUDING CONSTRAINTS INCLUDING STORAGE"
            start = time.perf_counter()
            await db.execute(f"CREATE TEMP TABLE {table} (LIKE memory_links {options})")
            assert await db.execute(f"INSERT INTO {table} SELECT * FROM bench_links_source") == "INSERT 0 50000"
            if mode == 1:
                for i, row in enumerate(definitions):
                    prefix, suffix = row["indexdef"].split(" ON public.memory_links", 1)
                    kind = "CREATE UNIQUE INDEX" if prefix.startswith("CREATE UNIQUE INDEX") else "CREATE INDEX"
                    await db.execute(f"{kind} bench_links_bulk_{i} ON {table}{suffix}")
            elapsed = (time.perf_counter()-start)*1000
            if trial:
                timings[mode].append(elapsed)
            assert await db.fetchval(f"SELECT count(*) FROM {table}") == 50000
            await db.execute(f"DROP TABLE {table}")
    print("fixture_link_indexes", "incremental_ms",round(statistics.median(timings[0]),3),"bulk_ms",round(statistics.median(timings[1]),3),flush=True)


async def temporal(db):
    await db.execute("CREATE TEMP TABLE bench_temporal_seeds AS SELECT id, occurred_start AS at, fact_type FROM memory_units WHERE bank_id='large-01' AND fact_type='world' AND occurred_start BETWEEN '2025-02-01' AND '2025-11-01' ORDER BY id LIMIT 20")
    # Every fixture row has occurred_start. Match the native two directional
    # index ranges and nearest-20 merge for that populated date branch.
    computed = """SELECT s.id AS seed, n.id AS neighbor FROM bench_temporal_seeds s CROSS JOIN LATERAL (
        SELECT id FROM (
            (SELECT m.id,abs(extract(epoch FROM (m.occurred_start-s.at))) AS distance FROM memory_units m
             WHERE m.bank_id='large-01' AND m.fact_type='world' AND m.id<>s.id AND m.occurred_start>=s.at
               AND m.occurred_start<=s.at+interval '24 hours' ORDER BY m.occurred_start,m.id LIMIT 20)
            UNION ALL
            (SELECT m.id,abs(extract(epoch FROM (m.occurred_start-s.at))) AS distance FROM memory_units m
             WHERE m.bank_id='large-01' AND m.fact_type='world' AND m.id<>s.id AND m.occurred_start<s.at
               AND m.occurred_start>=s.at-interval '24 hours' ORDER BY m.occurred_start DESC,m.id LIMIT 20)
        ) nearest ORDER BY distance,id LIMIT 20
    ) n"""
    fixture = "SELECT s.id AS seed, l.to_unit_id AS neighbor FROM bench_temporal_seeds s JOIN memory_links l ON l.from_unit_id=s.id AND l.bank_id='large-01' AND l.link_type='temporal'"
    await db.execute("CREATE TEMP TABLE bench_temporal_edges AS " + computed)
    await db.execute("CREATE INDEX ON bench_temporal_edges(seed)")
    materialized = "SELECT e.seed,e.neighbor FROM bench_temporal_seeds s JOIN bench_temporal_edges e ON e.seed=s.id"
    await paired(db, "B2_temporal_fixture_vs_matched_snapshot_vs_range", [fixture, materialized, computed])
    a, b, c = [{tuple(row) for row in await db.fetch(q)} for q in (fixture, materialized, computed)]
    assert b == c
    print("B2_fixture_neighbor_overlap", len(a & c), len(a), len(c), flush=True)
    print("B2_matched_snapshot_neighbor_overlap", len(b & c), len(b), len(c), flush=True)


async def semantic(db):
    await db.execute("CREATE TEMP TABLE bench_semantic_seeds AS SELECT id,embedding FROM memory_units WHERE bank_id='large-01' AND fact_type='world' ORDER BY id LIMIT 20")
    query = """SELECT s.id AS seed, n.id AS neighbor FROM bench_semantic_seeds s CROSS JOIN LATERAL (SELECT m.id FROM memory_units m WHERE m.bank_id='large-01' AND m.fact_type='world' AND m.id<>s.id ORDER BY m.embedding <=> s.embedding LIMIT 20) n"""
    # Generate the stored baseline from actual exact nearest neighbors, rather
    # than comparing approximate probes with the fixture's synthetic links.
    hnsw = {row["name"] for row in await db.fetch("SELECT c.relname AS name FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid JOIN pg_am a ON a.oid=c.relam WHERE i.indrelid='public.memory_units'::regclass AND a.amname='hnsw'")}
    if len(hnsw) != 3:
        raise RuntimeError("The native engine benchmark must build three HNSW indexes before measuring semantic links")
    async with db.transaction():
        await db.execute("SET LOCAL enable_indexscan=off")
        _, _, _, indexes = await explain(db, query)
        assert not (set(indexes) & hnsw), indexes
        await db.execute("CREATE TEMP TABLE bench_semantic_edges AS " + query)
    await db.execute("CREATE INDEX ON bench_semantic_edges(seed); SET hnsw.ef_search=100")
    _, _, _, indexes = await explain(db, query)
    if not (set(indexes) & hnsw):
        raise RuntimeError(f"Expected the seed-neighbor query to use HNSW, got {indexes}")
    stored = "SELECT e.seed,e.neighbor FROM bench_semantic_seeds s JOIN bench_semantic_edges e ON e.seed=s.id"
    await paired(db, "B3_semantic", [stored, query])
    a, b = [{tuple(row) for row in await db.fetch(q)} for q in (stored, query)]
    print("B3_neighbor_overlap", len(a & b), len(a), len(b), flush=True)


async def cutover(db):
    await db.execute("CREATE TEMP TABLE bench_cutover_anchor AS SELECT embedding FROM memory_units WHERE bank_id='large-01' AND fact_type='world' ORDER BY id LIMIT 1; SET hnsw.ef_search=100")
    for count in (1000, 10000, 20000, 30000):
        transaction = db.transaction()
        await transaction.start()
        try:
            bank = f"cutover-{count}"
            await db.execute("INSERT INTO banks(bank_id) VALUES($1)", bank)
            await db.execute("""INSERT INTO memory_units(id,bank_id,text,embedding,fact_type,occurred_start,mentioned_at,event_date,search_vector)
                SELECT md5($1||':'||id::text)::uuid,$1,text,embedding,fact_type,occurred_start,mentioned_at,event_date,search_vector
                FROM memory_units WHERE bank_id='large-01' AND fact_type='world' ORDER BY id LIMIT $2""", bank, count)
            query = f"SELECT id FROM memory_units WHERE bank_id='{bank}' AND fact_type='world' ORDER BY embedding <=> (SELECT embedding FROM bench_cutover_anchor) LIMIT 100"
            await paired(db, f"A1_cutover_{count}_exact", [query])
            exact = {row["id"] for row in await db.fetch(query)}
            build_start = time.perf_counter()
            await db.execute(f"CREATE INDEX bench_cutover_{count} ON memory_units USING hnsw (embedding vector_cosine_ops) WHERE bank_id='{bank}' AND fact_type='world'")
            print("A1_cutover_build_seconds", count, round(time.perf_counter()-build_start, 3), flush=True)
            await paired(db, f"A1_cutover_{count}_hnsw", [query])
            approximate = {row["id"] for row in await db.fetch(query)}
            print("A1_cutover_overlap", count, len(exact & approximate), len(exact), len(approximate), flush=True)
        finally:
            await transaction.rollback()


async def ann_tuning(db):
    await db.execute("CREATE TEMP TABLE bench_ann_anchor AS SELECT embedding FROM memory_units WHERE bank_id='large-01' AND fact_type='world' ORDER BY id LIMIT 1")
    query = "SELECT id FROM memory_units WHERE bank_id='large-01' AND fact_type='world' ORDER BY embedding <=> (SELECT embedding FROM bench_ann_anchor) LIMIT 100"
    async with db.transaction():
        await db.execute("SET LOCAL enable_indexscan=off")
        await paired(db, "A1_ann_exact", [query], runs=5)
        exact = {row["id"] for row in await db.fetch(query)}
    for ef_search in (100, 200, 400, 1000):
        await db.execute("SELECT set_config('hnsw.ef_search', $1, false)", str(ef_search))
        await paired(db, f"A1_ann_ef_{ef_search}", [query], runs=5)
        indexed = {row["id"] for row in await db.fetch(query)}
        print("A1_ann_overlap", ef_search, len(exact & indexed), len(exact), len(indexed), flush=True)


async def planning(db):
    # Planner predicate-loading cost follows index count. Three representative
    # rows per bank preserve the predicates while avoiding 3,000 scans of the
    # two-million-row recall fixture during index construction.
    from_units = "SELECT DISTINCT ON(bank_id,fact_type) id,bank_id,fact_type,embedding FROM memory_units WHERE bank_id LIKE 'small-%' ORDER BY bank_id,fact_type,id"
    reuse_corpus = """SELECT md5(b.bank_id||':'||s.fact_type)::uuid AS id,b.bank_id,s.fact_type,s.embedding
        FROM banks b CROSS JOIN (SELECT DISTINCT ON(fact_type) fact_type,embedding FROM memory_units
            WHERE bank_id='small-0001' ORDER BY fact_type,id) s WHERE b.bank_id LIKE 'small-%'"""
    await paired(db, "A1_planner_fixture_setup", [from_units, reuse_corpus], runs=5)
    await db.execute("CREATE TEMP TABLE bench_plan AS " + reuse_corpus)
    assert await db.fetchval("SELECT count(*) FROM bench_plan") == 3000
    await db.execute("INSERT INTO bench_plan SELECT id,'planning-target',fact_type,embedding FROM bench_plan WHERE bank_id='small-0001'")
    await db.execute("CREATE INDEX ON bench_plan(bank_id,fact_type); ANALYZE bench_plan")
    query = "SELECT id FROM bench_plan WHERE bank_id='planning-target' AND fact_type='world' ORDER BY embedding <=> (SELECT embedding FROM bench_plan WHERE bank_id='planning-target' LIMIT 1) LIMIT 100"
    previous = 0
    for count in (0, 10, 100, 1000):
        start = time.perf_counter()
        for i in range(previous + 1, count + 1):
            bank = f"small-{i:04d}"
            for fact_type in ("world", "experience", "observation"):
                name = f"bench_hnsw_{i}_{fact_type}"
                await db.execute(f"CREATE INDEX {name} ON bench_plan USING hnsw (embedding vector_cosine_ops) WHERE bank_id='{bank}' AND fact_type='{fact_type}'")
        previous = count
        print("A1_partial_indexes", count * 3, "incremental_build_seconds", round(time.perf_counter()-start,3), flush=True)
        await paired(db, f"A1_planning_{count * 3}_small_indexes", [query])
    await db.execute("DROP TABLE bench_plan")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("before-index", "after-index", "cutover", "ann-tuning"))
    args = parser.parse_args()
    db = await asyncpg.connect(os.environ["HINDSIGHT_ARCH_BENCH_DATABASE_URL"], command_timeout=1200)
    try:
        if not await db.fetchval("SELECT to_regclass('public.hindsight_architecture_benchmark')::text"):
            raise RuntimeError("benchmark requires an isolated seeded database")
        marker = await db.fetchrow("SELECT fixture,initial_units,initial_links FROM hindsight_architecture_benchmark")
        if marker is None or tuple(marker) != ("doc18", 2_000_000, 8_000_000):
            raise RuntimeError("incorrect benchmark fixture marker")
        await db.execute("SET jit=off; SET maintenance_work_mem='256MB'")
        if args.phase == "before-index":
            indexed = await db.fetchval("SELECT EXISTS(SELECT 1 FROM pg_indexes WHERE schemaname='public' AND tablename='memory_units' AND indexdef ILIKE '%USING hnsw%')")
            units = await db.fetchval("SELECT count(*) FROM memory_units")
            if indexed or units != 2_000_000:
                raise RuntimeError("before-index requires the fresh two-million-unit seed")
            await index_overhead(db)
            await link_seed_indexes(db)
            await corpus_seed_reuse(db)
            await temporal(db)
            for table in ("memory_units", "memory_links"):
                count = await db.fetchval(f"SELECT count(*) FROM {table}")
                size = await db.fetchval("SELECT pg_total_relation_size($1::text::regclass)", table)
                print("size", table, "rows", count, "bytes", size, "bytes_per_1000_units", size / 2000, flush=True)
        elif args.phase == "cutover":
            await cutover(db)
        elif args.phase == "ann-tuning":
            await ann_tuning(db)
        else:
            indexes = await db.fetch("SELECT c.relname AS name,pg_relation_size(c.oid) AS bytes FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid JOIN pg_am a ON a.oid=c.relam WHERE i.indrelid='public.memory_units'::regclass AND a.amname='hnsw' ORDER BY c.relname")
            for index in indexes:
                print("HNSW_index_size", index["name"], index["bytes"], flush=True)
            print("HNSW_total_bytes", sum(index["bytes"] for index in indexes), flush=True)
            await semantic(db)
            await cutover(db)
            await ann_tuning(db)
            await planning(db)
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
