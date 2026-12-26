#!/usr/bin/env python3
"""Measure Rust and the pinned Python server with the same stub-backed API workload."""

import argparse
import asyncio
import gc
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import tempfile
import time

from systest import PYTHON_VERSION, ROOT, prepare_suite


def summarize(samples):
    ordered = sorted(samples)
    return {"median_ms": round(statistics.median(ordered) * 1000, 3), "p95_ms": round(ordered[max(0, (len(ordered) * 95 + 99) // 100 - 1)] * 1000, 3)}


def fixture_fact(i):
    return f"Benchmark notebook entry record-{i:04d} contains the distinct topic-{i:04d}."


def checked_results(response, expected):
    texts = [item.text for item in response.results[:10]]
    if not texts or texts[0] != expected:
        raise AssertionError(f"Expected {expected!r} at rank one, got {texts[:3]!r}")
    return texts


async def benchmark(output, count):
    from hindsight_client import Hindsight
    from hindsight_system_tests import Stubs, start_hindsight_server, start_stub_server, wait_until_settled
    from hindsight_system_tests.payloads import consolidation, extracted, fact
    from hindsight_system_tests.reflect import reflect_loop

    stubs = Stubs()
    facts = [fixture_fact(i) for i in range(count)]
    stubs.llm.on_step("extract_facts").answers_with(
        lambda request: extracted(*(fact(text) for i, text in enumerate(facts) if f"[record-{i:04d}]" in request.all_text))
    )
    stubs.llm.on_step("consolidate").returns(consolidation())
    answer = "Benchmark notebook entry record-0000 contains its distinct topic."
    reflect_loop(stubs.llm, answer=answer, query="record-0000 topic-0000")
    stub = start_stub_server(stubs)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    server = None
    rss_samples = []
    sampling = True

    async def sample_rss():
        while sampling:
            try:
                result = await asyncio.to_thread(subprocess.check_output, ["ps", "-o", "rss=", "-p", str(server._process.pid)], text=True)
                rss_samples.append(int(result.strip()))
            except (ValueError, subprocess.CalledProcessError):
                break
            await asyncio.sleep(0.2)

    try:
        started = time.perf_counter()
        server = start_hindsight_server(stub_url=stub.url, log_path=output.with_suffix(".log"), extra_env={
            "HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION": "false",
            "HINDSIGHT_API_ENABLE_OBSERVATIONS": "false",
            "HINDSIGHT_API_ENABLE_KB": "false",
            "HINDSIGHT_API_VECTOR_INDEX_MIN_ROWS": "10000",
            "HINDSIGHT_API_DB_POOL_MIN_SIZE": "1",
            "HINDSIGHT_API_DB_POOL_MAX_SIZE": "10",
        })
        startup = time.perf_counter() - started
        sampler = asyncio.create_task(sample_rss())
        client = Hindsight(base_url=server.url)
        bank = "benchmark-sync"
        latency = []
        # The client and the stub share this process, so a full collection here (about 30 ms)
        # would be charged to whichever request was in flight and decide the p95.
        gc.collect()
        gc.freeze()
        gc.disable()
        try:
            for i in range(count):
                started = time.perf_counter()
                await client.aretain(bank_id=bank, content=f"[record-{i:04d}] {facts[i]}", document_id=f"record-{i:04d}", timestamp="2025-03-01T00:00:00Z")
                latency.append(time.perf_counter() - started)
            assert (await client.memory.list_memories(bank, limit=100)).total == count
            assert (await client.documents.list_documents(bank)).total == count
            recall = []
            results = []
            for i in range(count):
                started = time.perf_counter()
                response = await client.arecall(bank_id=bank, query=f"record-{i:04d} topic-{i:04d}", budget="mid", max_tokens=1024)
                recall.append(time.perf_counter() - started)
                results.append(checked_results(response, facts[i]))
            reflect = []
            for _ in range(4):
                started = time.perf_counter()
                response = await client.areflect(bank_id=bank, query="What did notebook record-0000 contain?")
                reflect.append(time.perf_counter() - started)
                assert response.text == answer, response.text
            items = [{"content": f"[record-{i:04d}] {facts[i]}", "document_id": f"record-{i:04d}", "timestamp": "2025-03-01T00:00:00Z"} for i in range(count)]
            started = time.perf_counter()
            await client.aretain_batch(bank_id="benchmark-worker", items=items, retain_async=True)
            await wait_until_settled(client, "benchmark-worker")
            worker_elapsed = time.perf_counter() - started
            assert (await client.memory.list_memories("benchmark-worker", limit=100)).total == count
            assert (await client.documents.list_documents("benchmark-worker")).total == count
            worker_result = await client.arecall(bank_id="benchmark-worker", query="record-0000 topic-0000", budget="mid")
            checked_results(worker_result, facts[0])
            assert not stubs.llm.unmatched, stubs.llm.unmatched
            assert not stubs.rejected_requests, stubs.rejected_requests
        finally:
            gc.enable()
            sampling = False
            await sampler
            await client.aclose()
        report = {
            "startup_ms": round(startup * 1000, 3),
            "retain": summarize(latency), "retain_facts_per_second": round(count / sum(latency), 3),
            "recall": summarize(recall), "reflect": summarize(reflect),
            "worker_seconds_including_settle_poll": round(worker_elapsed, 3),
            "worker_facts_per_second": round(count / worker_elapsed, 3),
            "peak_sampled_server_rss_kib": max(rss_samples, default=0),
            "llm_calls": len(stubs.llm.calls), "embedding_calls": len(stubs.embeddings.calls),
            "retain_samples_ms": [round(sample * 1000, 3) for sample in latency],
            "recall_samples_ms": [round(sample * 1000, 3) for sample in recall],
            "expected_rank_one": len(results),
            "retrieved_top_ten": results,
        }
    finally:
        if server is not None:
            server.stop()
        stub.stop()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    report["child_cpu_seconds"] = round(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, 3)
    output.write_text(json.dumps(report, indent=2) + "\n")


async def verify_migration(output, write_marker):
    import httpx
    from hindsight_client import Hindsight
    from hindsight_system_tests import Stubs, start_hindsight_server, start_stub_server, run_hindsight_admin
    from hindsight_system_tests.payloads import extracted, fact

    stubs = Stubs()
    stubs.llm.on_step("extract_facts", contains="migration verification marker").returns(extracted(fact("Migration verification marker survives native retain.")))
    stub = start_stub_server(stubs)
    server = None
    settings = {"HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION": "false", "HINDSIGHT_API_ENABLE_OBSERVATIONS": "false", "HINDSIGHT_API_ENABLE_KB": "false", "HINDSIGHT_API_VECTOR_INDEX_MIN_ROWS": "10000"}
    try:
        if write_marker:
            run_hindsight_admin(["run-db-migration", "--schema", "public"], stub_url=stub.url, log_path=output.with_name("native-adoption-admin.log"), extra_env=settings)
        server = start_hindsight_server(stub_url=stub.url, log_path=output.with_suffix(".log"), extra_env=settings)
        client = Hindsight(base_url=server.url)
        try:
            response = await client.arecall(bank_id="benchmark-sync", query="record-0000 topic-0000", budget="mid")
            checked_results(response, fixture_fact(0))
            async with httpx.AsyncClient(base_url=server.url) as http:
                document = await http.get("/v1/default/banks/benchmark-sync/documents/record-0000")
                document.raise_for_status()
                document_id = document.json().get("id", document.json().get("document_id"))
                assert document_id == "record-0000", document.json()
                operations = await http.get("/v1/default/banks/benchmark-worker/operations?status=completed&limit=100")
                operations.raise_for_status()
                assert operations.json()["operations"], operations.json()
                if write_marker:
                    await client.aretain(bank_id="benchmark-sync", content="migration verification marker", document_id="migration-check")
                    marker = await client.arecall(bank_id="benchmark-sync", query="Migration verification marker", budget="mid")
                    assert any("Migration verification marker" in item.text for item in marker.results)
                else:
                    marker = await http.get("/v1/default/banks/benchmark-sync/documents/migration-check")
                    assert marker.status_code == 404, marker.text
                output.write_text(json.dumps({"existing_document": document_id, "completed_operations": len(operations.json()["operations"]), "top_texts": [item.text for item in response.results[:3]], "native_marker_written": write_marker}, indent=2) + "\n")
        finally:
            await client.aclose()
    finally:
        if server is not None:
            server.stop()
        stub.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-bin-dir", type=Path)
    parser.add_argument("--rust-bin-dir", type=Path, default=ROOT / "target/release")
    parser.add_argument("--python-database-url")
    parser.add_argument("--rust-database-url")
    parser.add_argument("--migration-database-url", help="Empty test database for Python-to-Rust adoption")
    parser.add_argument("--rollback-database-url", help="Empty test database for restoration to Python")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=90)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--migration-child", choices=("adopt", "rollback"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        parser.error("--count must be between 1 and 100")
    if args.child:
        asyncio.run(benchmark(args.output.resolve(), args.count))
        return
    if args.migration_child:
        asyncio.run(verify_migration(args.output.resolve(), args.migration_child == "adopt"))
        return
    if not args.python_bin_dir or not args.python_database_url or not args.rust_database_url or args.python_database_url == args.rust_database_url:
        parser.error("Provide separate disposable PostgreSQL 18 databases and the pinned Python binary directory")
    if bool(args.migration_database_url) != bool(args.rollback_database_url) or len({url for url in (args.python_database_url,args.rust_database_url,args.migration_database_url,args.rollback_database_url) if url}) != (4 if args.migration_database_url else 2):
        parser.error("For migration rehearsal, provide two additional distinct empty database URLs")
    for database in (args.python_database_url, args.rust_database_url, args.migration_database_url, args.rollback_database_url):
        if database is None:
            continue
        ready = subprocess.check_output(
            ["psql", "-XAt", "-v", "ON_ERROR_STOP=1", "--dbname", database, "-c",
             "SELECT current_setting('server_version_num')::int / 10000 = 18 AND to_regclass('public.banks') IS NULL"],
            text=True,
        ).strip()
        if ready != "t":
            parser.error("Each benchmark database must be PostgreSQL 18 with no existing Hindsight banks table")
    args.output.mkdir(parents=True, exist_ok=True)
    reports = {}
    with tempfile.TemporaryDirectory(prefix="hs-reference-benchmark-") as temporary:
        suite = prepare_suite(Path(temporary))
        for name, binary, database in [("python", args.python_bin_dir, args.python_database_url), ("rust", args.rust_bin_dir, args.rust_database_url)]:
            report = args.output.resolve() / f"{name}.json"
            subprocess.run(["uv", "run", "--frozen", "--python", PYTHON_VERSION, "python", str(Path(__file__).resolve()), "--child", "--count", str(args.count), "--output", str(report)], cwd=suite, env=os.environ | {"HINDSIGHT_SYSTEST_SERVER_CMD": str(binary.resolve()), "HINDSIGHT_SYSTEST_DATABASE_URL": database}, check=True)
            reports[name] = json.loads(report.read_text())
        if args.migration_database_url:
            dump = args.output.resolve() / "python-before-rust.dump"
            subprocess.run(["pg_dump", "--format=custom", "--no-owner", "--no-acl", "--file", str(dump), args.python_database_url], check=True)
            for mode, binary, database in [("adopt",args.rust_bin_dir,args.migration_database_url),("rollback",args.python_bin_dir,args.rollback_database_url)]:
                subprocess.run(["pg_restore", "--exit-on-error", "--no-owner", "--no-acl", "--dbname", database, str(dump)], check=True)
                report = args.output.resolve() / f"migration-{mode}.json"
                subprocess.run(["uv", "run", "--frozen", "--python", PYTHON_VERSION, "python", str(Path(__file__).resolve()), "--migration-child", mode, "--output", str(report)], cwd=suite, env=os.environ | {"HINDSIGHT_SYSTEST_SERVER_CMD": str(binary.resolve()), "HINDSIGHT_SYSTEST_DATABASE_URL": database}, check=True)
                reports[f"migration_{mode}"] = json.loads(report.read_text())
    for name in ("python", "rust"):
        for samples in ("retain_samples_ms", "recall_samples_ms"):
            reports[name].pop(samples)  # Kept in the per-server JSON files.
    pairs = list(zip(reports["python"].pop("retrieved_top_ten"), reports["rust"].pop("retrieved_top_ten"), strict=True))
    reports["queries"] = len(pairs)
    reports["top_one_matches"] = sum(bool(a and b and a[0] == b[0]) for a, b in pairs)
    reports["top_ten_overlap"] = [len(set(a) & set(b)) for a, b in pairs]
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        # PostgreSQL command arguments may include credentials in the URL.
        raise SystemExit(f"Benchmark subprocess failed with status {error.returncode}") from None
