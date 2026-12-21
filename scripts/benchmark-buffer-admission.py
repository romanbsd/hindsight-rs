#!/usr/bin/env python3
"""Measure peak process RSS and throughput under concurrent buffer preparation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import resource
import statistics
import subprocess
import sys
import threading
import time


def trial(bounded):
    # Equal 16 MiB requests make the weighted reservation equivalent to four
    # concurrent requests on a 64 MiB budget. Touch each allocated page.
    slots = threading.Semaphore(4 if bounded else 16)
    barrier = threading.Barrier(16)
    size = 16 * 1024 * 1024

    def prepare(index):
        barrier.wait()
        with slots:
            data = bytearray(size)
            for offset in range(0, size, 4096):
                data[offset] = index + 1
            time.sleep(0.05)
            return sum(data[::4096])

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(prepare, range(16)))
    assert results == [(index + 1) * (size // 4096) for index in range(16)]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        rss /= 1024
    return {"elapsed_ms": (time.perf_counter() - started) * 1000, "peak_rss_kib": rss}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", choices=("baseline", "bounded"))
    args = parser.parse_args()
    if args.child:
        print(json.dumps(trial(args.child == "bounded")))
        return
    samples = {"baseline": [], "bounded": []}
    for index in range(6):
        for variant in (["baseline", "bounded"] if index % 2 == 0 else ["bounded", "baseline"]):
            row = json.loads(subprocess.check_output([sys.executable, __file__, "--child", variant], text=True))
            if index:
                samples[variant].append(row)
    for name, rows in samples.items():
        print(name, {field: round(statistics.median(row[field] for row in rows), 2) for field in rows[0]})


if __name__ == "__main__":
    main()
