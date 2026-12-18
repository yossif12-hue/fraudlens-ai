#!/usr/bin/env python3
"""Bounded local load test for FraudLens. Refuses non-loopback targets by design."""

from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]


def checked_base(value: str) -> str:
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise argparse.ArgumentTypeError(
            "Only a local HTTP URL (localhost/127.0.0.1/::1) is allowed."
        )
    return value.rstrip("/")


def request(base: str, kind: str) -> tuple[int, float, str | None]:
    started = time.perf_counter()
    try:
        if kind == "demo":
            req = urllib.request.Request(f"{base}/api/demo")
        else:
            content = (ROOT / "sample_transactions.csv").read_bytes()
            boundary = "----fraudlens-local-load-test"
            payload = (
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample_transactions.csv"\r\n'
                    f"Content-Type: text/csv\r\n\r\n"
                ).encode()
                + content
                + f"\r\n--{boundary}--\r\n".encode()
            )
            req = urllib.request.Request(
                f"{base}/api/analyze",
                data=payload,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=60) as response:
            response.read()
            return response.status, time.perf_counter() - started, None
    except urllib.error.HTTPError as exc:
        exc.read()
        return exc.code, time.perf_counter() - started, str(exc)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, time.perf_counter() - started, str(exc)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))] * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", type=checked_base, default="http://127.0.0.1:8000")
    parser.add_argument("--demo-requests", type=int, default=20)
    parser.add_argument("--upload-requests", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()
    total = args.demo_requests + args.upload_requests
    if min(args.demo_requests, args.upload_requests) < 0 or total < 1 or total > 5000:
        parser.error("Request counts must be non-negative and total between 1 and 5,000.")
    if not 1 <= args.concurrency <= 64:
        parser.error("Concurrency must be between 1 and 64 workers.")
    if not (ROOT / "sample_transactions.csv").is_file():
        parser.error("sample_transactions.csv is missing.")

    cases = ["demo"] * args.demo_requests + ["upload"] * args.upload_requests
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda kind: request(args.base_url, kind), cases))
    elapsed = time.perf_counter() - started
    print(
        f"total={total} concurrency={args.concurrency} elapsed_s={elapsed:.2f} throughput_rps={total / elapsed:.2f}"
    )
    failed = False
    offset = 0
    for kind, count in (("demo", args.demo_requests), ("upload", args.upload_requests)):
        rows = results[offset : offset + count]
        offset += count
        if not rows:
            continue
        latencies = [row[1] for row in rows]
        errors = [row for row in rows if row[0] != 200]
        failed |= bool(errors)
        print(
            f"{kind}: requests={count} ok={count - len(errors)} errors={len(errors)} "
            f"p50_ms={percentile(latencies, 0.50):.1f} p95_ms={percentile(latencies, 0.95):.1f} "
            f"p99_ms={percentile(latencies, 0.99):.1f} max_ms={max(latencies) * 1000:.1f}"
        )
        for row in errors[:3]:
            print(f"  error: status={row[0]} detail={row[2]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
