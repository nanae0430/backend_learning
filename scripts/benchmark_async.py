import asyncio, httpx, time, math, statistics, uuid

BASE_URL = "http://127.0.0.1:8001"
TOTAL_REQUESTS = 8
CONCURRENCY = 2


async def delay_5(path: str):
    start = time.perf_counter()
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8001",
        timeout=20.0,
    ) as client:
        results = await asyncio.gather(
            client.get(path),
            client.get(path),
            client.get(path),
            client.get(path),
            client.get(path),
        )
    for response in results:
        response.raise_for_status()
    return time.perf_counter() - start


async def run_batch(client, queries, concurrency):
    semaphore = asyncio.Semaphore(concurrency)
    latencies = []
    success = 0
    errors = []

    async def send_request(query):
        nonlocal success

        async with semaphore:
            start = time.perf_counter()

            try:
                response = await client.get(
                    "/search",
                    params={
                        "query": query,
                        "top_k": 5,
                    },
                )

                elapsed = time.perf_counter() - start
                latencies.append(elapsed)

                if response.status_code == 200:
                    success += 1
                else:
                    errors.append(response.status_code)

            except Exception as exc:
                errors.append(str(exc))

    start = time.perf_counter()

    await asyncio.gather(*(send_request(q) for q in queries))

    total_time = time.perf_counter() - start

    if not latencies:
        print("No successful HTTP responses")
        print("Errors:", errors)
        return

    ordered = sorted(latencies)

    p95_index = math.ceil(len(ordered) * 0.95) - 1

    print(f"Requests: {len(queries)}")
    print(f"Concurrency: {concurrency}")
    print(f"Success: {success}")
    print(f"Errors: {len(errors)}")
    print(f"Total time: {total_time:.3f}s")
    print(f"Throughput: {success / total_time:.2f} req/s")
    print(f"Average latency: {statistics.mean(latencies):.3f}s")
    print(f"Median latency: {statistics.median(latencies):.3f}s")
    print(f"P95 latency: {ordered[p95_index]:.3f}s")
    print(f"Max latency: {max(latencies):.3f}s")

    if errors:
        print("Error details:", errors)


async def main():
    run_id = uuid.uuid4().hex[:8]

    queries = [
        f"Transformer self attention loadtest-{run_id}-{i}"
        for i in range(TOTAL_REQUESTS)
    ]

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=60.0,
    ) as client:

        print("\n========== Cold Cache ==========")
        await run_batch(client, queries, CONCURRENCY)

        print("\n========== Warm Cache ==========")
        await run_batch(client, queries, CONCURRENCY)


if __name__ == "__main__":
    asyncio.run(main())

# if __name__ == "__main__":
#     for path in ["/delay", "/delay/blocking", "/delay/thread", "/delay/offload"]:
#         print(path, "\t", asyncio.run(delay_5(path)))

import asyncio
import httpx
import time
import math
import statistics
import uuid

BASE_URL = "http://127.0.0.1:8001"
TOTAL_REQUESTS = 40
CONCURRENCY_LEVELS = [1, 2, 4, 8]


async def run_batch(client, concurrency):
    run_id = uuid.uuid4().hex[:10]

    queries = [f"Transformer loadtest-{run_id}-{i}" for i in range(TOTAL_REQUESTS)]

    semaphore = asyncio.Semaphore(concurrency)

    latencies = []
    statuses = []
    errors = []

    async def send_request(query):
        async with semaphore:
            start = time.perf_counter()

            try:
                response = await client.get(
                    "/search",
                    params={
                        "query": query,
                        "top_k": 5,
                    },
                )

                elapsed = time.perf_counter() - start
                latencies.append(elapsed)
                statuses.append(response.status_code)

                if response.status_code != 200:
                    errors.append(f"{response.status_code}: {response.text[:200]}")

            except Exception as exc:
                errors.append(str(exc))

    start = time.perf_counter()

    await asyncio.gather(*(send_request(q) for q in queries))

    total_time = time.perf_counter() - start

    success = statuses.count(200)

    if not latencies:
        print("No responses received.")
        print("Errors:", errors)
        return

    ordered = sorted(latencies)
    p95_index = math.ceil(len(ordered) * 0.95) - 1

    print(f"\nConcurrency: {concurrency}")
    print(f"Requests: {TOTAL_REQUESTS}")
    print(f"Success: {success}")
    print(f"Errors: {len(errors)}")
    print(f"Total time: {total_time:.3f}s")
    print(f"Throughput: {success / total_time:.2f} req/s")
    print(f"Average latency: " f"{statistics.mean(latencies):.3f}s")
    print(f"Median latency: " f"{statistics.median(latencies):.3f}s")
    print(f"P95 latency: {ordered[p95_index]:.3f}s")
    print(f"Max latency: {max(latencies):.3f}s")

    if errors:
        print("Error details:", errors)


async def main():
    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=120.0,
        limits=httpx.Limits(max_connections=20),
    ) as client:

        # 预热模型，避免首次执行带来的额外影响
        warmup = await client.get(
            "/search",
            params={
                "query": f"benchmark-warmup-{uuid.uuid4().hex}",
                "top_k": 5,
            },
        )

        print("Warmup status:", warmup.status_code)

        for concurrency in CONCURRENCY_LEVELS:
            await run_batch(client, concurrency)


if __name__ == "__main__":
    asyncio.run(main())
