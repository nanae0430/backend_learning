import asyncio, httpx, time


async def delay_5(path: str):
    start = time.perf_counter()
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000",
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


if __name__ == "__main__":
    for path in ["/delay", "/delay/blocking", "/delay/thread", "/delay/offload"]:
        print(path, "\t", asyncio.run(delay_5(path)))
