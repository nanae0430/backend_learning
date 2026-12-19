import asyncio, httpx, time


async def delay_5():
    start = time.perf_counter()
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000",
        timeout=20.0,
    ) as client:
        results = await asyncio.gather(
            client.get("/delay"),
            client.get("/delay"),
            client.get("/delay"),
            client.get("/delay"),
            client.get("/delay"),
        )
    return time.perf_counter() - start


if __name__ == "__main__":
    print(delay_5())
