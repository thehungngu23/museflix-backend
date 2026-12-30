import httpx
import asyncio
import time

CACHE = {}

async def get_odds(match_id: str, sport: str = "football"):
    now = time.time()
    if match_id in CACHE and (now - CACHE[match_id]["ts"]) < 45:
        return CACHE[match_id]["data"]

    async with httpx.AsyncClient(timeout=5) as client:
        data = await fetch_oddspedia(client, match_id)
        if not data and sport == "football":
            data = await fetch_nowgoal(client, match_id)
        if not data:
            data = await fetch_365scores(client, match_id)
        
        if data:
            CACHE[match_id] = {"ts": now, "data": data}
            return data
    return None

async def fetch_oddspedia(client, match_id):
    return None

async def fetch_nowgoal(client, match_id):
    return None

async def fetch_365scores(client, match_id):
    return None
