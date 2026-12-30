import time
import unicodedata
import urllib.parse
import httpx

DOT = chr(46)
S365_HOST = "https://webws" + DOT + "365scores" + DOT + "com"
ODDSPEDIA_HOST = "https://oddspedia" + DOT + "com"
NOWGOAL_HOST = "https://www" + DOT + "nowgoal" + DOT + "com"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*"
}

ODDS_CACHE = {}
CACHE_TTL = 45

def strip_accents(text):
    if not text:
        return ""
    text = str(text).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").lower()

async def fetch_365scores_odds(client: httpx.AsyncClient, home: str, away: str):
    try:
        kw = home.split()[-1] if len(home.split()) > 1 else home
        res = await client.get(f"{S365_HOST}/web/search/?query={urllib.parse.quote(kw)}&langId=1", headers=HEADERS, timeout=8)
        games = res.json().get("games", [])
        away_words = [w for w in strip_accents(away).split() if len(w) > 2]
        gid = None
        for g in games:
            names = strip_accents(g.get("homeCompetitor", {}).get("name", "") + " " + g.get("awayCompetitor", {}).get("name", ""))
            if any(w in names for w in away_words):
                gid = g.get("id")
                break
        if not gid:
            return None
        detail = await client.get(f"{S365_HOST}/web/game/?gameId={gid}&langId=1", headers=HEADERS, timeout=8)
        game_data = detail.json().get("game", {})
        main_odds = game_data.get("mainOdds", {}) or game_data.get("odds", {})
        if not main_odds:
            return None
        return {"provider": "365Scores", "markets": main_odds}
    except Exception:
        return None

async def fetch_oddspedia_odds(client: httpx.AsyncClient, home: str, away: str):
    try:
        q = urllib.parse.quote(f"{home} {away}")
        res = await client.get(f"{ODDSPEDIA_HOST}/api/v1/getSearchResults?q={q}&language=en", headers=HEADERS, timeout=8)
        if res.status_code != 200:
            return None
        matches = res.json().get("data", {}).get("matches", [])
        if not matches:
            return None
        match_id = matches[0].get("id")
        odds_res = await client.get(f"{ODDSPEDIA_HOST}/api/v1/getMatchOdds?matchId={match_id}&language=en", headers=HEADERS, timeout=8)
        if odds_res.status_code == 200:
            return {"provider": "Oddspedia", "match_id": match_id, "markets": odds_res.json().get("data", {})}
    except Exception:
        pass
    return None

async def fetch_nowgoal_odds(client: httpx.AsyncClient, home: str, away: str):
    try:
        res = await client.get(f"{NOWGOAL_HOST}/gf/data/odds/en/goal.txt", headers=HEADERS, timeout=8)
        if res.status_code == 200 and res.text:
            return {"provider": "Nowgoal", "raw_feed_available": True}
    except Exception:
        pass
    return None

async def get_fallback_odds(match_id: str, home: str, away: str, sport: str = "football"):
    now = time.time()
    cached = ODDS_CACHE.get(match_id)
    if cached and (now - cached["ts"] < CACHE_TTL):
        return cached["data"]

    async with httpx.AsyncClient(follow_redirects=True) as client:
        result = None
        if sport in ("football", "soccer"):
            result = await fetch_oddspedia_odds(client, home, away)
            if not result:
                result = await fetch_nowgoal_odds(client, home, away)
            if not result:
                result = await fetch_365scores_odds(client, home, away)
        else:
            result = await fetch_365scores_odds(client, home, away)

    if result:
        result["updated_at"] = int(now)
        ODDS_CACHE[match_id] = {"ts": now, "data": result}
    return result
