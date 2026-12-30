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

def _team_words(name):
    stop = {"fc", "cf", "sc", "afc", "city", "united", "town", "rovers", "wanderers", "the"}
    return [w for w in strip_accents(name).replace("-", " ").split() if len(w) > 2 and w not in stop]

def _name_match(a, b):
    ka, kb = strip_accents(a).strip(), strip_accents(b).strip()
    if ka and ka == kb:
        return True
    wa, wb = set(_team_words(a)), set(_team_words(b))
    return bool(wa and wb and (wa <= wb or wb <= wa))

async def fetch_365scores_odds(client: httpx.AsyncClient, home: str, away: str):
    # 31/12 shape that: /web/search/ tra competitors (khong co games);
    # /web/games/current/?competitors=<id> tra tran; gia that nam o
    # game.promotedPredictions[].odds.options[].rate.decimal.
    try:
        words = _team_words(home)
        kw = words[0] if words else home
        res = await client.get(f"{S365_HOST}/web/search/?query={urllib.parse.quote(kw)}&langId=1", headers=HEADERS, timeout=5)
        comps = [c for c in (res.json().get("competitors") or []) if c.get("sportId") == 1]
        comp = next((c for c in comps if _name_match(c.get("name", ""), home)), comps[0] if comps else None)
        if not comp:
            return None
        games_res = await client.get(
            f"{S365_HOST}/web/games/current/?appTypeId=5&langId=1&competitors={comp.get('id')}",
            headers=HEADERS, timeout=5)
        gid = None
        for g in games_res.json().get("games") or []:
            hn = (g.get("homeCompetitor") or {}).get("name", "")
            an = (g.get("awayCompetitor") or {}).get("name", "")
            if _name_match(hn, home) and _name_match(an, away):
                gid = g.get("id")
                break
        if not gid:
            return None
        # 31/12 ktra lai: thieu userCountryId thi 365Scores tra hasBets=False, chi co vote khong odds (0/100 tran). Co param nay gia Bet365 that.
        detail = await client.get(f"{S365_HOST}/web/game/?appTypeId=5&langId=1&userCountryId=1&gameId={gid}", headers=HEADERS, timeout=6)
        game = detail.json().get("game") or {}
        markets = []
        for p in ((game.get("promotedPredictions") or {}).get("predictions") or []):
            o = p.get("odds") or {}
            opts = o.get("options") or []
            if not opts:
                continue
            lt = o.get("lineType") or {}
            title = str(p.get("title") or lt.get("name") or "")
            bk = (o.get("bookmaker") or {}).get("name") or "365Scores"
            vals = []
            for x in opts:
                dec = (x.get("rate") or {}).get("decimal")
                if not dec:
                    continue
                nm = str(x.get("name") or "")
                if nm == "1":
                    nm = home
                elif nm == "2":
                    nm = away
                elif nm.upper() == "X":
                    nm = "Hòa"
                vals.append({"value": nm, "odd": str(dec)})
            if len(vals) < 2:
                continue
            low = title.lower()
            if "who will win" in low or "full time result" in low or "1x2" in low:
                markets.append({"id": "1x2", "name": "1X2", "bookmaker": bk, "values": vals})
            elif "total goals" in low or "over" in low:
                import re as _re
                m = _re.search(r"(\d+(?:\.\d+)?)", title)
                pt = m.group(1) if m else ""
                vv = []
                for v in vals:
                    lab = v["value"].lower()
                    if "over" in lab:
                        vv.append({"value": ("Tài " + pt).strip(), "odd": v["odd"]})
                    elif "under" in lab:
                        vv.append({"value": ("Xỉu " + pt).strip(), "odd": v["odd"]})
                if len(vv) >= 2:
                    markets.append({"id": "over-under", "name": "Tài xỉu", "bookmaker": bk, "values": vv})
        if not markets:
            return None
        return {"provider": "365Scores", "markets": markets}
    except Exception:
        return None

async def fetch_oddspedia_odds(client: httpx.AsyncClient, home: str, away: str):
    try:
        q = urllib.parse.quote(f"{home} {away}")
        res = await client.get(f"{ODDSPEDIA_HOST}/api/v1/getSearchResults?q={q}&language=en", headers=HEADERS, timeout=5)
        if res.status_code != 200:
            return None
        matches = res.json().get("data", {}).get("matches", [])
        if not matches:
            return None
        match_id = matches[0].get("id")
        odds_res = await client.get(f"{ODDSPEDIA_HOST}/api/v1/getMatchOdds?matchId={match_id}&language=en", headers=HEADERS, timeout=5)
        if odds_res.status_code == 200:
            return {"provider": "Oddspedia", "match_id": match_id, "markets": odds_res.json().get("data", {})}
    except Exception:
        pass
    return None

async def fetch_nowgoal_odds(client: httpx.AsyncClient, home: str, away: str):
    try:
        res = await client.get(f"{NOWGOAL_HOST}/gf/data/odds/en/goal.txt", headers=HEADERS, timeout=5)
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

    def _has_markets(r):
        # 31/12: tang chi tinh khi co markets that; Nowgoal raw-only
        # khong duoc chan 365Scores o tang sau.
        return bool(r and r.get("markets"))

    async with httpx.AsyncClient(follow_redirects=True) as client:
        result = None
        # 31/12 ktra lai: 3 tang tuan tu ton 13-17s (Oddspedia/Nowgoal bi chan)
        # vuot timeout 9s cua Node, khong bao gio toi 365Scores. Chay 365 truoc,
        # rong moi thu 2 tang kia song song.
        cand = await fetch_365scores_odds(client, home, away)
        if _has_markets(cand):
            result = cand
        elif sport in ("football", "soccer"):
            import asyncio as _aio
            for cand in await _aio.gather(fetch_oddspedia_odds(client, home, away), fetch_nowgoal_odds(client, home, away), return_exceptions=True):
                if _has_markets(cand):
                    result = cand
                    break

    if result:
        result["updated_at"] = int(now)
        ODDS_CACHE[match_id] = {"ts": now, "data": result}
    return result
