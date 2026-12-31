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

# 31/12 lane-B truy 6/14 tran rong: ca 6 deu co gia Bet365 that tren
# 365Scores, rong vi khop ten sai (Central Coast Mariners chon "Central"
# Brazil, Auckland FC chon Auckland City, Middlesbrough chon U21,
# Al Fayha/Al Hazem phien am khac 365, Wolves la biet danh). Sua:
# cham diem competitor thay vi lay match dau tien, marker doi B/U21/nu
# phai khop ca hai phia, alias phien am/biet danh da kiem live.
_WORD_ALIAS = {
    "wolverhampton": "wolves", "fayha": "feiha", "hazem": "hazm",
    "bromwich": "brom", "utd": "united",
}
_PHRASE_ALIAS = {
    "paris saint germain": "psg", "athletic club": "athletic bilbao",
    "queens park rangers": "qpr",
}
_MARKERS = {"u15", "u16", "u17", "u18", "u19", "u20", "u21", "u23",
            "ii", "iii", "iv", "b", "res", "reserve", "reserves",
            "academy", "w", "women", "lionesses", "youth", "castilla",
            "fortuna", "madrid b"}
_SUFFIX = {"fc", "cf", "sc", "afc", "city", "united", "town", "rovers",
           "wanderers", "club", "athletic", "albion", "county", "hotspur"}

def _tokens(name):
    t = strip_accents(name).replace("-", " ").replace(".", " ")
    t = " ".join(t.split())
    for phrase, repl in _PHRASE_ALIAS.items():
        if t == phrase:
            t = repl
    return [_WORD_ALIAS.get(w, w) for w in t.split() if w]

_MARKER_CLASS = {"ii": "reserve", "iii": "reserve", "iv": "reserve",
                 "b": "reserve", "res": "reserve", "reserve": "reserve",
                 "reserves": "reserve", "castilla": "reserve",
                 "fortuna": "reserve", "w": "women", "women": "women",
                 "lionesses": "women", "academy": "youth", "youth": "youth"}

def _markers(name):
    # Real Sociedad II (ESPN) = Real Sociedad B (365): marker du bi
    # cung lop thi khop, lech lop (senior vs B/U21/nu) thi loai.
    return {_MARKER_CLASS.get(w, w) for w in _tokens(name) if w in _MARKERS}

def _distinctive(name):
    return {w for w in _tokens(name)
            if len(w) > 2 and w not in _SUFFIX and w not in _MARKERS
            and w not in ("the", "real") or w == "psg"}

def _name_score(candidate, target):
    """Diem khop ten doi: -1 = loai. Marker B/U21/nu lech hai phia thi
    loai thang (khong khop doi lon cho doi B va nguoc lai)."""
    if not candidate or not target:
        return -1
    if _markers(candidate) != _markers(target):
        return -1
    if _tokens(candidate) == _tokens(target):
        return 100
    cand_suf = {w for w in _tokens(candidate) if w in _SUFFIX}
    tgt_suf = {w for w in _tokens(target) if w in _SUFFIX}
    if cand_suf and tgt_suf and not (cand_suf & tgt_suf):
        return -1  # Auckland City != Auckland FC, Bristol Rovers != City
    dc, dt = _distinctive(candidate), _distinctive(target)
    if not dc or not dt:
        return -1
    inter = dc & dt
    if not inter or not (dc <= dt or dt <= dc):
        return -1
    return 10 * len(inter) - 3 * len(dc - dt) - 2 * len(dt - dc)

def _name_match(a, b):
    return _name_score(a, b) >= 0

def _search_queries(name):
    qs = [name]
    low = strip_accents(name).strip()
    if low.startswith("al "):
        qs.append("Al-" + name[3:].strip())  # 365: Al-Kholood, search "kholood" rong
    words = sorted(_team_words(name), key=len, reverse=True)
    if words:
        qs.append(words[0])
    seen, out = set(), []
    for q in qs:
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out

async def _resolve_competitor(client, team):
    best, best_score = None, -1
    for q in _search_queries(team):
        res = await client.get(
            f"{S365_HOST}/web/search/?query={urllib.parse.quote(q)}&langId=1",
            headers=HEADERS, timeout=5)
        for c in (res.json().get("competitors") or []):
            if c.get("sportId") != 1:
                continue
            s = _name_score(c.get("name", ""), team)
            if s > best_score or (s == best_score and s >= 0 and best is not None
                                  and (c.get("popularityRank") or 0) > (best.get("popularityRank") or 0)):
                best, best_score = c, s
        if best_score >= 100:
            break
        # Du diem chac (khop het tu dac trung) thi dung, khoi ton search.
        if best is not None and best_score >= 10 * max(1, len(_distinctive(team))) - 3:
            break
    return best if best_score >= 0 else None

async def _find_game_id(client, home, away):
    # Neo theo competitor id phia nha truoc; nha khong resolve duoc
    # (Middlesbrough senior khong ra search, chi U21) thi neo phia khach.
    for side, team, other in (("home", home, away), ("away", away, home)):
        comp = await _resolve_competitor(client, team)
        if not comp:
            continue
        games_res = await client.get(
            f"{S365_HOST}/web/games/current/?appTypeId=5&langId=1&competitors={comp.get('id')}",
            headers=HEADERS, timeout=5)
        for g in games_res.json().get("games") or []:
            hc = g.get("homeCompetitor") or {}
            ac = g.get("awayCompetitor") or {}
            if side == "home":
                if hc.get("id") == comp.get("id") and _name_match(ac.get("name", ""), other):
                    return g.get("id")
            else:
                if ac.get("id") == comp.get("id") and _name_match(hc.get("name", ""), other):
                    return g.get("id")
    return None

async def fetch_365scores_odds(client: httpx.AsyncClient, home: str, away: str):
    # 31/12 shape that: /web/search/ tra competitors (khong co games);
    # /web/games/current/?competitors=<id> tra tran; gia that nam o
    # game.promotedPredictions[].odds.options[].rate.decimal.
    try:
        gid = await _find_game_id(client, home, away)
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
        elif sport in ("football", "soccer") and time.time() - now < 3.5:
            # Node cat o 9s; 365 da ton >3,5s thi bo 2 tang chua tung
            # tra gia nay de tra rong nhanh, fail-closed.
            import asyncio as _aio
            for cand in await _aio.gather(fetch_oddspedia_odds(client, home, away), fetch_nowgoal_odds(client, home, away), return_exceptions=True):
                if _has_markets(cand):
                    result = cand
                    break

    if result:
        result["updated_at"] = int(now)
        ODDS_CACHE[match_id] = {"ts": now, "data": result}
    return result
