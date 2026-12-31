# tri_source_enricher.py v2 (lane D, 31/12/2026) — LOCAL, chua day GitHub.
# Nguon DUOC PHEP: 365Scores + ESPN only. FotMob da bo han khoi logic/du lieu lap
# (Sep chua doi luat FotMob). Khong doi UI/keo goc: chi bo sung field thieu.
# Thay doi so voi ban tren repo (241 dong):
#  1. Bo FotMob/LanusStats; 365Scores goi thang bang requests.
#  2. ESPN lay theo event-id trong web_match_id (espn_<league>_<id>) cho MOI mon
#     ke ca bong da (ban cu chi lay non-football + khop ten -> football espn=null,
#     lineup/h2h/table/form/injuries tu nguon duoc phep = 0/230).
#     Field ESPN: lineups(rosters/boxscore players), statistics, score, h2h
#     (seasonseries), table(standings), form(lastFiveGames), injuries, leaders.
#  3. Cache theo FIELD: tran con thieu field lap duoc thi quet bo sung, ke ca khi
#     da co ruot mot phan (ban cu bo qua neu co bat ky nguon nao -> tran ruot mong
#     khong bao gio duoc lap). Merge chi lap cho trong, khong de field da co.
#  4. Guard doi B/reserve/youth/women hai phia trong is_team_match + khop theo
#     tu tron (word-boundary), khong khop chuoi con: "Benfica B" khong khop
#     "Benfica", "Real Madrid Castilla" khong khop "Real Madrid".
#  5. Ghi lai file thi bo khoa sources.fotmob cu (du lieu khong duoc phep dung).
import os
import re
import json
import time
import unicodedata
import urllib.parse
from datetime import datetime, timezone

import requests

INPUT_FILE = os.environ.get("ENRICH_INPUT", "active_matches.json")
OUT_DIR = os.environ.get("ENRICH_OUT_DIR", "data/enriched")
os.makedirs(OUT_DIR, exist_ok=True)

DOT = chr(46)
S365_HOST = "https://webws" + DOT + "365scores" + DOT + "com"
ESPN_HOST = "https://site" + DOT + "api" + DOT + "espn" + DOT + "com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"}

VN_TEAM_MAP = {
    "công an hà nội": "Cong An Ha Noi",
    "hà nội": "Ha Noi FC",
    "hà nội fc": "Ha Noi FC",
    "hanoi fc": "Ha Noi FC",
    "thép xanh nam định": "Nam Dinh",
    "nam định": "Nam Dinh",
    "thể công viettel": "The Cong-Viettel",
    "viettel": "The Cong-Viettel",
    "hải phòng": "Hai Phong",
    "đông á thanh hóa": "Thanh Hoa",
    "thanh hóa": "Thanh Hoa",
    "sông lam nghệ an": "Song Lam Nghe An",
    "hồng lĩnh hà tĩnh": "Hong Linh Ha Tinh",
    "hoàng anh gia lai": "Hoang Anh Gia Lai",
    "hagl": "Hoang Anh Gia Lai",
    "shb đà nẵng": "SHB Da Nang",
    "đà nẵng": "SHB Da Nang",
    "công an tp.hcm": "Cong An TP HCM",
    "ninh bình": "Phu Dong Ninh Binh",
    "bắc ninh": "Bac Ninh",
    "trường tươi đồng nai": "Truong Tuoi Binh Phuoc",
}

# Field can lap; thieu bat ky field nao (tu nguon duoc phep) -> quet bo sung.
FIELDS = ("lineup", "statistics", "score", "h2h", "table", "form", "injuries")


def strip_accents(text):
    if not text:
        return ""
    text = str(text).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").lower()


def normalize_name(name):
    return VN_TEAM_MAP.get(str(name).strip().lower(), str(name))


# --- Guard doi B / reserve / youth / women ---------------------------------
# Marker phai khop ca hai phia: doi lon khong bao gio khop doi B va nguoc lai.
_RESERVE_TOKENS = {"b", "ii", "iii", "reserve", "reserves", "youth", "academy",
                   "u17", "u18", "u19", "u20", "u21", "u23", "castilla", "atletic"}
_WOMEN_TOKENS = {"women", "woman", "w", "ladies", "femenino", "femeni", "frauen"}


def _tokens(name):
    return re.findall(r"[a-z0-9]+", strip_accents(name))


def team_markers(name):
    toks = _tokens(name)
    markers = set()
    # Token reserve chi tinh khi o cuoi ten (Benfica B, Ajax II, Barca Atletic)
    # hoac la token rieng dac trung (Castilla, Reserves, U21...) o bat ky dau.
    for i, t in enumerate(toks):
        if t in ("castilla", "atletic", "reserve", "reserves", "youth", "academy") or re.fullmatch(r"u(17|18|19|20|21|23)", t):
            markers.add("reserve")
        elif t in ("b", "ii", "iii") and i == len(toks) - 1 and len(toks) > 1:
            markers.add("reserve")
        elif t in _WOMEN_TOKENS and (i == len(toks) - 1 or t in ("women", "ladies")):
            markers.add("women")
    return markers


_STOP = {"fc", "united", "city", "club", "real", "sporting", "the", "de", "cf", "sc", "ac", "afc"}


def is_team_match(target, candidate):
    """Khop ten doi: marker B/reserve/women phai giong nhau ca hai phia,
    va it nhat mot tu dac trung khop tron tu (khong khop chuoi con)."""
    if not target or not candidate:
        return False
    if team_markers(target) != team_markers(candidate):
        return False
    t_words = [w for w in _tokens(target) if len(w) > 2 and w not in _STOP]
    if not t_words:
        t_words = [w for w in _tokens(target) if len(w) > 1 and w not in _RESERVE_TOKENS]
    c_words = set(_tokens(candidate))
    return any(w in c_words for w in t_words)


def pair_match(home, away, cand_home, cand_away):
    return (is_team_match(home, cand_home) and is_team_match(away, cand_away)) or \
           (is_team_match(home, cand_away) and is_team_match(away, cand_home))


# --- Field completeness (chi tinh nguon duoc phep) --------------------------
def _ne(v):
    return bool(v) and v not in ([], {}, [{}])


def present_fields(sources):
    s3 = (sources or {}).get("scores365") or {}
    es = (sources or {}).get("espn") or {}
    sc = s3.get("scores") or {}
    return {
        "lineup": _ne(s3.get("lineups")) or _ne(es.get("lineups")),
        "statistics": _ne(s3.get("statistics")) or _ne(es.get("statistics")),
        "score": sc.get("home") is not None or sc.get("away") is not None or _ne(es.get("score")),
        "h2h": _ne(es.get("h2h")),
        "table": _ne(es.get("table")),
        "form": _ne(es.get("form")),
        "injuries": _ne(es.get("injuries")),
    }


def missing_fields(sources):
    pf = present_fields(sources)
    return [f for f in FIELDS if not pf[f]]


def merge_sources(old, new):
    """Chi lap cho trong: field da co du lieu that thi giu nguyen, khong de."""
    merged = {}
    for src in ("scores365", "espn"):
        o = (old or {}).get(src) or {}
        n = (new or {}).get(src) or {}
        if not o and not n:
            merged[src] = None
            continue
        m = dict(n)
        for k, v in o.items():
            if _ne(v) or v is not None and not _ne(m.get(k)):
                if _ne(v):
                    m[k] = v
        merged[src] = m or None
    return merged


# --- ESPN theo event-id ------------------------------------------------------
_ESPN_LEAGUE = {  # prefix trong web_match_id -> (sport, league)
    "nba": ("basketball", "nba"), "nhl": ("hockey", "nhl"),
    "nfl": ("football", "nfl"), "mlb": ("baseball", "mlb"),
}


def espn_route(web_id, sport):
    """espn_eng_1_401879186 -> (soccer, eng.1, 401879186); espn_nba_4019.. -> NBA."""
    parts = str(web_id).split("_")
    if len(parts) < 3 or parts[0] != "espn" or not parts[-1].isdigit():
        return None
    mid = parts[1:-1]
    if len(mid) == 1 and mid[0] in _ESPN_LEAGUE:
        sp, lg = _ESPN_LEAGUE[mid[0]]
        return sp, lg, parts[-1]
    league = ".".join(mid)
    sp = {"football": "soccer", "basketball": "basketball", "hockey": "hockey",
          "american_football": "football"}.get(sport, "soccer")
    return sp, league, parts[-1]


def get_espn_detail(web_id, sport):
    route = espn_route(web_id, sport)
    if not route:
        return None
    sp, lg, eid = route
    try:
        r = requests.get(f"{ESPN_HOST}/apis/site/v2/sports/{sp}/{lg}/summary?event={eid}",
                         headers=HEADERS, timeout=20)
        if not r.ok:
            return None
        d = r.json()
    except Exception:
        return None
    comp = ((d.get("header") or {}).get("competitions") or [{}])[0]
    competitors = comp.get("competitors") or []
    score = None
    if any(c.get("score") is not None for c in competitors):
        by_ha = {c.get("homeAway"): c.get("score") for c in competitors}
        score = {"home": by_ha.get("home"), "away": by_ha.get("away"),
                 "status": ((comp.get("status") or {}).get("type") or {}).get("name")}
    # Tia payload: ban tho ESPN ~260KB/tran (60MB/230 file) -> chi giu field dung.
    def team_name(t):
        return (t or {}).get("displayName") or (t or {}).get("name")
    lineups = []
    for r in d.get("rosters") or []:
        if not _ne(r.get("roster")):
            continue
        lineups.append({
            "team": team_name(r.get("team")), "homeAway": r.get("homeAway"),
            "formation": r.get("formation"),
            "roster": [{
                "name": (p.get("athlete") or {}).get("displayName"),
                "jersey": p.get("jersey"),
                "position": (p.get("position") or {}).get("abbreviation"),
                "starter": p.get("starter"), "formationPlace": p.get("formationPlace"),
            } for p in r["roster"]],
        })
    box = d.get("boxscore") or {}
    if not lineups:
        for p in box.get("players") or []:
            if _ne(p.get("statistics")):
                lineups.append({"team": team_name(p.get("team")),
                                "players": p.get("statistics")})
    stats = [{
        "team": team_name(t.get("team")), "homeAway": t.get("homeAway"),
        "statistics": [{"name": s.get("name"), "displayValue": s.get("displayValue")}
                       for s in t.get("statistics") or []],
    } for t in box.get("teams") or [] if _ne(t.get("statistics"))]
    h2h = [{
        "title": s.get("title"), "summary": s.get("summary"),
        "events": [{"id": e.get("id"), "date": e.get("date"),
                    "competitors": [{"team": team_name(c.get("team")),
                                     "homeAway": c.get("homeAway"),
                                     "score": c.get("score"), "winner": c.get("winner")}
                                    for c in e.get("competitors") or []]}
                   for e in s.get("events") or []],
    } for s in d.get("seasonseries") or []]
    table = None
    if d.get("standings"):
        table = {"header": d["standings"].get("header"), "groups": [{
            "name": g.get("name"),
            "entries": [{"team": e.get("team"), "id": e.get("id"),
                         "stats": {s.get("name"): s.get("value") for s in e.get("stats") or []}}
                        for e in ((g.get("standings") or {}).get("entries") or [])],
        } for g in d["standings"].get("groups") or []]}
    form = [{
        "team": team_name(f.get("team")),
        "events": [{"id": e.get("id"), "date": e.get("date") or e.get("gameDate"),
                    "opponent": team_name(e.get("opponent")),
                    "score": e.get("score"), "result": e.get("gameResult")}
                   for e in f.get("events") or []],
    } for f in d.get("lastFiveGames") or [] if _ne(f.get("events"))]
    injuries = [{
        "team": team_name(i.get("team")),
        "injuries": [{"name": (x.get("athlete") or {}).get("displayName"),
                      "status": x.get("status"),
                      "type": (x.get("details") or {}).get("type")}
                     for x in i.get("injuries") or []],
    } for i in d.get("injuries") or [] if _ne(i.get("injuries"))]
    return {
        "espn_id": eid, "league": lg,
        "score": score,
        "lineups": lineups or None,
        "statistics": stats or None,
        "h2h": h2h or None,
        "table": table,
        "form": form or None,
        "injuries": injuries or None,
    }


# --- 365Scores ---------------------------------------------------------------
def _get_json(url):
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()


def load_365_global():
    games = []
    for sport_id in (1, 2, 3, 4, 5, 30, 144):
        try:
            games.extend(_get_json(f"{S365_HOST}/web/games/current/?sportId={sport_id}&langId=1").get("games", []))
        except Exception:
            pass
    return games


def get_365_detail(home, away, global_games, allow_search=True):
    matched_gid = None
    for g in global_games:
        h = (g.get("homeCompetitor") or {}).get("name", "")
        a = (g.get("awayCompetitor") or {}).get("name", "")
        if pair_match(home, away, h, a):
            matched_gid = g.get("id")
            break
    if not matched_gid and allow_search:
        try:
            kw = home.split()[-1] if len(home.split()) > 1 else home
            res = _get_json(f"{S365_HOST}/web/search/?query={urllib.parse.quote(kw)}&langId=1")
            for g in res.get("games", []):
                h = (g.get("homeCompetitor") or {}).get("name", "")
                a = (g.get("awayCompetitor") or {}).get("name", "")
                if pair_match(home, away, h, a):
                    matched_gid = g.get("id")
                    break
        except Exception:
            pass
    if not matched_gid:
        return None
    try:
        full = _get_json(f"{S365_HOST}/web/game/?gameId={matched_gid}&langId=1").get("game", {})
        if not full:
            return None
        return {
            "game_id": matched_gid,
            "sport": full.get("sportName"),
            "competition": full.get("competitionDisplayName"),
            "status": full.get("statusText"),
            "scores": {
                "home": (full.get("homeCompetitor") or {}).get("score"),
                "away": (full.get("awayCompetitor") or {}).get("score"),
                "stages": full.get("stages", []),
            },
            "statistics": full.get("statistics") or None,
            "lineups": full.get("lineups") or None,
        }
    except Exception:
        return None


def enrich_one(match, global_games, old_sources):
    web_id = str(match["web_match_id"])
    sport = (match.get("sport") or "football").lower()
    home = normalize_name(match["home"])
    away = normalize_name(match["away"])
    missing = missing_fields(old_sources)
    new = {"scores365": None, "espn": None}
    # ESPN lap duoc hau het field; 365 bo sung score/statistics/lineups.
    if missing:
        new["espn"] = get_espn_detail(web_id, sport)
    still = missing_fields(merge_sources(old_sources, new))
    if any(f in still for f in ("lineup", "statistics", "score")):
        # 365 do thuc te chi lap duoc score (lineups/statistics rong 0/230);
        # search chi khi thieu score va tran da toi ngay, tranh 13 phut/luot.
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        allow_search = "score" in still and str(match.get("date") or "")[:10] <= today
        new["scores365"] = get_365_detail(home, away, global_games, allow_search)
    return merge_sources(old_sources, new)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    active_matches = loaded.get("matches", []) if isinstance(loaded, dict) else loaded

    print("Dang tai kho tran toan cau 365Scores...")
    global_games = load_365_global()
    print(f"-> Da nap {len(global_games)} tran 365Scores.")

    scanned = skipped = stripped_fotmob = 0
    for match in active_matches:
        web_id = str(match["web_match_id"])
        sport = (match.get("sport") or "football").lower()
        out_path = os.path.join(OUT_DIR, f"{web_id}.json")
        old = {}
        if os.path.exists(out_path):
            try:
                with open(out_path, "r", encoding="utf-8") as oldf:
                    old = json.load(oldf)
            except Exception:
                old = {}
        old_sources = old.get("sources") or {}
        if "fotmob" in old_sources:
            stripped_fotmob += 1
        # Cache theo field: du field tu nguon duoc phep moi bo qua.
        if old and not missing_fields(old_sources) and "fotmob" not in old_sources:
            skipped += 1
            continue
        scanned += 1
        sources = enrich_one(match, global_games, old_sources)
        fused = {
            "web_match_id": web_id,
            "sport": sport,
            "home": normalize_name(match["home"]),
            "away": normalize_name(match["away"]),
            "sources": sources,
            "_meta": {
                "enricher": "v2-365scores-espn-only",
                "scanned_at": datetime.now(timezone.utc).isoformat(),
                "missing_fields": missing_fields(sources),
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fused, f, ensure_ascii=False, indent=2)
        print(f">>> [{web_id}] thieu con: {fused['_meta']['missing_fields']}")
        time.sleep(0.3)
    print(f"HOAN TAT! quet bo sung {scanned}, bo qua du field {skipped}, "
          f"bo khoa fotmob cu {stripped_fotmob}, tong {len(active_matches)} tran.")


if __name__ == "__main__":
    main()
