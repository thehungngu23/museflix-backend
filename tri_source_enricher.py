"""Tri-source enricher: FotMob + SofaScore + 365Scores -> data/enriched/*.json.

Sua 31/12/2026 (lane B):
- 365Scores: nap danh sach tran bang endpoint TONG
  GET https://webws.365scores.com/web/games/allscores/
      ?appTypeId=5&langId=1&timezoneName=Asia/Ho_Chi_Minh&userCountryId=14
      &sports=1,2,3,4,5,6,7,8,9&startDate=DD/MM/YYYY&endDate=DD/MM/YYYY
  cho 3 ngay quanh hom nay (hom qua/hom nay/ngay mai, gio VN), cong them
  ngay +2/+3 de phu cua so active (now-36h .. now+4 ngay).
  Endpoint cu games/current|fixtures|results?sportId=<id>&langId=1 tra
  0 tran (thieu appTypeId/userCountryId, sportId don khong co competitions)
  nen pool 365 rong, scores365 null gan het, CBA/KBL/NBL rong sach.
  Tran bo sung id s365_<competitionId>_<gameId> thi lay thang
  /web/game/?gameId= + /web/game/stats/?games= bang gameId da biet,
  khong khop lai theo ten.
- SofaScore: log ro pool tung mon + loi tung request (truoc day nuot
  exception im lang nen khong biet chan IP hay khop ten). Cua so ngay
  -2..+4 thay -1..+1. Them american_football (gach duoi) vao sport map.
- Giu du lieu cu: nguon nao luot nay lay khong duoc thi giu ban cu neu co,
  khong ghi de null len du lieu that. FotMob da co lineup/stats thi khong
  hut lai (day la phan ton thoi gian nhat, 31 phut/792 tran).
- In SUMMARY dem nguon co du lieu that + bong ro theo giai cuoi luot.
Chi lấp hụt, khong doi keo/bo cuc.
"""
import collections
import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

INPUT_FILE = "active_matches.json"
OUT_DIR = "data/enriched"
DOT = chr(46)
S365_HOST = "https://webws" + DOT + "365scores" + DOT + "com"
SOFA_HOST = "https://api" + DOT + "sofascore" + DOT + "com"
S365_QS = ("appTypeId=5&langId=1&timezoneName=Asia%2FHo_Chi_Minh"
           "&userCountryId=14")
VN_TZ = timezone(timedelta(hours=7))

VN_TEAM_MAP = {
    "công an hà nội": "Cong An Ha Noi", "hà nội": "Ha Noi FC", "hà nội fc": "Ha Noi FC", "hanoi fc": "Ha Noi FC",
    "thép xanh nam định": "Nam Dinh", "nam định": "Nam Dinh", "thể công viettel": "The Cong-Viettel",
    "viettel": "The Cong-Viettel", "hải phòng": "Hai Phong", "đông á thanh hóa": "Thanh Hoa",
    "thanh hóa": "Thanh Hoa", "sông lam nghệ an": "Song Lam Nghe An", "hồng lĩnh hà tĩnh": "Hong Linh Ha Tinh",
    "hoàng anh gia lai": "Hoang Anh Gia Lai", "hagl": "Hoang Anh Gia Lai", "shb đà nẵng": "SHB Da Nang",
    "đà nẵng": "SHB Da Nang", "công an tp.hcm": "Cong An TP HCM", "ninh bình": "Phu Dong Ninh Binh",
    "bắc ninh": "Bac Ninh", "trường tươi đồng nai": "Truong Tuoi Binh Phuoc",
    "becamex bình dương": "Becamex Binh Duong", "bình dương": "Becamex Binh Duong",
    "quy nhơn bình định": "Binh Dinh", "bình định": "Binh Dinh",
    "tp.hcm": "Ho Chi Minh City", "clb tp.hcm": "Ho Chi Minh City", "quảng nam": "Quang Nam"
}

SOFA_SPORT_MAP = {
    "football": "football", "soccer": "football", "tennis": "tennis",
    "basketball": "basketball", "nba": "basketball", "cba": "basketball", "kbl": "basketball", "nbl": "basketball", "vtb": "basketball",
    "american-football": "american-football", "american_football": "american-football", "nfl": "american-football", "volleyball": "volleyball",
    "handball": "handball", "table-tennis": "table-tennis", "tabletennis": "table-tennis",
    "hockey": "ice-hockey", "ice-hockey": "ice-hockey", "nhl": "ice-hockey", "baseball": "baseball",
    "darts": "darts", "esports": "esports", "lol": "esports", "csgo": "esports", "cs2": "esports", "dota2": "esports",
    "motorsport": "motorsport", "f1": "motorsport", "racing": "motorsport", "cycling": "cycling",
    "cricket": "cricket", "mma": "mma", "ufc": "mma", "rugby": "rugby", "futsal": "futsal",
    "badminton": "badminton", "water-polo": "water-polo", "snooker": "snooker", "aussie-rules": "aussie-rules",
    "beach-volleyball": "beach-volleyball", "floorball": "floorball", "bandy": "bandy", "padel": "padel"
}

# competitionId bong ro 365 -> ten giai (de dem SUMMARY)
BASKETBALL_COMPETITIONS = {
    103: "NBA", 106: "WNBA", 5623: "NBA G League",
    7630: "NCAA Basketball", 7930: "NCAA Basketball (W)",
    5911: "CBA", 569: "EuroLeague", 329: "EuroCup",
    5450: "VTB United League", 401: "Korean Basketball League",
    5486: "NBL (Australia)", 399: "NBL (Czech)",
    548: "ABA League", 6391: "FIBA Champions League",
    6282: "FIBA Europe Cup", 6076: "PBA Philippine Cup",
    6817: "Euroleague Women",
}


def strip_accents(t):
    if not t:
        return ""
    t = str(t).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", t)
                   if unicodedata.category(c) != "Mn").lower()


def normalize_name(n):
    return VN_TEAM_MAP.get(str(n).strip().lower(), str(n))


def is_team_match(target, cand):
    stop = {"fc", "united", "city", "club", "real", "sporting", "athletic", "sc", "cf", "ac", "as", "basketball", "bc", "bk", "kk", "tigers", "lions", "dragons", "eagles", "sharks", "ducks", "bears", "wolves", "kings", "knights", "sakers", "promy", "sonicboom", "kogas", "mobis", "phoebus", "thunders", "red", "boosters", "skywalkers", "breakers", "wildcats", "taipans", "bullets", "hawks", "phoenix", "jackjumpers", "36ers", "southern", "royal", "leopards"}
    tw = [w for w in strip_accents(target).split() if len(w) > 2 and w not in stop] \
        or [w for w in strip_accents(target).split() if len(w) > 1]
    cs = strip_accents(cand)
    return any(w in cs for w in tw)


def get_json(url, timeout=30):
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------- 365Scores
def load_365_pool(today_vn):
    """Endpoint tong allscores, 3 ngay quanh hom nay + 2 ngay ke tiep.

    Tra (games_by_id, dem_bong_ro_theo_giai_trong_pool).
    """
    games = {}
    for delta in (-1, 0, 1, 2, 3):
        day = today_vn + timedelta(days=delta)
        ds = urllib.parse.quote(day.strftime("%d/%m/%Y"), safe="")
        url = (f"{S365_HOST}/web/games/allscores/?{S365_QS}"
               f"&sports=1,2,3,4,5,6,7,8,9&startDate={ds}&endDate={ds}")
        try:
            data = get_json(url)
            rows = data.get("games", []) if isinstance(data, dict) else []
        except Exception as err:
            print(f"[365] allscores {day} LOI {type(err).__name__}: {err}")
            rows = []
        for g in rows:
            if isinstance(g, dict) and g.get("id") is not None:
                games[g["id"]] = g
        print(f"[365] allscores {day}: {len(rows)} tran")
    by_comp = collections.Counter()
    for g in games.values():
        if g.get("sportId") == 2:
            by_comp[BASKETBALL_COMPETITIONS.get(g.get("competitionId"))
                    or g.get("competitionDisplayName") or "?"] += 1
    print(f"[365] pool tong {len(games)} tran; bong ro theo giai: "
          f"{dict(by_comp.most_common())}")
    return games, by_comp


def fetch_365_detail(gid):
    """Chi tiet 1 tran 365 theo gameId: ti so theo hiep, thong ke, doi hinh."""
    try:
        full = get_json(f"{S365_HOST}/web/game/?{S365_QS}&gameId={gid}").get("game", {})
    except Exception as err:
        print(f"[365] game {gid} LOI {type(err).__name__}: {err}")
        return None
    if not full:
        return None
    statistics = full.get("statistics") or []
    if not statistics and full.get("hasStats"):
        try:
            statistics = get_json(
                f"{S365_HOST}/web/game/stats/?{S365_QS}&games={gid}"
            ).get("statistics", [])
        except Exception:
            statistics = []
    home_id = (full.get("homeCompetitor") or {}).get("id")
    away_id = (full.get("awayCompetitor") or {}).get("id")
    members = full.get("members") or []
    lineups = {
        "home": [m for m in members if m.get("competitorId") == home_id],
        "away": [m for m in members if m.get("competitorId") == away_id],
    }
    return {
        "game_id": gid,
        "competition_id": full.get("competitionId"),
        "competition": full.get("competitionDisplayName"),
        "status": full.get("statusText"),
        "scores": {
            "home": (full.get("homeCompetitor") or {}).get("score"),
            "away": (full.get("awayCompetitor") or {}).get("score"),
            "stages": full.get("stages", []),
        },
        "statistics": statistics,
        "lineups": lineups if (lineups["home"] or lineups["away"]) else {},
        "members": members,
        "venue": full.get("venue"),
        "has_stats": bool(full.get("hasStats")),
        "has_lineups": bool(full.get("hasLineups")),
    }


def get_365(wid, home, away, pool):
    # Tran bo sung tu 365: gameId nam san trong web_match_id, lay thang.
    m = re.fullmatch(r"s365_(\d+)_(\d+)", str(wid))
    if m:
        return fetch_365_detail(int(m.group(2)))
    gid = next((g.get("id") for g in pool.values()
                if (is_team_match(home, (g.get("homeCompetitor") or {}).get("name", ""))
                    and is_team_match(away, (g.get("awayCompetitor") or {}).get("name", "")))
                or (is_team_match(home, (g.get("awayCompetitor") or {}).get("name", ""))
                    and is_team_match(away, (g.get("homeCompetitor") or {}).get("name", "")))),
               None)
    if not gid:
        # Fallback: search tra competitors (khong co games), lay competitor
        # doi nha roi hoi tran cua competitor do.
        try:
            kw = home.split()[-1] if len(home.split()) > 1 else home
            comps = get_json(
                f"{S365_HOST}/web/search/?{S365_QS}&query={urllib.parse.quote(kw)}"
            ).get("competitors", [])
            comp = next((c for c in comps if is_team_match(home, c.get("name", ""))), None)
            if comp:
                rows = get_json(
                    f"{S365_HOST}/web/games/current/?{S365_QS}&competitors={comp.get('id')}"
                ).get("games", [])
                gid = next((g.get("id") for g in rows
                            if is_team_match(away, (g.get("homeCompetitor") or {}).get("name", ""))
                            or is_team_match(away, (g.get("awayCompetitor") or {}).get("name", ""))),
                           None)
        except Exception:
            gid = None
    return fetch_365_detail(gid) if gid else None


# ---------------------------------------------------------------- SofaScore
def load_sofa_pools(sofa, sports, today_utc):
    pools = {}
    if sofa is None:
        print("[Sofa] LanusStats khong nap duoc, bo qua SofaScore")
        return pools
    for sp in sorted(sports):
        pool, errors = [], []
        for delta in (-2, -1, 0, 1, 2, 3, 4):
            ds = (today_utc + timedelta(days=delta)).strftime("%Y-%m-%d")
            try:
                pool.extend(sofa.sofascore_request(
                    f"{SOFA_HOST}/api/v1/sport/{sp}/scheduled-events/{ds}"
                ).get("events", []))
            except Exception as err:
                errors.append(f"{ds}:{type(err).__name__}:{str(err)[:120]}")
        pools[sp] = pool
        print(f"[Sofa] pool {sp}: {len(pool)} events, {len(errors)} loi"
              + (f" | {errors[0]}" if errors else ""))
    if pools and all(not p for p in pools.values()):
        print("[Sofa] SOFA_POOL_EMPTY toan bo mon: scheduled-events khong tra "
              "event nao (chan IP/bot hoac LanusStats loi), sofascore se null, "
              "365Scores la nguon bong ro chinh")
    return pools


def get_sofa(sofa, pools, sport, home, away):
    sp = SOFA_SPORT_MAP.get(sport)
    if not sp or sofa is None:
        return None
    mev = next((ev for ev in pools.get(sp, [])
                if (is_team_match(home, (ev.get("homeTeam") or {}).get("name", ""))
                    and is_team_match(away, (ev.get("awayTeam") or {}).get("name", "")))
                or (is_team_match(home, (ev.get("awayTeam") or {}).get("name", ""))
                    and is_team_match(away, (ev.get("homeTeam") or {}).get("name", "")))),
               None)
    if not mev:
        return None
    eid = mev.get("id")
    base = f"{SOFA_HOST}/api/v1/event/{eid}"
    st, lu, inc = {}, {}, {}
    try:
        st = sofa.sofascore_request(f"{base}/statistics")
    except Exception:
        pass
    try:
        lu = sofa.sofascore_request(f"{base}/lineups")
    except Exception:
        pass
    try:
        inc = sofa.sofascore_request(f"{base}/incidents")
    except Exception:
        pass
    return {"event_id": eid, "sport": sp,
            "tournament": (mev.get("tournament") or {}).get("name"),
            "status": (mev.get("status") or {}).get("description"),
            "home_score": mev.get("homeScore", {}),
            "away_score": mev.get("awayScore", {}),
            "statistics": st.get("statistics", []), "lineups": lu,
            "incidents": inc.get("incidents", [])}


# ------------------------------------------------------------------- FotMob
class FotMobFetcher:
    def __init__(self, fotmob):
        self.fotmob = fotmob
        self._search_cache = {}
        self._league_cache = {}

    def _search(self, home):
        if home not in self._search_cache:
            try:
                self._search_cache[home] = self.fotmob.search_team(home)
            except Exception:
                self._search_cache[home] = None
        return self._search_cache[home]

    def _league(self, lid, season):
        key = (lid, season)
        if key not in self._league_cache:
            try:
                self._league_cache[key] = self.fotmob._get_league_page(lid, season)
            except Exception:
                self._league_cache[key] = {}
        return self._league_cache[key]

    def get(self, home, away):
        if self.fotmob is None:
            return None
        try:
            df = self._search(home)
            if df is None or df.empty:
                return None
            fid = None
            for idx in range(min(3, len(df))):
                lid = int(df.iloc[idx]["league_id"])
                for ss in ("2026/2027", "2026"):
                    fid = next((int(mt.get("id")) for mt in reversed(
                        self._league(lid, ss).get("fixtures", {}).get("allMatches", []))
                        if is_team_match(home, (mt.get("home") or {}).get("name", ""))
                        and is_team_match(away, (mt.get("away") or {}).get("name", ""))),
                        None)
                    if fid:
                        break
                if fid:
                    break
            if not fid:
                return None
            raw = self.fotmob.request_match_details(fid)
            c = (raw.json() if hasattr(raw, "json") and callable(raw.json)
                 else dict(raw)).get("content", {})
            return {"match_id": fid, "lineup": c.get("lineup", {}),
                    "stats": c.get("stats", {}), "h2h": c.get("h2h", {}),
                    "table": c.get("table", {}),
                    "top_players": c.get("matchFacts", {}).get("topPlayers", {}),
                    "team_form": c.get("matchFacts", {}).get("teamForm", []),
                    "events": c.get("matchFacts", {}).get("events", {})}
        except Exception:
            return None


def load_existing(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def has_deep(sources):
    fm = sources.get("fotmob") or {}
    s3 = sources.get("scores365") or {}
    sf = sources.get("sofascore") or {}
    lineup = bool(((fm.get("lineup") or {}).get("homeTeam") or {}).get("starters")
                  or s3.get("lineups") or sf.get("lineups"))
    deep = bool(fm.get("h2h") or fm.get("table")
                or s3.get("statistics") or sf.get("statistics"))
    return lineup and deep


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(INPUT_FILE, encoding="utf-8") as f:
        active_matches = json.load(f)
    try:
        import LanusStats as ls
        fotmob = ls.FotMob()
        sofa = ls.SofaScore()
    except Exception as err:
        print(f"[LanusStats] khong nap duoc: {type(err).__name__}: {err}")
        fotmob = sofa = None
    fm = FotMobFetcher(fotmob)

    today_vn = datetime.now(VN_TZ).date()
    pool365, _ = load_365_pool(today_vn)
    needed_sofa = {SOFA_SPORT_MAP[m.get("sport", "football").lower()]
                   for m in active_matches
                   if m.get("sport", "football").lower() in SOFA_SPORT_MAP}
    sofa_pools = load_sofa_pools(sofa, needed_sofa, datetime.now(timezone.utc).date())

    up = sk = 0
    counts = collections.Counter()
    by_sport = collections.defaultdict(collections.Counter)
    bb_by_comp = collections.Counter()
    try:
        for m in active_matches:
            wid = str(m["web_match_id"])
            sp = m.get("sport", "football").lower()
            op = os.path.join(OUT_DIR, f"{wid}.json")
            old = load_existing(op)
            old_sources = old.get("sources", {}) if isinstance(old, dict) else {}
            h, a = normalize_name(m["home"]), normalize_name(m["away"])
            if has_deep(old_sources):
                sources = old_sources
                sk += 1
            else:
                old_fm = old_sources.get("fotmob")
                new_fm = old_fm if (old_fm and (old_fm.get("lineup")
                                                or old_fm.get("stats"))) \
                    else (fm.get(h, a) if sp in ("football", "soccer") else None)
                sources = {
                    "fotmob": new_fm or old_fm,
                    "sofascore": get_sofa(sofa, sofa_pools, sp, h, a)
                                 or old_sources.get("sofascore"),
                    "scores365": get_365(wid, h, a, pool365)
                                 or old_sources.get("scores365"),
                }
                fused = {"web_match_id": wid, "sport": sp, "home": h, "away": a,
                         "sources": sources}
                with open(op, "w", encoding="utf-8") as f:
                    json.dump(fused, f, ensure_ascii=False, indent=2)
                up += 1
                time.sleep(0.05)
            for name in ("fotmob", "sofascore", "scores365"):
                if sources.get(name):
                    counts[name] += 1
                    by_sport[sp][name] += 1
            if sp == "basketball" and sources.get("scores365"):
                s3 = sources["scores365"]
                bb_by_comp[BASKETBALL_COMPETITIONS.get(s3.get("competition_id"))
                           or s3.get("competition") or "?"] += 1
    finally:
        if fotmob is not None:
            try:
                fotmob.close()
            except Exception:
                pass
    print(f"DONE! Updated: {up} | Skipped: {sk}")
    print("SUMMARY " + json.dumps({
        "active": len(active_matches), "updated": up, "skipped": sk,
        "sources_non_null": dict(counts),
        "by_sport": {k: dict(v) for k, v in sorted(by_sport.items())},
        "basketball_scores365_by_competition": dict(bb_by_comp.most_common()),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
