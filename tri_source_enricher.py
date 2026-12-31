"""Enricher: FotMob + 365Scores -> data/enriched/*.json (mfx545 bo SofaScore).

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
- mfx545: bo SofaScore, loc sportId dung that 1-9 khi khop ten,
  ghi standings/form/last_lineups/record truoc tran (lane E CBA),
  SUMMARY dem phu scores365 theo tung mon.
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

# mfx545: ma dung that 365Scores (do 31/12, chi 1-9). Snooker/
# TableTennis/Badminton/Darts/Esports 365 rong, KHONG them 30/34/35/36.
SPORT_365_ID = {
    "football": 1, "soccer": 1, "basketball": 2, "tennis": 3,
    "hockey": 4, "handball": 5, "american_football": 6,
    "american-football": 6, "nfl": 6, "baseball": 7,
    "volleyball": 8, "rugby": 9,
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


# 31/12 CBA trong truoc tran: game detail chua dau khong co
# lineups/statistics (dung nguon), nhung competitor co record +
# recentMatches va giai co standings (BXH + detailedRecentForm 5
# tran). Enricher cu bo het cac truong nay nen chi tiet truoc tran
# cua moi giai 365 (bong ro/hockey/bong chuyen/bong chay...) chi con
# trang thai + ten giai. Nay ghi them standings/form/last_lineups,
# cache standings theo competition + doi hinh tran gan nhat theo
# gameId trong mot luot chay de khong dot request.
_STANDINGS_CACHE = {}
_LAST_LINEUP_CACHE = {}


def _365_players(full, comp):
    """Doi hinh 1 competitor: competitor.lineups.members (status
    1 da chinh/2 du bi/4 HLV bo) join tu dien members top-level
    lay ten/so ao. Thieu lineups thi members theo competitorId."""
    members = full.get("members") or []
    by_id = {m.get("id"): m for m in members if isinstance(m, dict)}
    lu = ((comp or {}).get("lineups") or {}).get("members") or []
    out = []
    if lu:
        for m in lu:
            if not isinstance(m, dict) or m.get("status") not in (1, 2):
                continue
            info = by_id.get(m.get("id")) or {}
            name = info.get("name") or m.get("name")
            if not name:
                continue
            out.append({"name": name,
                        "jerseyNumber": info.get("jerseyNumber"),
                        "starter": m.get("status") == 1,
                        "competitorId": (comp or {}).get("id")})
        return out
    cid = (comp or {}).get("id")
    return [{"name": m.get("name"), "jerseyNumber": m.get("jerseyNumber"),
             "starter": None, "competitorId": cid}
            for m in members
            if isinstance(m, dict) and m.get("competitorId") == cid
            and m.get("name") and m.get("jerseyNumber") is not None]


def _365_standings(comp_id, season_num, stage_num):
    if comp_id in _STANDINGS_CACHE:
        return _STANDINGS_CACHE[comp_id]
    result = None
    try:
        data = get_json(f"{S365_HOST}/web/standings/?{S365_QS}"
                        f"&competitions={comp_id}")
        groups = data.get("standings") or []
        group = next((g for g in groups
                      if g.get("seasonNum") == season_num
                      and g.get("stageNum") == stage_num), None) \
            or next((g for g in groups if g.get("isCurrentStage")), None) \
            or (groups[0] if groups else None)
        if group and group.get("rows"):
            result = group
    except Exception as err:
        print(f"[365] standings {comp_id} LOI {type(err).__name__}: {err}")
    _STANDINGS_CACHE[comp_id] = result
    return result


def _365_form_and_table(full, home_comp, away_comp):
    """BXH (rows rut gon toan giai) + phong do 5 tran tu
    detailedRecentForm, chi khi ca hai competitor co mat trong
    bang theo id — khong khop thi bo fail-closed."""
    if not full.get("hasStandings") or not full.get("competitionId"):
        return None, None
    group = _365_standings(full.get("competitionId"),
                           full.get("seasonNum"), full.get("stageNum"))
    if not group:
        return None, None
    rows = group.get("rows") or []
    by_cid = {(r.get("competitor") or {}).get("id"): r for r in rows}
    home_row = by_cid.get((home_comp or {}).get("id"))
    away_row = by_cid.get((away_comp or {}).get("id"))
    if not home_row or not away_row:
        return None, None
    headers = group.get("headers") or []
    table = {
        "title": group.get("displayName"),
        "headers": headers,
        "rows": [{
            "pos": r.get("position"),
            "team": (r.get("competitor") or {}).get("name"),
            "teamId": (r.get("competitor") or {}).get("id"),
            "played": r.get("gamePlayed"), "won": r.get("gamesWon"),
            "drawn": r.get("gamesEven"), "lost": r.get("gamesLost"),
            "gd": r.get("ratio"), "points": r.get("points"),
        } for r in rows if (r.get("competitor") or {}).get("name")],
    }

    def form_of(row, cid):
        out = []
        for g in (row.get("detailedRecentForm") or [])[:10]:
            h = g.get("homeCompetitor") or {}
            a = g.get("awayCompetitor") or {}
            hs, as_ = h.get("score"), a.get("score")
            if hs is None or as_ is None or hs < 0 or as_ < 0:
                continue
            mine = hs if h.get("id") == cid else as_
            theirs = as_ if h.get("id") == cid else hs
            opp = a.get("name") if h.get("id") == cid else h.get("name")
            out.append({
                "result": "W" if mine > theirs else "D" if mine == theirs else "L",
                "opponent": opp,
                "score": f"{int(hs)} - {int(as_)}",
            })
        return out

    form = {"home": form_of(home_row, (home_comp or {}).get("id")),
            "away": form_of(away_row, (away_comp or {}).get("id"))}
    return table, (form if form["home"] or form["away"] else None)


def _365_last_lineup(comp):
    """Doi hinh tran gan nhat cua 1 doi (recentMatches[0]) khi tran
    nay chua co doi hinh. Chi lay dung competitor id, cache theo
    gameId+competitor."""
    recent = (comp or {}).get("recentMatches") or []
    cid = (comp or {}).get("id")
    if not recent or cid is None:
        return []
    key = (recent[0], cid)
    if key in _LAST_LINEUP_CACHE:
        return _LAST_LINEUP_CACHE[key]
    out = []
    try:
        full = get_json(f"{S365_HOST}/web/game/?{S365_QS}"
                        f"&gameId={recent[0]}").get("game", {})
        for side in ("homeCompetitor", "awayCompetitor"):
            c = full.get(side) or {}
            if c.get("id") == cid:
                out = _365_players(full, c)
                break
    except Exception as err:
        print(f"[365] last-lineup {key} LOI {type(err).__name__}: {err}")
    _LAST_LINEUP_CACHE[key] = out
    return out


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
    home_comp = full.get("homeCompetitor") or {}
    away_comp = full.get("awayCompetitor") or {}
    members = full.get("members") or []
    # Doi hinh chuan hoa starter that, bo HLV (truoc day ghi thang
    # tu dien members: lan HLV, khong co starter).
    lineups = {"home": _365_players(full, home_comp),
               "away": _365_players(full, away_comp)}
    table, form = _365_form_and_table(full, home_comp, away_comp)
    last_lineups = None
    if not lineups["home"] and not lineups["away"]:
        last = {"home": _365_last_lineup(home_comp),
                "away": _365_last_lineup(away_comp)}
        if last["home"] or last["away"]:
            last_lineups = last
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
        "home_competitor": {"id": home_comp.get("id"),
                            "name": home_comp.get("name"),
                            "record": home_comp.get("record")},
        "away_competitor": {"id": away_comp.get("id"),
                            "name": away_comp.get("name"),
                            "record": away_comp.get("record")},
        "standings": table,
        "form": form,
        "last_lineups": last_lineups,
        "venue": full.get("venue"),
        "has_stats": bool(full.get("hasStats")),
        "has_lineups": bool(full.get("hasLineups")),
    }


def get_365(wid, home, away, pool, sport=None):
    # Tran bo sung tu 365: gameId nam san trong web_match_id, lay thang.
    m = re.fullmatch(r"s365_(\d+)_(\d+)", str(wid))
    if m:
        return fetch_365_detail(int(m.group(2)))
    # mfx545: loc sportId khop mon truoc khi khop ten (tranh khop
    # cheo mon trung ten doi/van dong vien). Mon ngoai 1-9 thi
    # 365 khong co, tra None fail-closed.
    want_sid = SPORT_365_ID.get(str(sport or "").lower())
    if sport and want_sid is None:
        return None
    gid = next((g.get("id") for g in pool.values()
                if (want_sid is None or g.get("sportId") == want_sid)
                and ((is_team_match(home, (g.get("homeCompetitor") or {}).get("name", ""))
                    and is_team_match(away, (g.get("awayCompetitor") or {}).get("name", "")))
                or (is_team_match(home, (g.get("awayCompetitor") or {}).get("name", ""))
                    and is_team_match(away, (g.get("homeCompetitor") or {}).get("name", ""))))),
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
                            if (want_sid is None
                                or g.get("sportId") == want_sid)
                            and (is_team_match(away, (g.get("homeCompetitor") or {}).get("name", ""))
                            or is_team_match(away, (g.get("awayCompetitor") or {}).get("name", "")))),
                           None)
        except Exception:
            gid = None
    return fetch_365_detail(gid) if gid else None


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
    lineup = bool(((fm.get("lineup") or {}).get("homeTeam") or {}).get("starters")
                  or s3.get("lineups") or s3.get("last_lineups"))
    deep = bool(fm.get("h2h") or fm.get("table")
                or s3.get("statistics") or s3.get("standings"))
    return lineup and deep


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(INPUT_FILE, encoding="utf-8") as f:
        _active = json.load(f)
    active_matches = (_active.get("matches", [])
                      if isinstance(_active, dict) else _active)
    try:
        import LanusStats as ls
        fotmob = ls.FotMob()  # mfx545 bo SofaScore theo chot Sep
    except Exception as err:
        print(f"[LanusStats] khong nap duoc: {type(err).__name__}: {err}")
        fotmob = None
    fm = FotMobFetcher(fotmob)

    today_vn = datetime.now(VN_TZ).date()
    pool365, _ = load_365_pool(today_vn)

    up = sk = 0
    counts = collections.Counter()
    by_sport = collections.defaultdict(collections.Counter)
    bb_by_comp = collections.Counter()
    active_by_sport = collections.Counter(
        str(m.get("sport", "football")).lower() for m in active_matches)
    pool_by_sport = collections.Counter(
        str(g.get("sportId")) for g in pool365.values())
    try:
        for m in active_matches:
            wid = str(m["web_match_id"])
            sp = m.get("sport", "football").lower()
            op = os.path.join(OUT_DIR, f"{wid}.json")
            old = load_existing(op)
            old_sources = old.get("sources", {}) if isinstance(old, dict) else {}
            old_sources = {k: v for k, v in old_sources.items()
                           if k in ("fotmob", "scores365")}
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
                    "scores365": get_365(wid, h, a, pool365, sp)
                                 or old_sources.get("scores365"),
                }
                fused = {"web_match_id": wid, "sport": sp, "home": h, "away": a,
                         "sources": sources}
                with open(op, "w", encoding="utf-8") as f:
                    json.dump(fused, f, ensure_ascii=False, indent=2)
                up += 1
                time.sleep(0.05)
            for name in ("fotmob", "scores365"):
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
        "active_by_sport": dict(sorted(active_by_sport.items())),
        "pool365_by_sportId": dict(sorted(pool_by_sport.items())),
        "scores365_coverage_by_sport": {
            sp: {"active": active_by_sport.get(sp, 0),
                 "scores365": by_sport.get(sp, {}).get("scores365", 0)}
            for sp in sorted(active_by_sport)},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
