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
- 31/12 toi (lane BXH, Sep xac nhan): ghi table.rows THAT tu trang
  giai FotMob (table[0].data.table.all, hoac data.tables[] khi giai
  chia nhom/Apertura-Clausura) vao sources.fotmob.table, chuan hoa
  pos/team/teamId/played/won/drawn/lost/gd/points/scoresStr. Truoc
  day table chi metadata {leagueId,url,teams,tournamentNameForUrl}
  nen consumer BXH fail-closed an het. Chi ghi khi ca hai doi cua
  tran co mat trong cung mot bang theo id va bang da co tran da
  (played>0); thieu thi giu nguyen metadata, khong bia hang/diem.
  File cu da co lineup/stats thi chi backfill rows tu trang giai
  (cache theo giai, uu tien parentLeagueId vi leagueId giai con
  tra 404), khong hut lai lineup/stats/scores365, khong doi keo.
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
    # 02/01/2027: "united"/"city" từng nằm trong stop nên Manchester
    # United khớp nhầm Manchester City (enriched Brighton sai cặp).
    # Token phân biệt (united/city/rovers/wanderers/hotspur/albion...)
    # có trong target thì bắt buộc có trong candidate (utd->united,
    # man->manchester để "Man Utd"/"Man City" vẫn khớp đúng).
    alias = {"utd": "united", "man": "manchester"}
    def tokens(name):
        return [alias.get(w, w) for w in
                re.sub(r"[^a-z0-9]+", " ", strip_accents(name)).split()]
    distinctive = {"united", "city", "rovers", "wanderers", "hotspur",
                   "albion", "athletic", "real", "county", "town"}
    tt, ct = tokens(target), tokens(cand)
    if not tt or not ct:
        return False
    # Candidate mang token phân biệt KHÁC target (Man City vs Man
    # United) thì loại; candidate tên ngắn không token phân biệt
    # (Brighton vs Brighton & Hove Albion) vẫn khớp qua token chính.
    if (distinctive & set(ct)) and not (distinctive & set(tt)) <= set(ct):
        return False
    stop = {"fc", "club", "sporting", "sc", "cf", "ac", "as", "basketball", "bc", "bk", "kk", "tigers", "lions", "dragons", "eagles", "sharks", "ducks", "bears", "wolves", "kings", "knights", "sakers", "promy", "sonicboom", "kogas", "mobis", "phoebus", "thunders", "red", "boosters", "skywalkers", "breakers", "wildcats", "taipans", "bullets", "hawks", "phoenix", "jackjumpers", "36ers", "southern", "royal", "leopards"}
    # Token chính (không phân biệt) phải khớp: Leeds United không
    # được khớp Manchester United chỉ nhờ "united".
    tw = [w for w in tt if len(w) > 2 and w not in stop
          and w not in distinctive] \
        or [w for w in tt if len(w) > 1]
    return any(w in ct for w in tw)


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
def _fotmob_table_rows(props, team_ids, want_league_id=None):
    """Rows BXH that tu trang giai FotMob, hoac None fail-closed.

    Shape that 31/12 (mau Coventry, Premier League 47): props.table
    la list block, block.data.table.all = [{name,shortName,id,played,
    wins,draws,losses,scoresStr,goalConDiff,pts,idx}]. Giai chia
    nhom thi block.data.tables[] = [{leagueId,leagueName,table:{all}}]
    (vd Liga MX Femenil: Clausura/Apertura). Chi nhan bang chua ca
    hai team id cua tran va da co tran da (played>0 o it nhat 1 dong;
    bang chua khoi tranh toan 0 thi bo, BXH chua co y nghia).
    Uu tien bang co leagueId trung table.leagueId cua tran.
    Tra (rows chuan hoa, ten giai) hoac None.
    """
    try:
        want_ids = {int(t) for t in (team_ids or []) if t is not None}
    except (TypeError, ValueError):
        return None
    if len(want_ids) < 2 or not isinstance(props, dict):
        return None
    candidates = []
    for block in props.get("table") or []:
        data = (block or {}).get("data") or {}
        tbl = data.get("table") or {}
        if isinstance(tbl, dict) and tbl.get("all"):
            candidates.append((data.get("leagueId"),
                               data.get("leagueName"), tbl["all"]))
        for group in data.get("tables") or []:
            gtbl = (group or {}).get("table") or {}
            if isinstance(gtbl, dict) and gtbl.get("all"):
                candidates.append((group.get("leagueId"),
                                   group.get("leagueName"), gtbl["all"]))
    if want_league_id is not None:
        # Co bang dung leagueId cua tran (vd Clausura) thi chi lay
        # bang do; chua khoi tranh thi fail-closed, khong lay nham
        # bang giai doan khac (Apertura) lam BXH truoc tran.
        exact = [c for c in candidates
                 if str(c[0]) == str(want_league_id)]
        if exact:
            candidates = exact
    for _lid, league_name, raw_rows in candidates:
        rows = []
        for r in raw_rows:
            if not isinstance(r, dict) or not r.get("name"):
                continue
            try:
                row = {
                    "pos": int(r["idx"]), "team": r["name"],
                    "teamId": int(r["id"]), "played": int(r["played"]),
                    "won": int(r["wins"]), "drawn": int(r["draws"]),
                    "lost": int(r["losses"]), "gd": int(r["goalConDiff"]),
                    "points": int(r["pts"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
            if r.get("scoresStr"):
                row["scoresStr"] = r["scoresStr"]
            rows.append(row)
        ids = {row["teamId"] for row in rows}
        if (len(rows) >= 2 and want_ids <= ids
                and any(row["played"] > 0 for row in rows)):
            rows.sort(key=lambda row: row["pos"])
            return rows, league_name
    return None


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

    def _league_rows(self, lid, team_ids, want_league_id=None):
        """Rows BXH tu trang giai lid (cache), thu mua hien tai truoc.
        Tra (rows, ten giai, mua) hoac None."""
        if lid is None:
            return None
        try:
            lid = int(lid)
        except (TypeError, ValueError):
            return None
        for season in ("2026/2027", "2026"):
            got = _fotmob_table_rows(self._league(lid, season), team_ids,
                                     want_league_id)
            if got:
                return got[0], got[1], season
        return None

    def _with_table_rows(self, table, team_ids, league_props=None,
                         season=None):
        """Gan rows that vao table metadata neu lay duoc; khong thi
        giu nguyen metadata (consumer an BXH fail-closed)."""
        table = dict(table or {})
        if table.get("rows"):
            return table
        want = table.get("leagueId")
        got = None
        if league_props:
            hit = _fotmob_table_rows(league_props, team_ids, want)
            if hit:
                got = (hit[0], hit[1], season)
        if not got:
            # parentLeagueId la id trang giai that; leagueId giai con
            # (vd Premiership 937650, Clausura 964745) tra 404.
            seen = set()
            for lid in (table.get("parentLeagueId"), want):
                if lid is None or str(lid) in seen:
                    continue
                seen.add(str(lid))
                got = self._league_rows(lid, team_ids, want)
                if got:
                    break
        if got:
            rows, league_name, got_season = got
            table["rows"] = rows
            table["title"] = (league_name
                              or table.get("tournamentNameForUrl"))
            if got_season:
                table["season"] = got_season
        return table

    def backfill_table(self, old_fm, home, away):
        """File cu da co FotMob nhung table chi metadata: chi them
        rows that, giu nguyen lineup/stats/h2h/events cu. Lay khong
        duoc thi tra nguyen old_fm (khong ghi de du lieu that)."""
        if self.fotmob is None or not old_fm:
            return old_fm
        table = old_fm.get("table") or {}
        if table.get("rows"):
            return old_fm
        lineup = old_fm.get("lineup") or {}
        team_ids = table.get("teams") or [
            (lineup.get("homeTeam") or {}).get("id"),
            (lineup.get("awayTeam") or {}).get("id")]
        new_table = self._with_table_rows(table, team_ids)
        if not new_table.get("rows"):
            # Duong cuoi: hut lai tran nay, chi lay table cua ban moi
            # va chi khi dung match_id cu (khong lay nham tran khac).
            fresh = self.get(home, away)
            if (fresh and (fresh.get("table") or {}).get("rows")
                    and (not old_fm.get("match_id")
                         or fresh.get("match_id") == old_fm.get("match_id"))):
                new_table = fresh["table"]
        if not new_table.get("rows"):
            return old_fm
        merged = dict(old_fm)
        merged["table"] = new_table
        return merged

    def get(self, home, away):
        if self.fotmob is None:
            return None
        try:
            df = self._search(home)
            if df is None or df.empty:
                return None
            fid = None
            found_props = None
            found_season = None
            for idx in range(min(3, len(df))):
                lid = int(df.iloc[idx]["league_id"])
                for ss in ("2026/2027", "2026"):
                    props = self._league(lid, ss)
                    fid = next((int(mt.get("id")) for mt in reversed(
                        props.get("fixtures", {}).get("allMatches", []))
                        if is_team_match(home, (mt.get("home") or {}).get("name", ""))
                        and is_team_match(away, (mt.get("away") or {}).get("name", ""))),
                        None)
                    if fid:
                        found_props, found_season = props, ss
                        break
                if fid:
                    break
            if not fid:
                return None
            raw = self.fotmob.request_match_details(fid)
            c = (raw.json() if hasattr(raw, "json") and callable(raw.json)
                 else dict(raw)).get("content", {})
            table = c.get("table", {}) or {}
            lineup = c.get("lineup", {}) or {}
            team_ids = table.get("teams") or [
                (lineup.get("homeTeam") or {}).get("id"),
                (lineup.get("awayTeam") or {}).get("id")]
            # Trang giai da nap de tim fixture co san bang BXH, tai
            # dung luon, khong ton them request khi khop.
            table = self._with_table_rows(table, team_ids, found_props,
                                          found_season)
            return {"match_id": fid, "lineup": lineup,
                    "stats": c.get("stats", {}), "h2h": c.get("h2h", {}),
                    "table": table,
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
            old_fm = old_sources.get("fotmob")
            # File cũ sai cặp (Brighton-Man City trong file Brighton-
            # Man Utd 02/01) có has_deep nên bị skip vĩnh viễn: lineup
            # ghi tên hai đội mà lệch cặp active thì bỏ old_fm, hut lai.
            if old_fm:
                _lu = old_fm.get("lineup") or {}
                _hn = ((_lu.get("homeTeam") or {}).get("name")
                       or (_lu.get("homeTeam") or {}).get("teamName"))
                _an = ((_lu.get("awayTeam") or {}).get("name")
                       or (_lu.get("awayTeam") or {}).get("teamName"))
                if _hn and _an and not (is_team_match(h, _hn)
                                        and is_team_match(a, _an)):
                    print(f"[fotmob] bo file cu sai cap {wid}: "
                          f"{_hn} vs {_an} != {h} vs {a}")
                    old_fm = None
                    old_sources = dict(old_sources, fotmob=None)
            # BXH FotMob: file da sau (has_deep) van phai backfill
            # table.rows neu chua co, keo skip vinh vien khong bao
            # gio co rows. Chi ghi lai khi them duoc rows that, giu
            # nguyen scores365 cu, khong hut lai nguon nao khac.
            backfilled = None
            if (sp in ("football", "soccer") and old_fm
                    and not (old_fm.get("table") or {}).get("rows")
                    and has_deep(old_sources)):
                merged = fm.backfill_table(old_fm, h, a)
                if (merged.get("table") or {}).get("rows"):
                    backfilled = merged
            if backfilled is not None:
                sources = {"fotmob": backfilled,
                           "scores365": old_sources.get("scores365")}
                fused = {"web_match_id": wid, "sport": sp, "home": h,
                         "away": a, "sources": sources}
                with open(op, "w", encoding="utf-8") as f:
                    json.dump(fused, f, ensure_ascii=False, indent=2)
                up += 1
            elif has_deep(old_sources):
                sources = old_sources
                sk += 1
            else:
                new_fm = fm.backfill_table(old_fm, h, a) \
                    if (old_fm and (old_fm.get("lineup")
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
            if ((sources.get("fotmob") or {}).get("table") or {}).get("rows"):
                counts["fotmob_table_rows"] += 1
                by_sport[sp]["fotmob_table_rows"] += 1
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

    # Prediction cron that (02/01/2027): active chi co date-ngay nen
    # worker cu ban 0 moc. prediction_cron hut fixtures that gan
    # kickoff/status/ti so/league, tran toi moc moi hut odds-pl +
    # match-info thanh odds_data/match_data roi worker ban
    # EARLY/LINEUP/HT -> evaluate, FINISHED -> finished (idempotent).
    # Thieu odds/league thi fail-closed bo moc, khong evaluate chay.
    try:
        import sys as _sys, time as _time
        _root = os.path.dirname(os.path.abspath(__file__))
        _sys.path.insert(0, _root)
        _sys.path.insert(0, os.path.join(_root, "prediction-engine"))
        from prediction_cron import run_prediction_cycle
        from src.worker import load_state, post_payload, save_state
        _api = os.environ.get("MUSE_PREDICTION_API", "https://museflix-backend-production.up.railway.app")
        _state_path = os.path.join(_root, "data", "prediction_worker_state.json")
        _fired = load_state(_state_path)
        _summary = run_prediction_cycle(
            active_matches, _time.time(),
            lambda p: post_payload(_api, p), fired=_fired)
        save_state(_state_path, _summary.pop("fired_state", _fired))
        print("PREDICTION_WORKER " + json.dumps(_summary, ensure_ascii=False)[:6000])
    except Exception as _err:
        print(f"[prediction-worker] loi: {type(_err).__name__}: {_err}")


if __name__ == "__main__":
    main()
