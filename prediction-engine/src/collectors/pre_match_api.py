"""Collector tiền trận: lịch, Elo, xG quá khứ, trọng tài, thời tiết + toàn bộ
thông số match-info/odds-pl, chuẩn hoá thành schema.MatchContext giữ HẾT.

Nguồn thật đã verify (capture.py EPL vòng 19 + Championship 01/01/2027):
  GET {base}/api/sports/match-info?league=&date=YYYY-MM-DD&home=&away=&kickoff=<ms>&espnEventId=
  GET {base}/api/sports/odds-pl?league=&date=&home=&away=&kickoff=<ms>[&force=1]
  base thật đang chạy: https://museflix.pages.dev (Cloudflare proxy, backend
  Railway https://stremio-vip-addon-production.up.railway.app phía sau).
  TODO: path trực tiếp trên Railway chưa verify -> không tự đoán; muốn gọi thẳng
  Railway phải truyền base_url + xác nhận path trước (fail-closed).
Snapshot file: list[{fixture, fetchedAt, info, odds, oddsMoveObserved?, mergedFrom?}]
info keys thật: homeTeam/awayTeam, standings{home,away,around,full}, form,
lastFive/lastTen, venueForm{homeHome,awayAway}, venueLastFive, teamStats{home,away}
(flat avg* + ppda; bản full-params thêm layers/xgLayers/seasonCoverage), lineup,
injuries, elo (hiện null), h2h, referee, refereeStats, weather, featured,
playerHeat/fotmobHeat (chỉ một số giải), liveStats/footballLive.
odds.markets[]: {id,name,bookmaker,provider,source,fetchedAt,ageSec,status,
unit?,values[{value,odd}]} — KHÔNG có lines[]/opening/previous trong snapshot;
alt-line = nhiều values cùng market (ladder) giữ hết; biến động lấy từ
oddsMoveObserved{market_id:{from,to,at}} nếu có, không có thì None (không bịa).
"""
from __future__ import annotations
import json, re, urllib.parse, urllib.request
from pathlib import Path
from ..schema import MatchContext, OddsLine, OddsMarket, TeamStatsLayers, MARKET_MAP

DEFAULT_BASE = "https://museflix.pages.dev"
RAILWAY_BASE = "https://stremio-vip-addon-production.up.railway.app"  # TODO path trực tiếp chưa verify
_LINE_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*$")


def load_yaml_config(path):
    """Đọc config yaml. PyYAML có sẵn trên VM (verify 01/01/2027); thiếu thì báo rõ."""
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError("thieu PyYAML: cai pyyaml hoac chuyen config sang JSON") from e
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_line(selection: str):
    m = _LINE_RE.search(selection or "")
    return float(m.group(1)) if m else None


def _movement_previous(mv_from: dict, sel: str):
    """previous_odd từ oddsMoveObserved: khớp đúng selection, hoặc cùng
    cửa khi line đã dịch (vd Tài 2.5 -> Tài 2.75)."""
    if sel in mv_from:
        return _f(mv_from[sel])
    prefix = re.sub(r"[+-]?\d+(?:\.\d+)?\s*$", "", sel).strip().lower()
    for k, v in mv_from.items():
        if re.sub(r"[+-]?\d+(?:\.\d+)?\s*$", "", str(k)).strip().lower() \
                == prefix and prefix:
            return _f(v)
    return None


def normalize_market(m: dict, movement: dict | None = None) -> OddsMarket:
    """Chuẩn hoá 1 market, giữ HẾT alt-line ladder.

    Hai dạng payload thật:
    - cũ: values[{value, odd}] (1 line chính; H2 lượt 3 nhiều market
      cùng id khác line -> mỗi market giữ nguyên, pipeline gộp devig
      theo cặp line).
    - backend local mới: values = mốc chính + lines[{line, bookmaker,
      isMain, distFromMain, overround, values[{value, odd, openingOdd,
      previousOdd, openingLine, previousLine}]}] + consensus{...}.
    Khử trùng (selection, line, bookmaker) — mốc chính xuất hiện cả
    trong values lẫn lines[isMain] không đếm hai lần.
    """
    mid = m.get("id") or ""
    group, period = MARKET_MAP.get(mid, ("UNKNOWN", "FT"))
    mv = (movement or {}).get(mid) or {}
    mv_from = mv.get("from") or {}
    lines, seen = [], {}

    def add(v, bookmaker=None, is_main=None, dist=None, overround=None):
        sel = str(v.get("value") or v.get("selection") or "")
        odd = _f(v.get("odd") if v.get("odd") is not None else v.get("price"))
        if not sel or odd is None:
            return
        line = _f(v.get("line")) if v.get("line") is not None \
            else parse_line(sel)
        bk = v.get("bookmaker") or bookmaker or m.get("bookmaker")
        key = (sel, line, bk)
        if key in seen:
            # Mốc chính ở cả values lẫn lines[isMain]: merge field thiếu
            # (opening/previous/dist/overround) thay vì vứt bản giàu hơn.
            prev = seen[key]
            for attr, val in (
                    ("opening_odd", _f(v.get("openingOdd")
                                       or v.get("opening"))),
                    ("previous_odd", _f(v.get("previousOdd")
                                        or v.get("previous"))),
                    ("dist_from_main", dist), ("overround", overround),
                    ("opening_line", _f(v.get("openingLine"))),
                    ("previous_line", _f(v.get("previousLine"))),
                    ("price_changed_at", v.get("priceChangedAt")),
                    ("price_seen_at", v.get("priceSeenAt"))):
                if getattr(prev, attr) is None and val is not None:
                    setattr(prev, attr, val)
            return
        seen[key] = OddsLine(
            selection=sel, odd=odd, line=line,
            opening_odd=_f(v.get("openingOdd") or v.get("opening")),
            previous_odd=_f(v.get("previousOdd") or v.get("previous"))
            or _movement_previous(mv_from, sel),
            bookmaker=bk, is_main=is_main,
            dist_from_main=_f(v.get("distFromMain")) if
            v.get("distFromMain") is not None else dist,
            overround=overround,
            opening_line=_f(v.get("openingLine")),
            previous_line=_f(v.get("previousLine")),
            price_changed_at=v.get("priceChangedAt"),
            price_seen_at=v.get("priceSeenAt"),
        )
        lines.append(seen[key])

    for v in m.get("values") or []:
        add(v, is_main=True, dist=0.0)
    for ln in m.get("lines") or []:
        if not isinstance(ln, dict):
            continue
        for v in ln.get("values") or []:
            add(v, bookmaker=ln.get("bookmaker"),
                is_main=ln.get("isMain"),
                dist=_f(ln.get("distFromMain")),
                overround=_f(ln.get("overround")))
    return OddsMarket(id=mid, group=group, period=period,
                      name=m.get("name") or "",
                      bookmaker=m.get("bookmaker"),
                      provider=m.get("provider"), source=m.get("source"),
                      fetched_at=m.get("fetchedAt"),
                      age_sec=m.get("ageSec"), status=m.get("status"),
                      unit=m.get("unit"), lines=lines,
                      main_line=_f(m.get("mainLine")),
                      consensus=m.get("consensus"))


def _referee_name_from(value):
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("fullName", "full_name", "name", "displayName",
                    "title"):
            if value.get(key):
                return str(value[key]).strip() or None
    return None


def extract_referee(info: dict, fixture: dict | None = None) -> dict:
    """Trọng tài chính từ mọi shape nguồn thật: ESPN Summary
    officials[0].fullName (ưu tiên role referee), FotMob/Scores365
    general.referee, supplement/general lồng nhau, refereeStats.name,
    info.referee dict/str. Trả {name, stats}; thiếu tên vẫn giữ stats
    nguồn cấp, không bịa."""
    info, fixture = info or {}, fixture or {}
    stats = info.get("refereeStats") or info.get("referee_stats") \
        or fixture.get("refereeStats")
    name = None
    queue = [info, fixture]
    seen = 0
    while queue and seen < 60 and not name:
        src = queue.pop(0); seen += 1
        if not isinstance(src, dict):
            continue
        officials = src.get("officials")
        if isinstance(officials, list) and officials:
            chosen = next((o for o in officials if isinstance(o, dict)
                           and str(o.get("role") or o.get("type")
                                   or o.get("position") or "").lower()
                           in ("referee", "main referee", "main",
                               "head referee")), officials[0])
            name = _referee_name_from(chosen)
            if name:
                break
        general = src.get("general")
        if isinstance(general, dict):
            name = _referee_name_from(general.get("referee"))
            if name:
                break
            queue.append(general)
        for key in ("refereeStats", "referee_stats", "referee",
                    "refereeName", "referee_name"):
            name = _referee_name_from(src.get(key))
            if name:
                break
        if name:
            break
        for key in ("supplement", "info", "fixture", "data",
                    "match_data"):
            if isinstance(src.get(key), dict):
                queue.append(src[key])
    return {"name": name, "stats": stats if isinstance(stats, dict) else None}


def _team_ctx(info: dict, side: str) -> dict:
    ts = (info.get("teamStats") or {}).get(side) or {}
    venue_key = "homeHome" if side == "home" else "awayAway"
    return {
        "name": info.get(f"{side}Name"),
        "team": info.get(f"{side}Team") or {},
        "standing": (info.get("standings") or {}).get(side),
        "form": (info.get("form") or {}).get(side) or [],
        "last_five": (info.get("lastFive") or {}).get(side) or [],
        "last_ten": (info.get("lastTen") or {}).get(side) or [],
        "venue_form": (info.get("venueForm") or {}).get(venue_key) or [],
        "venue_last_five": (info.get("venueLastFive") or {}).get(venue_key) or [],
        "stats": TeamStatsLayers(flat=ts, layers=ts.get("layers"),
                                 xg_layers=ts.get("xgLayers"),
                                 season_coverage=ts.get("seasonCoverage"),
                                 source=ts.get("source")),
        "featured": (info.get("featured") or {}).get(side) or [],
        "manager": (info.get("managers") or {}).get(side),
    }


def _inventory(ctx: MatchContext) -> dict:
    used, missing = [], []
    def chk(name, ok):
        (used if ok else missing).append(name)
    for side in ("home", "away"):
        t, st = ctx.teams[side], ctx.teams[side]["stats"]
        chk(f"{side}.standing", bool(t["standing"]))
        chk(f"{side}.form_last10", bool(t["last_ten"]))
        chk(f"{side}.venue_form", bool(t["venue_last_five"]))
        chk(f"{side}.team_stats_flat", bool(st.flat))
        chk(f"{side}.layers_season_venue_recent", bool(st.layers))
        # xG that: xgLayers {n,sum,avg} co avg so, hoac flat avgXg*.
        # {n:0,avg:null} / estimated tu SOT khong tinh la xG that.
        def _xg_real(v):
            if isinstance(v, dict):
                return _f(v.get("avg")) is not None
            return _f(v) is not None
        _xl = st.xg_layers or {}
        _season = _xl.get("season") if isinstance(
            _xl.get("season"), dict) else {}
        chk(f"{side}.xg_layers", bool(
            _xg_real(_xl.get("recent5For"))
            or _xg_real(_xl.get("recent5Against"))
            or _xg_real(_season.get("for"))
            or _xg_real(_season.get("against"))
            or _f(st.flat.get("avgXg")) is not None
            or _f(st.flat.get("avgXgAgainst")) is not None))
        chk(f"{side}.ppda", st.flat.get("ppda") is not None)
        chk(f"{side}.featured", bool(t["featured"]))
        lu = (ctx.lineup.get(side) or {})
        chk(f"{side}.start_xi_named", bool(lu.get("start_xi")))
        chk(f"{side}.bench_named", bool(lu.get("bench")))
        chk(f"{side}.injuries_named", ctx.injuries.get(side) is not None and
            (ctx.raw_info.get("injuriesMeta") or {}).get("available") is True)
    chk("h2h", bool(ctx.h2h))
    chk("referee_name", bool(ctx.referee.get("name")))
    chk("referee_stats", bool(ctx.referee.get("stats")))
    chk("weather", bool(ctx.weather))
    chk("elo", bool(ctx.elo))
    chk("player_fouls_heat", bool(ctx.player_heat))
    chk("odds_markets", bool(ctx.markets()))
    groups = {(m.group, m.period) for m in ctx.markets()}
    for g in ("1X2", "HDC", "OU", "BTTS", "Corner", "Card", "DC"):
        for p in ("FT", "H1", "H2"):
            chk(f"market.{g}.{p}", (g, p) in groups)
    chk("odds_movement", bool(ctx.odds_movement))
    chk("odds_freshness", ctx.odds.get("fetched_at") is not None)
    return {"used": used, "missing": missing}


def normalize_item(item: dict, state: str = "EARLY") -> MatchContext:
    """1 phần tử snapshot {fixture,info,odds,...} -> MatchContext giữ hết raw."""
    fx, info, odds = item.get("fixture") or {}, item.get("info") or {}, item.get("odds") or {}
    movement = item.get("oddsMoveObserved") or {}
    home = (fx.get("home") or {}).get("name") or info.get("homeName") or ""
    away = (fx.get("away") or {}).get("name") or info.get("awayName") or ""
    from .lineup_api import normalize_lineup  # tránh vòng import lúc load module
    ctx = MatchContext(
        fixture_id=str(fx.get("id") or ""), home=home, away=away,
        league=info.get("league"), league_name=info.get("leagueName"),
        kickoff_ms=fx.get("kickoffMs"), kickoff_iso=fx.get("date"),
        venue=info.get("venue"), state=state,
        score={"home": info.get("homeScore", fx.get("homeScore")),
               "away": info.get("awayScore", fx.get("awayScore")),
               "clock": info.get("clock") or fx.get("clock"),
               "period": info.get("period"), "status": info.get("status") or fx.get("status"),
               "phase": info.get("phase") or fx.get("phase")},
        fetched_at=item.get("fetchedAt") or info.get("fetchedAt"),
        teams={"home": _team_ctx(info, "home"), "away": _team_ctx(info, "away")},
        h2h=info.get("h2h") or [],
        referee=extract_referee(info, fx),
        weather=info.get("weather"), elo=info.get("elo"),
        lineup=normalize_lineup(info),
        injuries=info.get("injuries") or {"home": [], "away": []},
        player_heat=info.get("playerHeat") or info.get("fotmobHeat"),
        live={"stats": info.get("liveStats"), "football_live": info.get("footballLive"),
              "h1_facts": item.get("h1Facts")},  # lượt 3: tỉ số/stats/góc/thẻ H1 thật
        odds={"available": bool(odds.get("available")), "bookmaker": odds.get("bookmaker"),
              "source": odds.get("source"), "source_name": odds.get("sourceName"),
              "event_id": odds.get("eventId"), "fetched_at": odds.get("fetchedAt"),
              "age_sec": odds.get("ageSec"), "status": odds.get("oddsStatus"),
              "stale_reason": odds.get("staleReason"), "phase": odds.get("phase"),
              "cached": odds.get("cached"),
              "markets": [normalize_market(m, movement) for m in (odds.get("markets") or [])]},
        odds_movement=movement,
        raw_fixture=fx, raw_info=info, raw_odds=odds,
    )
    ctx.inventory = _inventory(ctx)
    return ctx


def load_snapshot(path, state: str = "EARLY") -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("fixtures") or data.get("matches") or [data]
    return [normalize_item(x, state=state) for x in data]


def _get_json(url: str, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "muse-prediction-engine/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_match_info(league, date, home, away, kickoff_ms, espn_event_id=None,
                     base_url=DEFAULT_BASE, timeout=60.0) -> dict:
    q = {"league": league, "date": date, "home": home, "away": away, "kickoff": kickoff_ms}
    if espn_event_id:
        q["espnEventId"] = str(espn_event_id).split(":")[-1]
    return _get_json(base_url.rstrip("/") + "/api/sports/match-info?" + urllib.parse.urlencode(q), timeout)


def fetch_odds(league, date, home, away, kickoff_ms, force=False,
               base_url=DEFAULT_BASE, timeout=60.0) -> dict:
    q = {"league": league, "date": date, "home": home, "away": away, "kickoff": kickoff_ms}
    url = base_url.rstrip("/") + "/api/sports/odds-pl?" + urllib.parse.urlencode(q)
    if force:
        url += "&force=1"
    return _get_json(url, timeout)


def fetch_context(fixture: dict, league: str, state: str = "EARLY",
                  base_url=DEFAULT_BASE, force_odds=False) -> MatchContext:
    """fixture dạng snapshot: {id,date,kickoffMs,home{name},away{name}}.
    Lỗi mạng/available=False: vẫn trả ctx với inventory missing rõ ràng (fail-closed)."""
    home, away = fixture["home"]["name"], fixture["away"]["name"]
    date = (fixture.get("date") or "")[:10]
    try:
        info = fetch_match_info(league, date, home, away, fixture.get("kickoffMs"),
                                fixture.get("id"), base_url)
    except Exception as e:  # noqa: BLE001 - ghi missing, không bịa
        info = {"available": False, "error": f"match-info fetch failed: {e}"}
    try:
        odds = fetch_odds(league, date, home, away, fixture.get("kickoffMs"),
                          force=force_odds, base_url=base_url)
    except Exception as e:  # noqa: BLE001
        odds = {"available": False, "error": f"odds-pl fetch failed: {e}", "markets": []}
    return normalize_item({"fixture": fixture, "info": info, "odds": odds}, state=state)
