"""Vòng cron prediction thật: active_matches -> kickoff/status/odds/match_data
-> worker bắn evaluate/finished.

Lỗi gốc 02/01/2027: active_matches.json chỉ có 5 trường/trận, date chỉ là
ngày, worker hiểu thành nửa đêm UTC nên bắn 0 mốc; enricher cũng không nạp
odds_data/match_data nên có bắn cũng là pick rác prior giải.

Module này (chạy cuối tri_source_enricher.py trong Actions */30):
1. Hút fixtures thật từ backend Node (/api/sports/fixtures, -1..+3 ngày UTC)
   để gắn kickoff ISO có giờ + status/phase/clock + tỉ số + league vào
   active theo web_match_id, trận s365_/mfx_ khớp tên+ngày thì nhận ID
   ESPN chuẩn của web (khử trùng Brighton espn/s365).
2. Chỉ trận bóng đá tới mốc (EARLY T-6h / LINEUP T-40m / HT / FINISHED)
   mới hút odds (/api/sports/odds-pl, PropLine/SBOBET qua backend Node,
   không cần key trong Actions) + match-info (season/recent/venue gf-ga,
   teamStats góc/thẻ/xG, refereeStats, weather, elo, lineup predicted/official).
   Thiếu league/odds thật -> fail-closed bỏ mốc đó, ghi lý do, KHÔNG
   evaluate chay odds rỗng.
3. FINISHED bắn theo status FT + tỉ số thật, không cần odds.
4. Mỗi trận mỗi vòng chỉ bắn mốc cao nhất (HT > LINEUP > EARLY) để state
   không bền qua Actions run không gây evaluate trùng hai pha cùng lúc;
   EARLY lặp mỗi vòng 30 phút trong cửa T-6h là refresh giá có chủ đích.

Stdlib only. Env: MUSEFLIX_RAILWAY_BASE (Node), MUSE_PREDICTION_API
(prediction-engine), PREDICTION_EVAL_CAP / PREDICTION_FINISHED_CAP.
"""
import json
import os
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "prediction-engine"))
from src.match_status import (  # noqa: E402
    NO_PREDICTION_STATUSES, classify_live, label_vi, status_from_match)
from src.worker import due_triggers, parse_kickoff, run_once  # noqa: E402

NODE_BASE = os.environ.get(
    "MUSEFLIX_RAILWAY_BASE",
    "https://stremio-vip-addon-production.up.railway.app").rstrip("/")
EVAL_CAP = int(os.environ.get("PREDICTION_EVAL_CAP", "60"))
FINISHED_CAP = int(os.environ.get("PREDICTION_FINISHED_CAP", "120"))

# odds-pl market id -> (market_group, sub_type, period) của engine.
MARKET_MAP = {
    "1x2": ("1X2", "1X2", "FT"),
    "asian-handicap": ("HDC", "HDC", "FT"),
    "over-under": ("OU", "OU", "FT"),
    "both-teams-to-score": ("BTTS", "BTTS", "FT"),
    "total-corners": ("CORNERS", "CORNERS_OU", "FT"),
    "corners-spread": ("CORNERS", "CORNERS_HDC", "FT"),
    "total-cards": ("CARDS", "CARDS_OU", "FT"),
    "1x2-first-half": ("1X2", "1X2", "H1"),
    "asian-handicap-first-half": ("HDC", "HDC", "H1"),
    "over-under-first-half": ("OU", "OU", "H1"),
    "both-teams-to-score-first-half": ("BTTS", "BTTS", "H1"),
    "corners-first-half": ("CORNERS", "CORNERS_OU", "H1"),
    "corners-spread-first-half": ("CORNERS", "CORNERS_HDC", "H1"),
    "cards-first-half": ("CARDS", "CARDS_OU", "H1"),
    "1x2-second-half": ("1X2", "1X2", "H2"),
    "asian-handicap-second-half": ("HDC", "HDC", "H2"),
    "over-under-second-half": ("OU", "OU", "H2"),
    "both-teams-to-score-second-half": ("BTTS", "BTTS", "H2"),
    "corners-second-half": ("CORNERS", "CORNERS_OU", "H2"),
    "corners-spread-second-half": ("CORNERS", "CORNERS_HDC", "H2"),
    "cards-second-half": ("CARDS", "CARDS_OU", "H2"),
    "double-chance": ("DC", "DC", "FT"),
    "double-chance-first-half": ("DC", "DC", "H1"),
    "double-chance-second-half": ("DC", "DC", "H2"),
    # Alias id một số nguồn odds dùng; chỉ kích hoạt khi payload thật có.
    "total-corners-first-half": ("CORNERS", "CORNERS_OU", "H1"),
    "total-corners-second-half": ("CORNERS", "CORNERS_OU", "H2"),
    "total-cards-first-half": ("CARDS", "CARDS_OU", "H1"),
    "total-cards-second-half": ("CARDS", "CARDS_OU", "H2"),
    "corners-total": ("CORNERS", "CORNERS_OU", "FT"),
    "cards-total": ("CARDS", "CARDS_OU", "FT"),
    # odds-lane 02/01: chap the tung bi roi o cron du backend co
    "cards-spread": ("CARDS", "CARDS_HDC", "FT"),
    "cards-spread-first-half": ("CARDS", "CARDS_HDC", "H1"),
    "cards-spread-second-half": ("CARDS", "CARDS_HDC", "H2"),
}

_ALIASES = {
    "brighton hove albion": "brighton", "brighton and hove albion": "brighton",
    "manchester united": "manchester united", "man utd": "manchester united",
    "man united": "manchester united", "manchester city": "manchester city",
    "man city": "manchester city", "tottenham hotspur": "tottenham",
    "wolverhampton wanderers": "wolverhampton", "wolves": "wolverhampton",
    "nottingham forest": "nottingham forest", "nottm forest": "nottingham forest",
    "afc bournemouth": "bournemouth", "newcastle united": "newcastle",
    "west ham united": "west ham", "leeds united": "leeds",
}


def norm_name(name):
    text = unicodedata.normalize("NFKD", str(name or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    text = re.sub(r"\b(fc|afc|cf|sc|club|the)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return _ALIASES.get(text, text)


def _slug(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")[:40]


def fixture_web_id(ev):
    raw = str(ev.get("id") or "")
    m = re.match(r"^(espn|af):(.+)$", raw)
    if not m:
        return None
    league = _slug(ev.get("league")) or _slug(ev.get("sport")) or "match"
    tail = _slug(m.group(2))
    return f"{m.group(1)}_{league}_{tail}"[:128] if tail else None


def _name_of(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return str(value.get("name") or value.get("displayName")
                   or value.get("shortName") or "").strip()
    return ""


def _minute_of(clock, phase):
    text = str(clock or "")
    m = re.search(r"(\d{1,3})", text)
    if m:
        return int(m.group(1))
    return 45 if str(phase or "").lower() in ("ht", "halftime", "half_time") else 0


def merge_fixtures(active, events):
    """Gắn kickoff/status/scores/league thật từ fixtures vào active.

    Khớp theo web_match_id trước; còn lại khớp (sport bóng đá, tên chuẩn
    hóa hai đội, ngày UTC kickoff) và nhận web_match_id ESPN/AF làm chuẩn
    (alias cũ giữ trong alias_ids để worker khử trùng). Không khớp thì
    giữ nguyên trận (worker fail-closed nếu thiếu kickoff giờ).
    """
    by_id, by_pair = {}, {}
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        wid = fixture_web_id(ev)
        kick = ev.get("kickoffMs")
        kick_ts = kick / 1000.0 if isinstance(kick, (int, float)) \
            else parse_kickoff(ev.get("date"))
        if kick_ts is None:
            continue
        home, away = _name_of(ev.get("home")), _name_of(ev.get("away"))
        if not home or not away:
            continue
        day = datetime.fromtimestamp(kick_ts, timezone.utc).strftime("%Y-%m-%d")
        # Canonical dùng chung: full+canceled -> CANCELLED,
        # in+halftime -> HT, scheduled+delayed -> DELAYED...
        canonical = status_from_match(ev) or "SCHEDULED"
        live = classify_live(canonical, kick_ts,
                             datetime.now(timezone.utc).timestamp(),
                             sources=1)
        info = {
            "web_match_id": wid, "home": home, "away": away,
            "kickoff": datetime.fromtimestamp(kick_ts, timezone.utc).isoformat(),
            "kickoff_ts": kick_ts, "date": day,
            "league": ev.get("league") or "",
            "status": ev.get("status") or "", "phase": ev.get("phase") or "",
            "statusDetail": ev.get("statusDetail") or "",
            "canonical_status": canonical,
            "status_label": label_vi(canonical),
            "is_live": live["is_live"],
            "live_provisional": live["provisional"],
            "live_delayed": live["delayed"],
            "period": ev.get("period"),
            "clock": ev.get("clock") or "",
            "minute": _minute_of(ev.get("clock"), ev.get("phase")),
            "home_score": ev.get("homeScore"), "away_score": ev.get("awayScore"),
        }
        if wid:
            by_id[wid] = info
        by_pair.setdefault((norm_name(home), norm_name(away), day), info)
    out, matched = [], 0
    for row in active or []:
        if not isinstance(row, dict):
            continue
        m = dict(row)
        info = by_id.get(str(m.get("web_match_id") or ""))
        if info is None and str(m.get("sport", "")).lower() in ("football", "soccer"):
            day = str(m.get("date") or "")[:10]
            info = by_pair.get((norm_name(m.get("home")),
                                norm_name(m.get("away")), day))
            if info is None and day:
                # date active có thể lệch 1 ngày UTC/VN quanh nửa đêm.
                for delta in (-1, 1):
                    try:
                        alt = (datetime.strptime(day, "%Y-%m-%d")
                               + timedelta(days=delta)).strftime("%Y-%m-%d")
                    except ValueError:
                        continue
                    info = by_pair.get((norm_name(m.get("home")),
                                        norm_name(m.get("away")), alt))
                    if info:
                        break
        if info:
            matched += 1
            old_id = str(m.get("web_match_id") or "")
            if info["web_match_id"] and info["web_match_id"] != old_id:
                m["alias_ids"] = [old_id] if old_id else []
                m["web_match_id"] = info["web_match_id"]
            for key in ("kickoff", "league", "status", "phase",
                        "statusDetail", "canonical_status",
                        "status_label", "is_live", "live_provisional",
                        "live_delayed", "period", "clock",
                        "minute", "home_score", "away_score"):
                if info.get(key) not in (None, ""):
                    m[key] = info[key]
            m["home"] = m.get("home") or info["home"]
            m["away"] = m.get("away") or info["away"]
        out.append(m)
    return out, matched


def _side_of(value, home, away, group=None):
    text = str(value or "").strip()
    low = norm_name(text)
    if group == "DC":
        compact = re.sub(r"[^12x]", "", text.lower())
        if compact in ("1x", "x1"):
            return "HOME_DRAW"
        if compact in ("x2", "2x"):
            return "DRAW_AWAY"
        if compact == "12":
            return "HOME_AWAY"
        # "Arsenal hoặc Hòa" / "Arsenal/Hòa" / "Draw/Everton"
        parts = [norm_name(x) for x in re.split(
            r"\s*(?:/|\bor\b|\bhoặc\b|\bhoac\b|\band\b)\s*", text, flags=re.I)
            if x.strip()]
        has_home = any(pp == norm_name(home) or
                       norm_name(home).startswith(pp + " ") or
                       pp.startswith(norm_name(home) + " ")
                       for pp in parts if pp)
        has_away = any(pp == norm_name(away) or
                       norm_name(away).startswith(pp + " ") or
                       pp.startswith(norm_name(away) + " ")
                       for pp in parts if pp)
        has_draw = any(pp in ("hoa", "draw", "x") for pp in parts)
        if has_home and has_draw and not has_away:
            return "HOME_DRAW"
        if has_away and has_draw and not has_home:
            return "DRAW_AWAY"
        if has_home and has_away and not has_draw:
            return "HOME_AWAY"
        return None
    if low.startswith("tai") or low == "over":
        return "OVER"
    if low.startswith("xiu") or low == "under":
        return "UNDER"
    if low in ("co", "yes"):
        return "YES"
    if low in ("khong", "no"):
        return "NO"
    if low in ("hoa", "draw", "x"):
        return "DRAW"
    name_part = norm_name(re.sub(r"[+-]?\d+(?:\.\d+)?\s*$", "", text))
    for side, team in (("HOME", home), ("AWAY", away)):
        tn = norm_name(team)
        if tn and (name_part == tn or tn.startswith(name_part + " ")
                   or name_part.startswith(tn + " ")):
            return side
    return None


def _line_of(value, main_line):
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(value or "").strip())
    if m:
        return float(m.group(1))
    return float(main_line) if isinstance(main_line, (int, float)) else 0.0


def odds_to_feed(markets, home, away):
    """markets odds-pl -> odds_data engine, KHÔNG cắt 12/24 cửa.

    Giữ mọi market 1X2/HDC/OU/BTTS/DC/góc/thẻ H1/FT/H2, mọi alt-line
    trong lines[] và mọi bookmaker thật payload cấp; chỉ khử trùng
    tuyệt đối cùng group/subtype/period/side/line/bookmaker/odd.
    Alias field value/selection/name và odd/odds/price đều nhận.
    """
    feed, seen = [], {}

    def groups_of(market):
        # (bookmaker, values, main_line, is_main, dist, overround)
        groups = [(market.get("bookmaker") or market.get("book") or "",
                   market.get("values") or market.get("selections") or [],
                   market.get("mainLine") if market.get("mainLine") is not None
                   else market.get("line"), True, 0.0, market.get("overround"))]
        for line in market.get("lines") or []:
            if isinstance(line, dict):
                groups.append((
                    line.get("bookmaker") or line.get("book")
                    or market.get("bookmaker") or "",
                    line.get("values") or line.get("selections") or [],
                    line.get("line") if line.get("line") is not None
                    else line.get("mainLine"),
                    line.get("isMain"), line.get("distFromMain"),
                    line.get("overround")))
        for book in market.get("bookmakers") or []:
            if not isinstance(book, dict):
                continue
            bname = book.get("bookmaker") or book.get("name") or ""
            groups.append((bname, book.get("values")
                           or book.get("selections") or [],
                           book.get("mainLine") if book.get("mainLine")
                           is not None else book.get("line"),
                           True, 0.0, book.get("overround")))
            for line in book.get("lines") or []:
                if isinstance(line, dict):
                    groups.append((line.get("bookmaker") or bname,
                                   line.get("values")
                                   or line.get("selections") or [],
                                   line.get("line"), line.get("isMain"),
                                   line.get("distFromMain"),
                                   line.get("overround")))
        return groups

    for market in markets or []:
        if not isinstance(market, dict):
            continue
        mid = str(market.get("id") or market.get("market_id")
                  or market.get("marketId") or market.get("type")
                  or "").strip().lower()
        mapped = MARKET_MAP.get(mid)
        if not mapped:
            continue
        group, sub_type, period = mapped
        consensus = market.get("consensus") or {}
        for bookmaker, values, main_line, is_main, dist, overround in groups_of(market):
            parsed = []
            for v in values or []:
                if not isinstance(v, dict):
                    continue
                raw_odd = next((v[k] for k in ("odd", "odds", "price")
                                if v.get(k) is not None), None)
                try:
                    odd = float(raw_odd)
                except (TypeError, ValueError):
                    continue
                label = next((v[k] for k in (
                    "value", "selection", "selection_name", "name")
                    if v.get(k) not in (None, "")), "")
                side = _side_of(label, home, away, group)
                if odd <= 1.01 or not side:
                    continue
                line = v.get("line") if isinstance(
                    v.get("line"), (int, float)) else _line_of(
                        label, main_line)
                def _f(*keys):
                    for k in keys:
                        try:
                            x = float(v.get(k))
                        except (TypeError, ValueError):
                            continue
                        return x if x > 1.01 else None
                    return None
                parsed.append({
                    "value": str(label), "side": side, "line": float(line),
                    "odd": odd,
                    "opening_odds": _f("openingOdd", "opening_odd"),
                    "previous_odd": _f("previousOdd", "previous_odd"),
                    "price_changed_at": v.get("priceChangedAt"),
                    "price_seen_at": v.get("priceSeenAt")})
            for it in parsed:
                key = (group, sub_type, period, it["side"], it["line"],
                       str(bookmaker))
                if key in seen:
                    # Moc chinh o ca values lan lines[isMain]: merge field
                    # giau hon vao ban da giu thay vi vut (odds-lane).
                    prev = seen[key]
                    for field, val in (
                            ("opening_odds", it["opening_odds"]),
                            ("previous_odd", it["previous_odd"]),
                            ("dist_from_main", dist),
                            ("overround", overround),
                            ("price_changed_at", it["price_changed_at"])):
                        if prev.get(field) is None and val is not None:
                            prev[field] = val
                    continue
                value = it["value"]
                selection = value if not bookmaker or str(bookmaker) in value \
                    else f"{value} ({bookmaker})"
                item = {
                    "market_group": group, "sub_type": sub_type,
                    "period": period, "side": it["side"], "line": it["line"],
                    "selection_name": selection, "odds": it["odd"],
                    "bookmaker": bookmaker or None,
                    "provider": market.get("provider"),
                    "source": market.get("source"),
                    "opening_odds": it["opening_odds"],
                    "previous_odd": it["previous_odd"],
                    "is_main_line": is_main,
                    "dist_from_main": dist,
                    "overround": overround,
                    "consensus_books": consensus.get("booksAvailable"),
                    "price_changed_at": it["price_changed_at"],
                    "price_seen_at": it["price_seen_at"],
                    "fetched_at": market.get("fetchedAt"),
                    "opposite_odds": [o["odd"] for o in parsed
                                      if o["side"] != it["side"] and abs(
                                          abs(o["line"]) - abs(it["line"])) < 1e-9],
                }
                seen[key] = item
                feed.append(item)
    return feed


def _avg(rows, key):
    vals = [float(r[key]) for r in rows or []
            if isinstance(r, dict) and isinstance(r.get(key), (int, float))]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def _team_data(info, side, name):
    standings = (info.get("standings") or {}).get(side) or {}
    team = {"name": name}
    # Wiring xG/Elo production (02/01/2027): truyền rank/points BXH +
    # form để adapter/run_match seed Elo động (team_ratings); trước
    # đây chỉ gf/ga mùa nên production luôn missing elo.
    standing = {k: standings[k] for k in (
        "rank", "points", "played", "goalsFor", "goalsAgainst",
        "goalDiff", "gd", "group")
        if isinstance(standings.get(k), (int, float, str))
        and standings.get(k) not in (None, "")}
    if standing:
        team["standing"] = standing
        if isinstance(standings.get("rank"), (int, float)):
            team["rank"] = int(standings["rank"])
    form = (info.get("form") or {}).get(side)
    if isinstance(form, list) and form:
        team["form"] = [str(x) for x in form]
    played = standings.get("played")
    if isinstance(played, (int, float)) and played > 0:
        season = {"n": int(played)}
        if isinstance(standings.get("goalsFor"), (int, float)):
            season["gf"] = standings["goalsFor"] / played
        if isinstance(standings.get("goalsAgainst"), (int, float)):
            season["ga"] = standings["goalsAgainst"] / played
        team["season"] = season
    recent_rows = (info.get("lastFive") or {}).get(side) or []
    gf, n = _avg(recent_rows, "gf")
    ga, _ = _avg(recent_rows, "ga")
    if n:
        team["recent"] = {"gf": gf, "ga": ga, "n": n}
    venue_key = "homeHome" if side == "home" else "awayAway"
    venue_rows = (info.get("venueLastFive") or {}).get(venue_key) or []
    gf, n = _avg(venue_rows, "gf")
    ga, _ = _avg(venue_rows, "ga")
    if n:
        team["venue"] = {"gf": gf, "ga": ga, "n": n}
    # match-info live hay trả teamStats={home:null,away:null} (mất
    # supplement T-15): stats rỗng ở đây là bình thường, DataBooster
    # trong worker/pipeline lấp layers góc từ persisted/Supabase/
    # seed team_corners.json, không để missing home/away.corners.
    stats = (info.get("teamStats") or {}).get(side) or {}
    if stats:
        recent = team.setdefault("recent", {})
        if isinstance(stats.get("avgCorners"), (int, float)) and stats["avgCorners"] > 0:
            recent["cf"] = stats["avgCorners"]
            # n của góc là cornerMatches, không mượn n lastFive (5)
            # làm payload phơi recent={n:5,cf} sai cửa sổ.
            if isinstance(stats.get("cornerMatches"), (int, float)):
                recent["corner_n"] = int(stats["cornerMatches"])
        # Flat avgCornersAgainst đi kèm avgCorners: trước đây chỉ lấy
        # cf nên layer dở và bị báo missing corners dù nguồn có ca.
        if isinstance(stats.get("avgCornersAgainst"), (int, float)) \
                and stats["avgCornersAgainst"] >= 0:
            recent["ca"] = stats["avgCornersAgainst"]
            if isinstance(stats.get("cornerAgainstMatches"),
                          (int, float)):
                recent.setdefault(
                    "corner_n",
                    int(stats["cornerAgainstMatches"]))
        if isinstance(stats.get("avgFouls"), (int, float)) and stats["avgFouls"] > 0:
            recent["ff"] = stats["avgFouls"]
        if isinstance(stats.get("avgXg"), (int, float)) and stats["avgXg"] > 0:
            recent["xgf"] = stats["avgXg"]
        if isinstance(stats.get("avgXgAgainst"), (int, float)) and stats["avgXgAgainst"] > 0:
            recent["xga"] = stats["avgXgAgainst"]
        # Nguồn thật Brighton không có avgXg, chỉ avgOnTarget (+
        # bigChances khi backend cấp): truyền nguyên để adapter
        # estimated xG/xGA gắn cờ estimated, không missing xg oan.
        for key in ("avgOnTarget", "avgBigChances", "bigChances",
                    "avgOnTargetAgainst", "avgBigChancesAgainst",
                    "bigChancesAgainst", "avgShots"):
            if isinstance(stats.get(key), (int, float)) \
                    and not isinstance(stats.get(key), bool) \
                    and stats[key] >= 0:
                team[key] = stats[key]
        if isinstance(stats.get("avgPossession"), (int, float)) and stats["avgPossession"] > 0:
            team["possession"] = stats["avgPossession"]
        if isinstance(stats.get("ppda"), (int, float)) and stats["ppda"] > 0:
            team["ppda"] = stats["ppda"]
    # Góc for/against đủ mùa/sân/recent10/recent5 từ teamStats.layers
    # (ESPN summary local; FotMob/365 supplement cùng shape). Trước đây
    # chỉ lấy avgCorners vào recent.cf, bỏ ca/season/venue nên Arsenal
    # bị báo thiếu góc dù snapshot có đủ. recent của engine = recent10
    # (mẫu ổn định), recent5 giữ riêng để truy vết/data_quality.
    if stats:
        layers = stats.get("layers") if isinstance(
            stats.get("layers"), dict) else {}

        def _layer_avg(layer, metric):
            src = (layer or {}).get(metric) if isinstance(layer, dict) else None
            if isinstance(src, dict):
                val = src.get("avg")
            else:
                val = src
            return float(val) if isinstance(val, (int, float)) \
                and not isinstance(val, bool) else None

        corner_layers = {}
        venue_layer = "seasonHome" if side == "home" else "seasonAway"
        for dst, src_name in (("season", "season"), ("venue", venue_layer),
                              ("recent", "recent10"),
                              ("recent5", "recent5"),
                              ("recent10", "recent10")):
            layer = layers.get(src_name) or {}
            cf = _layer_avg(layer, "cornersFor")
            ca = _layer_avg(layer, "cornersAgainst")
            if cf is None and ca is None:
                continue
            entry = {}
            if isinstance(layer.get("n"), (int, float)):
                entry["n"] = int(layer["n"])
            if cf is not None:
                entry["cf"] = cf
            if ca is not None:
                entry["ca"] = ca
            corner_layers[dst] = entry
            if dst in ("season", "venue", "recent"):
                target = team.setdefault(dst, {})
                if cf is not None:
                    target["cf"] = cf
                if ca is not None:
                    target["ca"] = ca
                if entry.get("n"):
                    target["corner_n"] = entry["n"]
                    if dst == "recent":
                        target["n"] = entry["n"]
            elif dst == "recent5":
                team["recent5"] = dict(entry)
        # Flat fallback khi layers vắng: avgCornersAgainst + venue splits.
        recent = team.setdefault("recent", {})
        if recent.get("ca") is None and isinstance(
                stats.get("avgCornersAgainst"), (int, float)):
            recent["ca"] = stats["avgCornersAgainst"]
            corner_layers.setdefault("recent", {})["ca"] = recent["ca"]
        venue = team.setdefault("venue", {})
        flat_cf = stats.get("avgCornersHome" if side == "home"
                            else "avgCornersAway")
        flat_ca = stats.get("avgCornersAgainstHome" if side == "home"
                            else "avgCornersAgainstAway")
        if venue.get("cf") is None and isinstance(flat_cf, (int, float)):
            venue["cf"] = flat_cf
        if venue.get("ca") is None and isinstance(flat_ca, (int, float)):
            venue["ca"] = flat_ca
        if corner_layers:
            team["corner_layers"] = corner_layers
            team["corner_source"] = stats.get("source") or "teamStats.layers"
        for key in ("avgCrosses", "crosses", "avgShotsBlocked",
                    "shotsBlocked", "avgBlockedShots"):
            if isinstance(stats.get(key), (int, float)) \
                    and not isinstance(stats.get(key), bool):
                team[key] = stats[key]
    elo = info.get("elo") or {}
    if isinstance(elo, dict) and isinstance(elo.get(side), (int, float)):
        team["elo"] = elo[side]
    return team


def match_data_from_info(info, match):
    """match-info backend Node -> match_data adapter. Chỉ số thật có mặt;
    lineup predicted KHÔNG thành has_lineup (chỉ official predicted=false
    + đủ 11+11 startXI)."""
    info = info or {}
    home, away = match.get("home") or "", match.get("away") or ""
    data = {
        "home": _team_data(info, "home", home),
        "away": _team_data(info, "away", away),
        # Slug giải thật (eng.1) cho bucket Elo + lọc đa giải; thiếu
        # slug thì adapter chỉ còn tên giải, cúp dễ seed nhầm bucket.
        "league": match.get("league") or info.get("leagueSlug") or "",
        "league_slug": match.get("league") or info.get("leagueSlug") or "",
        "league_name": info.get("leagueName") or match.get("league") or "",
        "kickoff": match.get("kickoff"),
        "status": match.get("status") or info.get("status") or "NS",
        "canonical_status": match.get("canonical_status") or "",
        "status_label": match.get("status_label") or "",
        "phase": match.get("phase") or info.get("phase") or "",
        "statusDetail": match.get("statusDetail") or "",
        "period": match.get("period"),
        "minute": match.get("minute") or 0,
        "weather": info.get("weather") or {},
    }
    if match.get("home_score") not in (None, ""):
        try:
            data["home_score"] = int(float(match["home_score"]))
        except (TypeError, ValueError):
            pass
    if match.get("away_score") not in (None, ""):
        try:
            data["away_score"] = int(float(match["away_score"]))
        except (TypeError, ValueError):
            pass
    # Trọng tài: giữ TÊN kể cả khi refereeStats thiếu cardsPerMatch
    # (Brentford-Palace 02/01/2027 mất tên ở đây nên web báo thiếu
    # trọng tài). Bóc ESPN officials[0].fullName, FotMob/365
    # general.referee, supplement lồng nhau; DataBooster ở worker/API
    # tra stats từ referees.json + Supabase referee_stats trước Cards.
    try:
        from src.collectors.data_booster import DataBooster
        ref_name = DataBooster.extract_referee_name(info, match)
    except Exception:
        ref_name = None
    ref = info.get("refereeStats") or info.get("referee_stats") or {}
    if not isinstance(ref, dict):
        ref = {}
    referee = {"name": ref_name or ref.get("name") or ""}
    avg_cards = next((ref[k] for k in (
        "cardsPerMatch", "avgCardPoints", "avgCards", "avg_cards")
        if isinstance(ref.get(k), (int, float))
        and not isinstance(ref.get(k), bool)), None)
    if avg_cards is not None:
        referee["avg_cards"] = avg_cards
    avg_fouls = next((ref[k] for k in ("avgFouls", "avg_fouls")
                      if isinstance(ref.get(k), (int, float))
                      and not isinstance(ref.get(k), bool)), None)
    if avg_fouls is not None:
        referee["avg_fouls"] = avg_fouls
    if ref.get("matches") or ref.get("seasonMatches"):
        referee["n"] = ref.get("matches") or ref.get("seasonMatches")
    if ref:
        referee["stats"] = ref
    if referee["name"] or avg_cards is not None:
        data["referee"] = referee
    for key in ("officials", "general", "refereeStats", "supplement",
                "statistics", "teamStats"):
        if info.get(key) not in (None, "", [], {}):
            data[key] = info[key]
    h2h = info.get("h2h") or []
    if isinstance(h2h, list) and h2h:
        # home_gf/away_gf theo hướng đội nhà trận này, từ tỉ số H2H thật.
        home_goals, away_goals = [], []
        for g in h2h:
            if not isinstance(g, dict):
                continue
            hs, as_ = g.get("homeScore"), g.get("awayScore")
            if not isinstance(hs, (int, float)) or not isinstance(as_, (int, float)):
                continue
            if norm_name(g.get("home")) == norm_name(home):
                home_goals.append(hs); away_goals.append(as_)
            elif norm_name(g.get("away")) == norm_name(home):
                home_goals.append(as_); away_goals.append(hs)
        data["h2h"] = {"n": len(home_goals) or len(h2h)}
        if home_goals:
            data["h2h"]["home_gf"] = sum(home_goals) / len(home_goals)
            data["h2h"]["away_gf"] = sum(away_goals) / len(away_goals)
    lineup = info.get("lineup") or {}
    official = isinstance(lineup, dict) and lineup.get("predicted") is False
    starters = 0
    if official:
        for side in ("home", "away"):
            xi = ((lineup.get(side) or {}).get("startXI") or [])
            starters += 1 if len(xi) >= 11 else 0
    data["has_lineup"] = bool(official and starters == 2)
    live = info.get("liveStats") or {}
    if isinstance(live, dict) and live:
        stats = {}
        for src, dst in (("homeCorners", "home_corners"),
                         ("awayCorners", "away_corners"),
                         ("homeCards", "home_cards"),
                         ("awayCards", "away_cards"),
                         ("homeFouls", "home_fouls"),
                         ("awayFouls", "away_fouls")):
            if isinstance(live.get(src), (int, float)):
                stats[dst] = live[src]
        if stats:
            data["stats"] = stats
    # BXH đầy đủ (rút gọn field seed) để rating_store seed toàn giải
    # một lần, đối thủ tương lai có base Elo sẵn.
    full = ((info.get("standings") or {}).get("full") or [])
    if isinstance(full, list) and full:
        rows = []
        for row in full:
            if not isinstance(row, dict) or not (
                    row.get("name") or row.get("team")):
                continue
            rows.append({k: row[k] for k in (
                "name", "team", "rank", "points", "played",
                "goalsFor", "goalsAgainst", "goalDiff", "gd", "group")
                if row.get(k) not in (None, "")})
        if rows:
            data["standings_full"] = rows
    return data


def fetch_json(url, timeout=60):
    req = urllib.request.Request(
        url, headers={"User-Agent": "museflix-prediction-cron/1.0",
                      "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(base, path, params, fetcher):
    return fetcher(base + path + "?" + urllib.parse.urlencode(params))


def run_prediction_cycle(active, now_ts, poster, fetcher=fetch_json,
                         node_base=NODE_BASE, fired=None,
                         eval_cap=EVAL_CAP, finished_cap=FINISHED_CAP,
                         triggers_only=None):
    """Một vòng cron thật. Trả summary dict (log fired/failed + đếm skip)."""
    fired = fired if fired is not None else {}
    summary = {"active": len(active or []), "fixtures_matched": 0,
               "due": 0, "ready": 0, "fired": 0, "failed": 0,
               "skipped": {}, "log": []}

    def skip(reason):
        summary["skipped"][reason] = summary["skipped"].get(reason, 0) + 1

    today = datetime.fromtimestamp(now_ts, timezone.utc).date()
    dates = ",".join(str(today + timedelta(days=d)) for d in (-1, 0, 1, 2, 3))
    matches = list(active or [])
    try:
        data = _get(node_base, "/api/sports/fixtures", {"dates": dates}, fetcher)
        matches, matched = merge_fixtures(matches, data.get("events") or [])
        summary["fixtures_matched"] = matched
    except Exception as err:
        summary["fixtures_error"] = f"{type(err).__name__}: {err}"

    # Khử trùng theo ID chuẩn + cặp đội/kickoff (espn thắng s365/mfx).
    from src.worker import dedupe_matches
    matches = dedupe_matches(matches)
    summary["after_dedupe"] = len(matches)

    due_rows = []
    for m in matches:
        if str(m.get("sport", "")).lower() not in ("football", "soccer"):
            continue
        # Hoãn/hủy/bỏ dở/tạm dừng: không Dự đoán, không FINISHED
        # (worker cũng chặn, đây là lớp rõ ràng + đếm skip).
        if m.get("canonical_status") in NO_PREDICTION_STATUSES:
            skip("status_" + str(m["canonical_status"]).lower())
            continue
        items = [i for i in due_triggers(m, now_ts, {}) if i.get("due")
                 and (not triggers_only or i["trigger"] in triggers_only)]
        if not items:
            continue
        # Chỉ mốc cao nhất mỗi trận/vòng.
        order = {"EARLY": 0, "LINEUP_CONFIRMED": 1, "HALF_TIME": 2, "FINISHED": 3}
        top = max(items, key=lambda i: order.get(i["trigger"], 0))
        # HT ước lượng mà fixtures vẫn scheduled sau kickoff+50m là trận
        # hoãn/chậm hoặc nguồn stale, không bắn HT bịa tỉ số.
        if top["trigger"] == "HALF_TIME" and top.get("estimated") and \
                str(m.get("status") or "").lower() in ("scheduled", "ns", "pre"):
            skip("ht_estimate_status_scheduled")
            continue
        due_rows.append((m, top["trigger"]))
    summary["due"] = len(due_rows)
    due_rows.sort(key=lambda r: (parse_kickoff(r[0].get("kickoff")) or 0,
                                 str(r[0].get("web_match_id"))))

    ready, eval_count, fin_count = [], 0, 0
    for m, trigger in due_rows:
        if trigger == "FINISHED":
            if fin_count >= finished_cap:
                skip("finished_cap")
                continue
            fin_count += 1
            mm = dict(m)
            mm["match_data"] = match_data_from_info({}, mm)
            mm["odds_data"] = []
            ready.append((mm, trigger))
            continue
        if eval_count >= eval_cap:
            skip("eval_cap")
            continue
        league = str(m.get("league") or "").strip()
        if not league:
            skip("no_league")
            continue
        params = {"league": league, "date": str(m.get("date") or "")[:10],
                  "home": m.get("home") or "", "away": m.get("away") or ""}
        kick_ts = parse_kickoff(m.get("kickoff"))
        if kick_ts:
            params["kickoff"] = int(kick_ts * 1000)
        try:
            odds = _get(node_base, "/api/sports/odds-pl", params, fetcher)
        except Exception as err:
            skip("odds_error")
            summary["log"].append({"match_id": m.get("web_match_id"),
                                   "trigger": trigger, "action": "skip",
                                   "reason": f"odds_error {type(err).__name__}: {err}"})
            continue
        feed = odds_to_feed(odds.get("markets") or [], m.get("home"), m.get("away")) \
            if isinstance(odds, dict) and odds.get("available") else []
        if not feed:
            skip("no_odds")
            continue
        info = {}
        try:
            got = _get(node_base, "/api/sports/match-info", params, fetcher)
            if isinstance(got, dict) and got.get("available"):
                info = got
        except Exception:
            skip("match_info_error_still_evaluate")
        mm = dict(m)
        mm["match_data"] = match_data_from_info(info, mm)
        mm["odds_data"] = feed
        # LINEUP chỉ khẳng định khi XI official thật. Chưa XI mà còn
        # trước T-10m thì hạ xuống refresh EARLY (lượt 2 chưa chốt);
        # T-10m..kickoff worker bắn LINEUP nguyên trạng has_lineup=false.
        mm["has_lineup"] = bool(mm["match_data"].get("has_lineup"))
        if trigger == "LINEUP_CONFIRMED" and not mm["has_lineup"] \
                and kick_ts and now_ts < kick_ts - 10 * 60:
            trigger = "EARLY"
        ready.append((mm, trigger))
        eval_count += 1

    summary["ready"] = len(ready)
    # Đánh dấu mốc thấp hơn đã qua để run_once không bắn trùng pha.
    order = ["EARLY", "LINEUP_CONFIRMED", "HALF_TIME"]
    for mm, trigger in ready:
        if trigger in order:
            for lower in order[:order.index(trigger)]:
                fired.setdefault(f"{mm.get('web_match_id')}:{lower}",
                                 {"trigger": lower, "superseded_by": trigger})
    log = run_once([mm for mm, _t in ready], now_ts, fired, poster)
    for entry in log:
        if entry.get("action") == "fired":
            summary["fired"] += 1
            summary["log"].append(entry)
        elif entry.get("action") == "failed_will_retry_next_scan":
            summary["failed"] += 1
            summary["log"].append(entry)
        elif entry.get("action") == "wait":
            skip("waiting_lineup")
    summary["fired_state"] = fired
    return summary


def _main(argv=None):
    """Chạy độc lập cho workflow nhẹ */5 (chỉ HT/FINISHED mặc định).

    Vòng enricher */30 quá thưa cho cửa HT ~15 phút và còn phải chạy
    fetch/enrich trước khi tới prediction; workflow riêng này chỉ đọc
    active_matches.json sẵn trong repo, hút fixtures/odds/match-info
    cho trận tới mốc HT/FINISHED. EARLY/LINEUP vẫn vòng */30 để không
    đốt quota odds refresh mỗi 5 phút.
    """
    import time as _time
    root = os.path.dirname(os.path.abspath(__file__))
    active_path = os.path.join(root, "active_matches.json")
    state_path = os.path.join(root, "data", "prediction_worker_state.json")
    with open(active_path, encoding="utf-8") as fh:
        active = json.load(fh)
    if isinstance(active, dict):
        active = active.get("matches") or active.get("fixtures") or []
    from src.worker import load_state, post_payload, save_state
    api = os.environ.get(
        "MUSE_PREDICTION_API",
        "https://museflix-backend-production.up.railway.app")
    triggers = {x.strip() for x in os.environ.get(
        "PREDICTION_TRIGGERS", "HALF_TIME,FINISHED").split(",") if x.strip()}
    fired = load_state(state_path)
    summary = run_prediction_cycle(
        active, _time.time(), lambda p: post_payload(api, p),
        fired=fired, triggers_only=triggers)
    save_state(state_path, summary.pop("fired_state", fired))
    print("PREDICTION_WORKER " + json.dumps(summary, ensure_ascii=False)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
