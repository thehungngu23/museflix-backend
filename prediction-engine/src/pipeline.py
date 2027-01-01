"""Pipeline tích hợp: collectors -> derived -> 3 Engine độc lập ->
calibration -> ranker.

Lane B 01/01/2027 bổ sung/nối dữ kiện thật còn thiếu:
- derived (collectors.derived): Elo tự tính last10, H2H decay
  (bàn/thẻ/góc/phạm lỗi khi có field), Lineup Shock từ featured vắng
  mặt + injuries, xi_card_risk (playerHeat), xi_corner_boost (XI biên),
  league averages từ standings, goals layers fallback (standings/
  venueLastFive/lastTen) khi teamStats.layers vắng, rest days.
- xG/xGA: xgLayers.recent5For/Against hoặc flat avgXg/avgXgAgainst khi
  backend cấp số thật; null kèm lý do -> missing, không bịa.
- Alt-line ladder: devig theo TỪNG cặp line (không devig cả ladder),
  alt_distance/stale_sec/consensus lấy số thật từ payload; thiếu thì
  consensus trung tính 0.5 + ghi rõ chưa rõ đồng thuận.
- Market H2 + BTTS H1 + double-chance: map khi payload thật có;
  H2 định giá từ mu H2 = mu FT - mu H1 của từng engine (Poisson/DC,
  ghi nhãn approx + phạt bất định), DC từ phân phối tỉ số goals.
- Live adapter: liveStats/h1Facts thật -> minute/score/góc/thẻ/lỗi HT
  cho engines (trước đây live raw không tới engine).
Candidate không có giá nhà cái thật bị loại khỏi rank (không bịa odd).
"""
from __future__ import annotations

import json
import math
import os
import re
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .collectors.derived import (apply_odds_history, enrich_context,
                                  enrich_slate)
from .collectors.pre_match_api import load_snapshot
from .core.confidence_scorer import BetCandidate, devig_odds, select_top_picks
from .core.devig import PHASE_ALPHA, alpha_for_phase, calibrate
from .core.ranker import rank_candidates, rank_slate
from .engines import cards_engine, corners_engine, goals_engine
from .engines.cards_engine import run_cards_engine
from .engines.corners_engine import run_corners_engine
from .engines.goals_engine import run_goals_engine
from .storage import PredictionStorage

ENGINES = (goals_engine, corners_engine, cards_engine)

# id market nhà cái -> (engine, loại, period)
_MARKET_MAP = {
    "1x2": ("goals", "1X2", "FT"), "1x2-first-half": ("goals", "1X2", "H1"),
    "1x2-second-half": ("goals", "1X2", "H2"),
    "asian-handicap": ("goals", "HDC", "FT"),
    "asian-handicap-first-half": ("goals", "HDC", "H1"),
    "asian-handicap-second-half": ("goals", "HDC", "H2"),
    "over-under": ("goals", "OU", "FT"),
    "over-under-first-half": ("goals", "OU", "H1"),
    "over-under-second-half": ("goals", "OU", "H2"),
    "both-teams-to-score": ("goals", "BTTS", "FT"),
    "both-teams-to-score-first-half": ("goals", "BTTS", "H1"),
    "both-teams-to-score-second-half": ("goals", "BTTS", "H2"),
    "double-chance": ("goals", "DC", "FT"),
    "double-chance-first-half": ("goals", "DC", "H1"),
    "double-chance-second-half": ("goals", "DC", "H2"),
    "total-corners": ("corners", "CORNER_OU", "FT"),
    "corners-first-half": ("corners", "CORNER_OU", "H1"),
    "corners-second-half": ("corners", "CORNER_OU", "H2"),
    "corners-spread": ("corners", "CORNER_HDC", "FT"),
    "corners-spread-first-half": ("corners", "CORNER_HDC", "H1"),
    "corners-spread-second-half": ("corners", "CORNER_HDC", "H2"),
    "total-cards": ("cards", "CARD_OU", "FT"),
    "cards-first-half": ("cards", "CARD_OU", "H1"),
    "cards-second-half": ("cards", "CARD_OU", "H2"),
}


def _selection(ctx, market_id, selection):
    s = str(selection).strip()
    low = s.lower()
    # Double-chance: "1X" / "X2" / "12" hoặc "Đội A hoặc Hòa"
    if "double-chance" in market_id:
        compact = re.sub(r"[^12x]", "", low)
        if compact in ("1x", "x1"):
            return "home_draw"
        if compact in ("x2", "2x"):
            return "draw_away"
        if compact == "12":
            return "home_away"
        has_home = ctx.home and ctx.home.lower() in low
        has_away = ctx.away and ctx.away.lower() in low
        has_draw = "hòa" in low or "hoa" in low or "draw" in low
        if has_home and has_draw:
            return "home_draw"
        if has_away and has_draw:
            return "draw_away"
        if has_home and has_away:
            return "home_away"
        return None
    if low in ("hòa", "hoa", "draw", "x"):
        return "draw"
    if low.startswith("tài") or low.startswith("tai") or low == "over":
        return "over"
    if low.startswith("xỉu") or low.startswith("xiu") or low == "under":
        return "under"
    if low in ("có", "co", "yes"):
        return "yes"
    if low in ("không", "khong", "no"):
        return "no"
    # Tên ngắn nhà cái (Brighton/Bournemouth/Tottenham) vs tên đầy đủ:
    # khớp khi phần tên trong selection là tiền tố token của tên đội
    # hoặc bằng shortName trong standings.
    sel_name = re.sub(r"[+-]?\d+(?:\.\d+)?\s*$", "", s).strip().lower()
    for side, full in (("home", ctx.home), ("away", ctx.away)):
        if not full:
            continue
        standing = ((ctx.teams.get(side) or {}).get("standing") or {})
        aliases = {full.lower(), str(standing.get("shortName") or "").lower()}
        if sel_name in aliases or full.lower().startswith(sel_name + " "):
            return side
    return None


# ------------------------------------------------- H2 / DC định giá
def _poisson_grid(mu_h, mu_a, kmax=14):
    def pmf(mu):
        return [math.exp(-mu) * mu ** k / math.factorial(k)
                for k in range(kmax + 1)]
    ph, pa = pmf(max(0.01, mu_h)), pmf(max(0.01, mu_a))
    return [[ph[i] * pa[j] for j in range(kmax + 1)]
            for i in range(kmax + 1)]


def _settle(dist, line):
    """(win,push,lose) cho cược diff/total + line > 0 thắng, hỗ trợ
    line phần tư (chia đôi hai mốc kề)."""
    frac = abs(line * 4) % 2
    if frac == 1:  # .25/.75
        a = _settle(dist, line - 0.25)
        b = _settle(dist, line + 0.25)
        return tuple((a[i] + b[i]) / 2 for i in range(3))
    win = sum(p for d, p in dist.items() if d + line > 0)
    push = sum(p for d, p in dist.items() if d + line == 0)
    return win, push, max(0.0, 1.0 - win - push)


def _grid_prob(grid, kind, selection, line, base_h=0, base_a=0):
    diff, total = {}, {}
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            diff[(base_h + i) - (base_a + j)] = \
                diff.get((base_h + i) - (base_a + j), 0.0) + p
            total[base_h + i + base_a + j] = \
                total.get(base_h + i + base_a + j, 0.0) + p
    if kind.endswith("1X2"):
        pw = sum(p for d, p in diff.items()
                 if (d > 0 if selection == "home" else
                     d < 0 if selection == "away" else d == 0))
        return pw, 0.0, 1.0 - pw
    if kind == "DC":
        pw = sum(p for d, p in diff.items()
                 if (d >= 0 if selection == "home_draw" else
                     d <= 0 if selection == "draw_away" else d != 0))
        return pw, 0.0, 1.0 - pw
    if kind.endswith("HDC"):
        d = diff if selection == "home" else {-k: v for k, v in diff.items()}
        return _settle(d, float(line or 0.0))
    if kind.endswith("OU"):
        over = _settle(total, -float(line))
        return over if selection == "over" else (over[2], over[1], over[0])
    if kind == "BTTS":
        yes = sum(p for i, row in enumerate(grid) for j, p in enumerate(row)
                  if base_h + i > 0 and base_a + j > 0)
        return (yes, 0.0, 1.0 - yes) if selection == "yes" \
            else (1.0 - yes, 0.0, yes)
    return None


def _prob(forecast, engine_name, kind, selection, line, period):
    if period == "H2":
        # mu H2 = FT - H1 của chính engine; goals dùng Dixon-Coles
        # score_matrix công khai, góc/thẻ Poisson độc lập (nhãn approx
        # ở candidate + phạt bất định) vì engine chưa có grid H2.
        mu_h = max(0.02, forecast.mu_home_ft - forecast.mu_home_h1)
        mu_a = max(0.02, forecast.mu_away_ft - forecast.mu_away_h1)
        if engine_name == "goals":
            grid = goals_engine.score_matrix(mu_h, mu_a,
                                             getattr(forecast, "rho", -0.085))
        else:
            grid = _poisson_grid(mu_h, mu_a)
        return _grid_prob(grid, kind, selection, line)
    if kind == "DC":
        grid = getattr(forecast, "score_matrix_h1" if period == "H1"
                       else "score_matrix_ft", None)
        if not grid:
            return None
        return _grid_prob(grid, kind, selection, line)
    if kind.endswith("1X2"):
        return forecast.prob_1x2(selection, period)
    if kind.endswith("HDC"):
        return forecast.prob_hdc(selection, float(line or 0.0), period)
    if kind.endswith("OU"):
        return forecast.prob_ou(float(line), period, selection)
    if kind == "BTTS":
        return forecast.prob_btts(period, selection)
    return None


def _avg(layer, key):
    v = (layer or {}).get(key)
    if isinstance(v, dict):
        return v.get("avg")
    return v


def _live_ctx(ctx, state):
    """liveStats/h1Facts thật -> contract live của engines. Thiếu thì
    chỉ có score/clock nếu thật có; không bịa stats H1."""
    live = ctx.live or {}
    stats = live.get("stats") or {}
    h1 = live.get("h1_facts") or {}
    h1_stats = h1.get("liveStats") or {}
    out = {}
    clock = str((ctx.score or {}).get("clock") or "")
    m = re.search(r"(\d+)", clock)
    if state == "HALF_TIME":
        out["minute"] = 45
    elif m and state == "IN_PLAY":
        out["minute"] = int(m.group(1))
    score = h1.get("score") if state == "HALF_TIME" else None
    if score and len(score) == 2:
        out["home_score"], out["away_score"] = score
        out["ht_home_score"], out["ht_away_score"] = score
    elif (ctx.score or {}).get("home") is not None:
        out["home_score"] = ctx.score.get("home")
        out["away_score"] = ctx.score.get("away")
        if state == "HALF_TIME":
            out["ht_home_score"] = ctx.score.get("home")
            out["ht_away_score"] = ctx.score.get("away")

    def num(src, side, key):
        v = ((src or {}).get(side) or {}).get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    src = h1_stats if h1_stats else stats
    for side in ("home", "away"):
        for dst, key in (("corners", "corners"), ("fouls", "fouls")):
            v = num(src, side, key)
            if v is not None:
                out[f"{side}_{dst}"] = int(v)
                if state == "HALF_TIME":
                    out[f"ht_{side}_{dst}"] = int(v)
        yellow, red = num(src, side, "yellow"), num(src, side, "red")
        if yellow is not None or red is not None:
            cards = int((yellow or 0) + 2 * (red or 0))
            out[f"{side}_cards"] = cards
            if state == "HALF_TIME":
                out[f"ht_{side}_cards"] = cards
            if red is not None:
                out[f"{side}_red_cards"] = int(red)
    # xG H1 thật nếu nguồn cấp (snapshot hiện chưa có -> missing rõ)
    for side in ("home", "away"):
        v = num(src, side, "xg") or num(stats, side, "xg")
        if v is not None:
            out[f"h1_{side}_xg"] = v
    return out


def _engine_ctx(ctx, state):
    """Adapter MatchContext + derived -> dict contract của 3 engines."""
    if not ctx.derived:
        enrich_context(ctx)
    derived = ctx.derived
    out = {"phase": state, "weather": ctx.weather or {},
           "live": _live_ctx(ctx, state), "derived": derived}
    ref = (ctx.referee or {}).get("stats") or {}
    if ref.get("avgCardPoints") is not None:
        out["referee"] = {
            "avg_cards": ref.get("seasonAvgCardPoints")
            or ref.get("avgCardPoints"),
            "avg_fouls": ref.get("avgFouls") or ref.get("avgFoulsPerMatch"),
            "n": ref.get("seasonMatches") or ref.get("matches")}
    if ctx.elo:
        out["elo"] = {"home": ctx.elo.get("home"),
                      "away": ctx.elo.get("away")}
    h2h = derived.get("h2h") or {}
    out["h2h_goals"] = {"home_gf": h2h.get("home_gf"),
                        "away_gf": h2h.get("away_gf"), "n": h2h.get("n")}
    out["h2h_cards"] = {"home_cf": h2h.get("home_cf"),
                        "away_cf": h2h.get("away_cf"),
                        "n": h2h.get("n_cards")}
    out["h2h_corners"] = {"home_cf": h2h.get("home_corners"),
                          "away_cf": h2h.get("away_corners"),
                          "n": h2h.get("n_corners")}
    league = derived.get("league") or {}
    if league:
        out["league"] = {"home_goals": league.get("home_goals"),
                         "away_goals": league.get("away_goals")}
    # Mốc Tài xỉu nhà cái cho sanity check của goals engine
    for market in ctx.markets():
        if market.id == "over-under" and market.lines:
            line = market.lines[0].line
            if line is not None:
                out["market"] = {"total_goals_line": abs(line)}
            break
    for side, venue_key in (("home", "seasonHome"), ("away", "seasonAway")):
        team = ctx.teams.get(side) or {}
        stats = team.get("stats")
        flat = getattr(stats, "flat", {}) or {}
        layers = flat.get("layers") or {}
        shock = (derived.get("lineup_shock") or {}).get(side) or {}

        def layer(name):
            src = layers.get(name) or {}
            d = {"n": src.get("n")}
            for dst, key in (("gf", "goalsFor"), ("ga", "goalsAgainst"),
                             ("cf", "cornersFor"), ("ca", "cornersAgainst")):
                v = _avg(src, key)
                if v is not None:
                    d[dst] = v
            return d

        base = {"season": layer("season"), "venue": layer(venue_key),
                "recent": layer("recent10"),
                "possession": flat.get("avgPossession"),
                "ppda": flat.get("ppda"),
                "shots_for": flat.get("avgShots"),
                "shots_against": _avg(layers.get("recent10") or {},
                                      "shotsAgainst")
                or flat.get("avgShotsAgainst"),
                "on_target_for": flat.get("avgOnTarget"),
                "on_target_against": _avg(layers.get("recent10") or {},
                                          "onTargetAgainst")
                or flat.get("avgOnTargetAgainst"),
                "elo": (ctx.elo or {}).get(side),
                "attack_missing_quality":
                    shock.get("attack_missing_quality"),
                "defence_missing_quality":
                    shock.get("defence_missing_quality"),
                "xi_card_risk": shock.get("xi_card_risk"),
                "xi_corner_boost": shock.get("xi_corner_boost"),
                "rest_days": shock.get("rest_days")}
        # Goals layers fallback khi layers vắng/thiếu gf-ga (EPL flat):
        # standings/venueLastFive/lastTen thật + xG thật nếu có.
        fallback = (derived.get("goals_layers_fallback") or {}).get(side) \
            or {}
        for name in ("season", "venue", "recent"):
            if base[name].get("gf") is None and fallback.get(name):
                merged = dict(fallback[name])
                for k in ("cf", "ca"):
                    if base[name].get(k) is not None:
                        merged[k] = base[name][k]
                base[name] = merged
            elif fallback.get(name, {}).get("xgf") is not None:
                base[name]["xgf"] = fallback[name]["xgf"]
                if fallback[name].get("xga") is not None:
                    base[name]["xga"] = fallback[name]["xga"]
        if not layers and flat:
            base["_flat"] = flat
        out[side] = base
        out[side + "_layers"] = layers
        out[side + "_flat"] = flat
    return out


def _forecasts(ctx, state):
    base = _engine_ctx(ctx, state)
    forecasts = {}
    goals_ctx = {k: base[k] for k in
                 ("phase", "weather", "live", "home", "away")
                 if k in base}
    for k in ("elo", "league", "market"):
        if base.get(k):
            goals_ctx[k] = base[k]
    goals_ctx["h2h"] = base["h2h_goals"]
    forecasts["goals"] = goals_engine.forecast(goals_ctx)
    for name, eng, for_key, against_key in (
            ("corners", corners_engine, "cornersFor", "cornersAgainst"),
            ("cards", cards_engine, "cardPointsFor", "cardPointsAgainst")):
        ectx = {"phase": state, "weather": base["weather"],
                "live": base["live"], "referee": base.get("referee"),
                "h2h": base["h2h_corners"] if name == "corners"
                else base["h2h_cards"]}
        for side, venue_key in (("home", "seasonHome"),
                                ("away", "seasonAway")):
            layers = base[side + "_layers"]
            flat = base[side + "_flat"]
            team = {"possession": base[side].get("possession"),
                    "ppda": base[side].get("ppda"),
                    "shots_for": base[side].get("shots_for"),
                    "xi_card_risk": base[side].get("xi_card_risk"),
                    "xi_corner_boost": base[side].get("xi_corner_boost")}
            for dst, src_name in (("season", "season"), ("venue", venue_key),
                                  ("recent", "recent10")):
                src = layers.get(src_name) or {}
                d = {"n": src.get("n"), "cf": _avg(src, for_key),
                     "ca": _avg(src, against_key)}
                if name == "cards":
                    d["ff"] = _avg(src, "foulsFor")
                    d["fa"] = _avg(src, "foulsAgainst")
                team[dst] = {k: v for k, v in d.items() if v is not None}
            if not layers and flat:
                if name == "corners":
                    team["recent"] = {"n": flat.get("cornerMatches") or 10,
                                      "cf": flat.get("avgCorners"),
                                      "ca": flat.get("avgCornersAgainst")}
                    team["venue"] = {
                        "n": flat.get("cornerHomeMatches") if side == "home"
                        else flat.get("cornerAwayMatches"),
                        "cf": flat.get("avgCornersHome") if side == "home"
                        else flat.get("avgCornersAway"),
                        "ca": flat.get("avgCornersAgainstHome")
                        if side == "home"
                        else flat.get("avgCornersAgainstAway")}
                else:
                    team["recent"] = {"n": flat.get("cardMatches") or 10,
                                      "cf": flat.get("avgCardPoints"),
                                      "ca": flat.get("avgCardPointsAgainst"),
                                      "ff": flat.get("avgFouls"),
                                      "fa": flat.get("avgFoulsAgainst")}
            ectx[side] = team
        forecasts[name] = eng.forecast(ectx)
    return forecasts


def _consensus(market, line):
    """Đồng thuận thị trường thật từ consensus.bestAltOdd; thiếu -> 0.5
    trung tính (ghi rõ ở candidate, không giả vờ đã đo)."""
    cons = market.consensus or {}
    best = cons.get("bestAltOdd") or []
    for b in best:
        if b.get("value") == line.selection and b.get("odd"):
            gap = abs(math.log(line.odd / float(b["odd"])))
            return round(max(0.05, min(0.98, 1.0 - gap * 2.0)), 3), \
                cons.get("booksAvailable")
    return 0.5, cons.get("booksAvailable")


def build_candidates(ctx, state="EARLY"):
    """Candidate khớp giá nhà cái thật từ 3 engine độc lập, gồm
    alt-line ladder (devig từng cặp line), H2, BTTS H1, double-chance."""
    forecasts = _forecasts(ctx, state)
    alpha = PHASE_ALPHA.get(state, 0.18)
    inv_used = (ctx.inventory or {}).get("used", [])
    inv_missing = (ctx.inventory or {}).get("missing", [])
    # Market tùy chọn theo pha (H2/DC/BTTS-H1) vắng mặt không phạt
    # completeness của pha hiện tại; vẫn ghi trong inventory/missing.
    optional = lambda name: name.startswith("market.") and (
        name.endswith(".H2") or name.startswith("market.DC")
        or name == "market.BTTS.H1")
    used = len([u for u in inv_used if not optional(u)])
    missing = len([m for m in inv_missing if not optional(m)])
    completeness = used / max(1, used + 2 * missing)
    # Gộp market cùng id (H2 lượt 3: nhiều market cùng id khác line)
    by_id = {}
    for market in ctx.markets():
        by_id.setdefault(market.id, []).append(market)
    out, seen = [], set()
    for market_id, markets in by_id.items():
        spec = _MARKET_MAP.get(market_id)
        if not spec:
            continue
        engine_name, kind, period = spec
        f = forecasts[engine_name]
        entries = [(m, ln) for m in markets for ln in m.lines if ln.odd]
        # Devig theo cặp line: OU/HDC cặp theo |line|, 1X2/DC/BTTS cả
        # nhóm. Không tách theo bookmaker: payload H2 mỗi cửa một nhà
        # cái khác nhau, tách ra làm overround=1/odd -> p_market=1.
        # Overround tính từ giá tốt nhất mỗi cửa trong cặp.
        groups = {}
        for m, ln in entries:
            if kind.endswith(("OU", "HDC")) and ln.line is not None:
                key = round(abs(ln.line), 2)
            else:
                key = None
            sel0 = _selection(ctx, market_id, ln.selection)
            slot = groups.setdefault(key, {})
            if sel0 and (sel0 not in slot or ln.odd > slot[sel0]):
                slot[sel0] = ln.odd
        main_abs = None
        for m, ln in entries:
            if ln.is_main and ln.line is not None:
                main_abs = abs(ln.line)
                break
        for (m, ln) in entries:
            sel = _selection(ctx, market_id, ln.selection)
            if sel is None:
                continue
            dedupe = (market_id, sel, ln.line)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            triple = _prob(f, engine_name, kind, sel, ln.line, period)
            if triple is None:
                continue
            if kind.endswith(("OU", "HDC")) and ln.line is not None:
                key = round(abs(ln.line), 2)
            else:
                key = None
            best_pair = groups.get(key) or {sel: ln.odd}
            overround = ln.overround if ln.overround and \
                len(best_pair) >= 2 else \
                sum(1.0 / o for o in best_pair.values()) or 1.0
            p_win, p_push, p_lose = triple
            if period == "H1":
                mu_home, mu_away = f.mu_home_h1, f.mu_away_h1
            elif period == "H2":
                mu_home = max(0.02, f.mu_home_ft - f.mu_home_h1)
                mu_away = max(0.02, f.mu_away_ft - f.mu_away_h1)
            else:
                mu_home, mu_away = f.mu_home_ft, f.mu_away_ft
            alt_distance = abs(ln.dist_from_main) \
                if ln.dist_from_main is not None else (
                    abs(abs(ln.line) - main_abs)
                    if ln.line is not None and main_abs is not None else 0.0)
            consensus, books = _consensus(m, ln)
            uncertainty = max(0.05, 1.0 - completeness)
            if period == "H2":
                uncertainty = min(0.95, uncertainty + 0.08)
            if alt_distance:
                uncertainty = min(0.95, uncertainty
                                  + min(0.10, 0.03 * alt_distance))
            # Model đối chiếu (secondary grid của engine) -> ranker đo
            # bất đồng hai model con; H2 không có secondary -> None.
            p_secondary = None
            grids = getattr(f, "_grids", {}) or {}
            if period in grids:
                _, grid_sec, bh, ba = grids[period][:4]
                sec = _grid_prob(grid_sec, kind, sel, ln.line, bh, ba)
                if sec:
                    p_secondary = sec[0]
            opposite = [o for s2, o in best_pair.items() if s2 != sel]
            out.append({
                "match_id": ctx.fixture_id, "market": kind, "period": period,
                "selection": sel, "side": sel, "line": ln.line,
                "odd": ln.odd, "bookmaker": ln.bookmaker or m.bookmaker,
                "engine": engine_name, "script_tag": f.script_tag,
                "p_win": p_win, "p_push": p_push, "p_lose": p_lose,
                "p_raw": p_win, "alpha": alpha,
                "p_market": (1.0 / ln.odd) / overround,
                "p_implied": (1.0 / ln.odd) / overround,
                "overround": round(overround, 4),
                "opening_odd": ln.opening_odd,
                "previous_odd": ln.previous_odd,
                "opening_line": ln.opening_line,
                "previous_line": ln.previous_line,
                "mu_home": mu_home, "mu_away": mu_away,
                "mu_model": mu_home + mu_away,
                "uncertainty": uncertainty,
                "data_completeness": completeness,
                "context_quality": completeness,
                "consensus": consensus,
                "consensus_books": books,
                "consensus_known": books is not None,
                "alt_distance": alt_distance,
                "is_main_line": ln.is_main,
                "stale_sec": float(m.age_sec) if m.age_sec is not None
                else 0.0,
                "pricing_note": "H2 mu=FT-H1 approx" if period == "H2"
                else None,
                "p_secondary_model": p_secondary,
                "opposite_odds": opposite,
                "missing": list((ctx.inventory or {}).get("missing", [])),
            })
    return out, forecasts


def _score_context(ctx, state):
    """Ngữ cảnh chấm Confidence Score: pha, xG, thời tiết, trọng tài,
    XI chính thức, Lineup Shock derived, thống kê HT thật."""
    if not ctx.derived:
        enrich_context(ctx)
    used = set((ctx.inventory or {}).get("used", []))
    lineup = ctx.lineup or {}
    live = _live_ctx(ctx, state)
    shock_vals = [((ctx.derived.get("lineup_shock") or {}).get(s) or {})
                  .get("attack_missing_quality") for s in ("home", "away")]
    shock_vals = [v for v in shock_vals if v is not None]
    return {
        "phase": state,
        "has_xg_10": {"home.xg_layers", "away.xg_layers"} <= used,
        "has_weather": bool(ctx.weather),
        "has_referee": bool((ctx.referee or {}).get("stats")),
        "lineup_confirmed": bool(lineup.get("official")),
        # Lineup Shock derived thật (featured vắng mặt); thiếu nguồn -> None
        "lineup_shock": max(shock_vals) if shock_vals else None,
        "xg_h1": live.get("h1_home_xg"),
        "shots_in_box_h1": None,  # nguồn chưa cấp, fail-closed
        "corners_h1": (live.get("ht_home_corners") or 0)
        + (live.get("ht_away_corners") or 0)
        if live.get("ht_home_corners") is not None else None,
    }


def predict_context(ctx, state="EARLY", config=None):
    if not ctx.derived:
        enrich_context(ctx)
    candidates, forecasts = build_candidates(ctx, state)
    context = {"match_id": ctx.fixture_id, "phase": state,
               "home": ctx.home, "away": ctx.away,
               "script_tag": forecasts["goals"].script_tag,
               "missing": list((ctx.inventory or {}).get("missing", [])),
               **_score_context(ctx, state)}
    result = rank_candidates(candidates, context, config)
    result["home"], result["away"] = ctx.home, ctx.away
    result["candidate_count"] = len(candidates)
    result["derived"] = ctx.derived
    result["elo"] = ctx.elo
    result["engines"] = {name: {"mu_home_ft": round(f.mu_home_ft, 3),
                                "mu_away_ft": round(f.mu_away_ft, 3),
                                "mu_home_h1": round(f.mu_home_h1, 3),
                                "mu_away_h1": round(f.mu_away_h1, 3),
                                "script_tag": f.script_tag,
                                "notes": list(getattr(f, "notes", []))}
                         for name, f in forecasts.items()}
    return result


def predict_snapshot(path, state="EARLY", config=None,
                     odds_history_path=None):
    ctxs = load_snapshot(path, state=state)
    # Opening/previous first-observed từ odds-history thật cạnh
    # snapshot (nếu có); không có file thì để None, không bịa.
    from pathlib import Path
    hist = Path(odds_history_path) if odds_history_path else \
        Path(path).parent / "odds-history.jsonl"
    history_info = apply_odds_history(ctxs, hist) if hist.exists() else None
    enrich_slate(ctxs)  # Elo slate-level trước khi chấm
    matches = []
    for ctx in ctxs:
        candidates, _ = build_candidates(ctx, state)
        matches.append({"context": {"match_id": ctx.fixture_id,
                                    "phase": state,
                                    "home": ctx.home, "away": ctx.away,
                                    **_score_context(ctx, state)},
                        "candidates": candidates})
    slate = rank_slate(matches, config)
    by_id = {m["context"]["match_id"]: m["context"] for m in matches}
    for r in slate.get("results", []):
        ctx = by_id.get((r.get("pick") or {}).get("match_id")) or {}
        r["home"], r["away"] = ctx.get("home"), ctx.get("away")
    slate["odds_history"] = history_info
    slate["matches"] = [{"home": m["context"]["home"],
                         "away": m["context"]["away"],
                         "candidate_count": len(m["candidates"])}
                        for m in matches]
    return slate


# ==============================================================================
# CENTRAL PIPELINE & STATE MANAGER — bản Sếp gửi 23:01 01/01/2027
# ==============================================================================
# Điều phối goals/corners/cards qua 4 pha (EARLY -> LINEUP_CONFIRMED ->
# IN_PLAY -> HALF_TIME), xếp hạng ~50 candidate H1/FT bằng
# confidence_scorer, lọc xung đột, giữ cache stale-while-revalidate để
# khung DỰ ĐOÁN CỦA MUSE không bao giờ trống khi đã có kèo.
#
# Ba cơ chế bảo vệ trải nghiệm người dùng (Sếp nhắc đọc kỹ 23:02):
# 1. Không bao giờ trả top_picks rỗng khi đã có kèo cũ: odds bị khóa
#    (is_odds_suspended) hoặc odds_feed rỗng giữa trận -> kích hoạt
#    _state_store, trả kèo gần nhất kèm odds_suspended=True và
#    ui_status.is_updating=True. UI giữ kèo gốc + báo đang cập nhật.
#    (Chưa từng có kèo thì trả rỗng kèm note rõ, không bịa kèo.)
# 2. Chống nhảy kèo gây nhiễu (min_switch_delta=4.5): đang đá live /
#    vừa chốt đội hình, kèo mới chỉ thay kèo cũ khi Confidence Score
#    cao hơn ít nhất 4.5 điểm; HALF_TIME luôn làm mới theo H1 thật.
# 3. Tự dọn kèo Hiệp 1: từ phút 43 hoặc khi vào HALF_TIME, mọi kèo
#    period=H1 cũ bị gỡ khỏi cache, nhường chỗ kèo FT/H2 tính lại từ
#    thống kê thực tế 45 phút đầu.
#
# Sửa khi nối hệ (ghi rõ, không đổi lõi Sếp):
# - Smart quotes -> quotes Python chuẩn.
# - opening_odds thiếu để None (bản gốc float(get(..., odds)) bịa odds
#   ổn định -> S_market +8 oan); p_secondary_model thiếu để None.
# - p_calibrated của 3 engine là xác suất model thô: pipeline calibration
#   alpha theo pha (EARLY 0.18/LINEUP 0.20/IN_PLAY 0.28/HT 0.35, kéo về
#   p_market devig) trước khi chấm, như ranker; pick ghi p_raw_model/alpha.
# - lineup_shock thiếu để 0.05 (không tự thỏa shock<0.05 để cộng điểm XI).
# - Candidate odds<=1.0 hoặc p ngoài (0,1) bị loại, không chấm rác.
# - Pick gắn engine nguồn + source_phase; engines_meta kèm notes/mode/mu.
# - Không lùi pha: pha mới sớm hơn pha đã lưu thì giữ payload đã lưu.
# - Adapter ctx từng engine: cf/ca trong ctx chung là góc hưởng/phải chịu,
#   cards_engine lại đọc cf/ca là thẻ nhận/phải chịu. Truyền nguyên ctx
#   chung làm mu thẻ phình (demo p Tài thẻ thô 94,7%). Cards chỉ nhận
#   cpf/cpa/cards_for... thật; thiếu thì bỏ cf/ca, dùng mặc định giải +
#   phạm lỗi/trọng tài, không lấy số góc làm số thẻ.
# - predict_context/predict_snapshot phía trên giữ nguyên cho snapshot/ranker.

_PHASE_ORDER = {"EARLY": 0, "LINEUP_CONFIRMED": 1, "IN_PLAY": 2,
                "HALF_TIME": 3}


def _norm_phase(raw: Any) -> str:
    phase = str(raw or "EARLY").upper()
    return {"LINEUP": "LINEUP_CONFIRMED", "HT": "HALF_TIME"}.get(phase, phase)


class MusePredictionPipeline:
    """Bộ điều phối trung tâm cho từng trận đấu.

    Lưu cache kèo gần nhất để giữ hiển thị liên tục khi nhà cái tạm
    khóa odds live (stale-while-revalidate).
    """

    def __init__(
        self,
        max_picks: int = 2,
        min_switch_delta: float = 4.5,
        lgb_configs: Optional[Dict[str, Dict[str, str]]] = None,
        storage: Optional[PredictionStorage] = None,
        storage_path: Optional[str] = None,
        redis_url: Optional[str] = None,
    ):
        self.max_picks = max_picks
        # Kèo mới phải vượt kèo cũ ít nhất min_switch_delta điểm mới đổi
        # (tránh nhảy kèo liên tục gây nhiễu giao diện).
        self.min_switch_delta = min_switch_delta
        self.lgb_configs = lgb_configs or {}
        # Cache RAM theo match_id + lưu trữ bền vững SQLite/Redis
        # (src/storage.py, bản Sếp gửi 23:04 01/01/2027): restart server
        # vẫn còn kèo gần nhất để SWR giữ khung không trống.
        # Bật bền vững bằng storage=PredictionStorage(...) hoặc
        # storage_path="data/muse_predictions.db" (+ redis_url tùy chọn),
        # hoặc env MUSE_PREDICTIONS_DB / REDIS_URL khi deploy. Không bật
        # thì chỉ RAM như cũ, test/demo không ghi file lậu.
        self._state_store: Dict[str, Dict[str, Any]] = {}
        env_db = os.environ.get("MUSE_PREDICTIONS_DB")
        if storage is not None:
            self.storage: Optional[PredictionStorage] = storage
        elif storage_path or redis_url or env_db:
            self.storage = PredictionStorage(
                db_path=storage_path or env_db
                or "data/muse_predictions.db",
                redis_url=redis_url or os.environ.get("REDIS_URL"))
        else:
            self.storage = None

    def _load_prev_state(self, match_id: str) -> Dict[str, Any]:
        """State gần nhất: RAM trước, thiếu thì đọc SQLite/Redis (restart)."""
        cached = self._state_store.get(match_id)
        if cached:
            return cached
        if self.storage is not None:
            try:
                stored = self.storage.get_latest_state(match_id)
            except Exception:
                stored = None
            if stored:
                self._state_store[match_id] = deepcopy(stored)
                return self._state_store[match_id]
        return {}

    @staticmethod
    def _picks_signature(phase: str,
                         picks: List[Dict[str, Any]]) -> tuple:
        return (phase, tuple(
            (p.get("market_group"), p.get("period"), p.get("selection"),
             p.get("odds")) for p in picks))

    def _persist_state(self, match_id: str, payload: Dict[str, Any],
                       prev_state: Dict[str, Any]) -> None:
        """Ghi RAM + SQLite/Redis; lỗi storage không làm vỡ dự đoán.

        pick_history chỉ ghi khi bộ kèo/pha thật sự đổi, chạy lại cùng
        kèo (kept_previous, poll live) không nhân bản lịch sử.
        """
        self._state_store[match_id] = deepcopy(payload)
        if self.storage is None:
            payload["storage"] = {"persistent": False, "mode": "memory"}
            return
        changed = self._picks_signature(
            payload.get("phase", ""), payload.get("top_picks", [])) != \
            self._picks_signature(prev_state.get("phase", ""),
                                  prev_state.get("top_picks", []))
        try:
            self.storage.save_state(match_id, payload, log_history=changed)
            payload["storage"] = {
                "persistent": True, "mode": "sqlite",
                "db_path": self.storage.db_path,
                "redis_status": self.storage.redis_status,
                "history_logged": changed,
            }
        except Exception as exc:
            payload["storage"] = {"persistent": False, "mode": "memory",
                                  "error": str(exc)}

    def _dict_to_candidate(self, raw: Dict[str, Any]) -> BetCandidate:
        phase = _norm_phase(raw.get("phase"))
        odds = float(raw["odds"])
        opposite = [float(x) for x in raw.get("opposite_odds", [])
                    if isinstance(x, (int, float)) and x > 1.0]
        # Calibration: p engine là p thô, kéo về thị trường devig theo alpha pha.
        p_raw = float(raw["p_calibrated"])
        p_market = devig_odds(odds, opposite)
        alpha = alpha_for_phase(phase)
        p_cal = calibrate(p_raw, p_market, alpha=alpha)
        p_secondary = raw.get("p_secondary_model")
        if p_secondary is not None:
            p_secondary = calibrate(float(p_secondary), p_market, alpha=alpha)
        opening = raw.get("opening_odds")
        shock = raw.get("lineup_shock")
        return BetCandidate(
            market_group=raw["market_group"],
            period=raw["period"],
            selection=raw["selection"],
            odds=odds,
            opposite_odds=opposite,
            # Thiếu opening odds thật thì None, không bịa odds ổn định.
            opening_odds=float(opening) if opening else None,
            p_calibrated=p_cal,
            p_secondary_model=p_secondary,
            phase=phase,
            has_lineup=bool(raw.get("has_lineup", False)),
            # Thiếu shock thật: 0.05 để không tự cộng điểm XI nguyên vẹn.
            lineup_shock=float(shock) if shock is not None else 0.05,
            context_matched=bool(raw.get("context_matched", False)),
            is_quarter_line=bool(raw.get("is_quarter_line", False)),
            conflict_tags=list(raw.get("conflict_tags", [])),
        )

    @staticmethod
    def _engine_ctx(ctx: Dict[str, Any], engine: str) -> Dict[str, Any]:
        """Tách ctx chung thành ctx đúng contract từng engine.

        goals đọc gf/ga/xgf/xga, corners đọc cf/ca (góc), cards đọc
        cf/ca (thẻ) + ff/fa. Cùng tên cf/ca nhưng khác nghĩa nên cards
        phải lấy từ khóa thẻ riêng (cpf/cpa, cards_for/cards_against,
        cardPointsFor/cardPointsAgainst); không có thì bỏ cf/ca để
        engine dùng mặc định giải, tuyệt đối không mượn số góc.
        """
        out = deepcopy(ctx)
        if engine != "cards":
            return out
        for side in ("home", "away"):
            team = out.get(side)
            if not isinstance(team, dict):
                continue
            for layer_name in ("season", "venue", "recent"):
                layer = team.get(layer_name)
                if not isinstance(layer, dict):
                    continue
                card_for = next((layer[k] for k in (
                    "cpf", "cards_for", "card_points_for", "cardsFor",
                    "cardPointsFor") if layer.get(k) is not None), None)
                card_against = next((layer[k] for k in (
                    "cpa", "cards_against", "card_points_against",
                    "cardsAgainst", "cardPointsAgainst")
                    if layer.get(k) is not None), None)
                if card_for is not None:
                    layer["cf"] = card_for
                else:
                    layer.pop("cf", None)
                if card_against is not None:
                    layer["ca"] = card_against
                else:
                    layer.pop("ca", None)
        return out

    def _should_keep_previous_picks(
        self,
        prev_picks: List[Dict[str, Any]],
        new_picks: List[Dict[str, Any]],
        phase: str,
    ) -> bool:
        """Giữ kèo cũ hay cập nhật kèo mới.

        - HALF_TIME: luôn làm mới theo diễn biến thực tế H1.
        - IN_PLAY / LINEUP_CONFIRMED: chỉ đổi nếu kèo mới vượt trội rõ
          rệt (>= min_switch_delta) hoặc kèo cũ đã hết hiệu lực (sang
          H2 thì phải bỏ kèo H1).
        """
        if not prev_picks:
            return False
        if not new_picks:
            return True
        if phase == "HALF_TIME":
            return False
        if phase in ("IN_PLAY", "HALF_TIME"):
            if any(p.get("period") == "H1" for p in prev_picks):
                return False
        prev_top_score = float(prev_picks[0].get("confidence_score", 0.0))
        new_top_score = float(new_picks[0].get("confidence_score", 0.0))
        # Giữ nguyên kèo cũ nếu kèo mới không cao hơn đáng kể.
        return (new_top_score - prev_top_score) < self.min_switch_delta

    def _build_ui_status(
        self,
        phase: str,
        minute: int,
        is_odds_suspended: bool,
        used_fallback: bool,
    ) -> Dict[str, Any]:
        """Thông báo trạng thái ngắn gọn cho khung DỰ ĐOÁN CỦA MUSE."""
        if phase == "EARLY":
            return {
                "is_updating": False,
                "status_label": "Dự đoán sớm",
                "note": "Phân tích từ dữ liệu phong độ, xG, trọng tài và "
                        "thời tiết trước trận.",
            }
        if phase == "LINEUP_CONFIRMED":
            return {
                "is_updating": False,
                "status_label": "Đã chốt đội hình",
                "note": "Đã cập nhật đội hình ra sân chính thức và biến "
                        "động tỷ lệ sát giờ.",
            }
        if phase == "HALF_TIME":
            return {
                "is_updating": False,
                "status_label": "Kèo Hiệp 2 (HT)",
                "note": "Đã tính toán lại toàn bộ thế trận từ thống kê "
                        "thực tế Hiệp 1.",
            }
        # phase == "IN_PLAY"
        if is_odds_suspended or used_fallback:
            return {
                "is_updating": True,
                "status_label": f"Đang đá · {minute}' · Đang cập nhật",
                "note": "Đang chờ giá kèo mới sau tình huống trên sân — "
                        "giữ nguyên kèo lợi thế gần nhất.",
            }
        return {
            "is_updating": False,
            "status_label": f"Đang đá · {minute}' · Live",
            "note": "Kèo đang được theo dõi trực tiếp theo diễn biến trên sân.",
        }

    def run_match(
        self,
        match_id: str,
        ctx: Dict[str, Any],
        odds_feed: Optional[List[Dict[str, Any]]] = None,
        is_odds_suspended: bool = False,
    ) -> Dict[str, Any]:
        """Chạy toàn bộ pipeline cho 1 trận, trả JSON chuẩn cho Frontend."""
        ctx = dict(ctx or {})
        phase = _norm_phase(ctx.get("phase"))
        ctx["phase"] = phase
        live = ctx.get("live") or {}
        minute = int(live.get("minute", 0) or 0)
        score_str = f"{live.get('home_score', 0)}-{live.get('away_score', 0)}"

        prev_state = self._load_prev_state(match_id)
        prev_picks: List[Dict[str, Any]] = deepcopy(
            prev_state.get("top_picks", []))

        # Không lùi pha: giữ payload pha muộn hơn đã lưu.
        prev_phase = prev_state.get("phase")
        if prev_phase and _PHASE_ORDER.get(prev_phase, 0) > \
                _PHASE_ORDER.get(phase, 0):
            kept = deepcopy(prev_state)
            kept["ui_status"] = {
                "is_updating": True,
                "status_label": "Đang cập nhật",
                "note": f"Không lùi pha {prev_phase} -> {phase}; giữ kèo "
                        "pha hiện tại.",
            }
            return kept

        # Tự dọn kèo Hiệp 1: phút 43+ hoặc nghỉ giữa hiệp thì kèo H1 hết hạn.
        if minute >= 43 or phase == "HALF_TIME":
            prev_picks = [p for p in prev_picks if p.get("period") != "H1"]

        # 1. Nhà cái tạm khóa kèo / odds rỗng -> Stale-While-Revalidate:
        # giữ top_picks gần nhất, không bao giờ trống khung khi đã có kèo.
        if is_odds_suspended or not odds_feed:
            ui_status = self._build_ui_status(
                phase, minute, is_odds_suspended=True, used_fallback=True)
            if not prev_picks:
                ui_status = dict(ui_status)
                ui_status["note"] = (
                    "Chưa có kèo nào được tính cho trận này và odds đang "
                    "khóa/rỗng — chờ odds mở lại, không bịa kèo.")
            return {
                "match_id": match_id,
                "phase": phase,
                "minute": minute,
                "score": score_str,
                "updated_at": prev_state.get(
                    "updated_at", datetime.now(timezone.utc).isoformat()),
                "odds_suspended": True,
                "ui_status": ui_status,
                "top_picks": prev_picks,
                "engines_meta": prev_state.get("engines_meta", {}),
                "storage": {
                    "persistent": self.storage is not None,
                    "mode": "sqlite" if self.storage else "memory",
                },
            }

        # 2. Chạy độc lập cả 3 Engine.
        g_cfg = self.lgb_configs.get("goals", {})
        c_cfg = self.lgb_configs.get("corners", {})
        k_cfg = self.lgb_configs.get("cards", {})
        goals_out = run_goals_engine(
            self._engine_ctx(ctx, "goals"), odds_feed,
            g_cfg.get("model_path"), g_cfg.get("schema_path"))
        corners_out = run_corners_engine(
            self._engine_ctx(ctx, "corners"), odds_feed,
            c_cfg.get("model_path"), c_cfg.get("schema_path"))
        cards_out = run_cards_engine(
            self._engine_ctx(ctx, "cards"), odds_feed,
            k_cfg.get("model_path"), k_cfg.get("schema_path"))

        # 3. Gom candidate từ 3 Engine, calibration, chấm Top 1-2 không xung đột.
        raw_candidates: List[Dict[str, Any]] = []
        for engine_name, out in (("goals", goals_out),
                                 ("corners", corners_out),
                                 ("cards", cards_out)):
            for cand in out.get("candidates", []):
                odds = cand.get("odds")
                p_raw = cand.get("p_calibrated")
                if not isinstance(odds, (int, float)) or odds <= 1.0:
                    continue
                if not isinstance(p_raw, (int, float)) \
                        or not 0.0 < float(p_raw) < 1.0:
                    continue
                tagged = dict(cand)
                tagged["_engine"] = engine_name
                raw_candidates.append(tagged)

        candidate_objs = [self._dict_to_candidate(item)
                          for item in raw_candidates]
        new_picks = select_top_picks(candidate_objs, max_picks=self.max_picks)

        # Gắn engine nguồn + pha sinh kèo + chuỗi calibration vào pick.
        by_key = {}
        for raw, obj in zip(raw_candidates, candidate_objs):
            key = (obj.market_group, obj.period, obj.selection, obj.odds)
            by_key.setdefault(key, (raw, obj))
        for pick in new_picks:
            pick["source_phase"] = phase
            found = by_key.get((pick["market_group"], pick["period"],
                                pick["selection"], pick["odds"]))
            if found:
                raw, obj = found
                pick["engine"] = raw["_engine"]
                pick["p_raw_model"] = round(float(raw["p_calibrated"]), 4)
                pick["alpha"] = alpha_for_phase(phase)
                pick["p_calibrated"] = round(obj.p_calibrated, 4)

        # 4. Chống nhảy kèo liên tục khi đang đá live (min_switch_delta).
        used_fallback = False
        if self._should_keep_previous_picks(prev_picks, new_picks, phase):
            final_picks = prev_picks
            used_fallback = True
        else:
            final_picks = new_picks

        now_iso = datetime.now(timezone.utc).isoformat()
        engines_meta = {
            "goals": {"mode": goals_out["model_mode"], "mu": goals_out["mu"],
                      "notes": goals_out.get("notes", []),
                      "candidates": len(goals_out.get("candidates", []))},
            "corners": {"mode": corners_out["model_mode"],
                        "mu": corners_out["mu"],
                        "notes": corners_out.get("notes", []),
                        "candidates": len(corners_out.get("candidates", []))},
            "cards": {"mode": cards_out["model_mode"], "mu": cards_out["mu"],
                      "notes": cards_out.get("notes", []),
                      "candidates": len(cards_out.get("candidates", []))},
            "total_candidates_evaluated": len(candidate_objs),
        }
        ui_status = self._build_ui_status(
            phase, minute, is_odds_suspended=False,
            used_fallback=used_fallback)
        result_payload = {
            "match_id": match_id,
            "phase": phase,
            "minute": minute,
            "score": score_str,
            "updated_at": now_iso,
            "odds_suspended": False,
            "kept_previous_picks": used_fallback,
            "ui_status": ui_status,
            "top_picks": final_picks,
            "engines_meta": engines_meta,
        }
        # Cập nhật cache + lưu bền vững nếu có kèo hợp lệ. Kèo rỗng
        # không ghi đè kèo tốt đã lưu (SWR sau restart còn kèo mà giữ).
        if final_picks:
            self._persist_state(match_id, result_payload, prev_state)
        return result_payload


# ==============================================================================
# DEMO CHẠY THỬ TOÀN LUỒNG (CÓ ĐỘI HÌNH -> ĐANG ĐÁ BỊ KHÓA ODDS PHÚT 14)
# Chạy: python3 -m src.pipeline   (từ gốc muse-prediction-engine)
# ==============================================================================
if __name__ == "__main__":
    pipeline = MusePredictionPipeline(max_picks=2)
    base_ctx = {
        "phase": "LINEUP_CONFIRMED",
        "league": {
            "home_goals": 1.52, "away_goals": 1.22,
            "home_corners": 5.4, "away_corners": 4.4, "crosses": 18.0,
            "shots_blocked": 3.3,
            "home_cards": 1.85, "away_cards": 2.05, "fouls": 11.0,
        },
        "home": {
            "season": {"gf": 1.75, "ga": 1.10, "xgf": 1.82, "xga": 1.05,
                       "cf": 5.8, "ca": 4.2, "ff": 11.5, "n": 22},
            "venue": {"gf": 2.00, "ga": 0.90, "xgf": 2.05, "xga": 0.92,
                      "cf": 6.4, "ca": 3.9, "ff": 11.2, "n": 11},
            "recent": {"gf": 1.80, "ga": 1.00, "xgf": 1.90, "xga": 0.95,
                       "cf": 6.2, "ca": 4.0, "ff": 12.4, "n": 5},
            "elo": 1640.0, "possession": 58.0, "ppda": 9.4,
            "xi_corner_boost": 0.75, "xi_card_risk": 0.60,
        },
        "away": {
            "season": {"gf": 1.15, "ga": 1.55, "xgf": 1.10, "xga": 1.60,
                       "cf": 4.5, "ca": 5.3, "ff": 12.6, "n": 22},
            "venue": {"gf": 0.95, "ga": 1.75, "xgf": 0.92, "xga": 1.78,
                      "cf": 4.1, "ca": 5.7, "ff": 13.1, "n": 11},
            "recent": {"gf": 1.00, "ga": 1.60, "xgf": 1.05, "xga": 1.65,
                       "cf": 4.3, "ca": 5.5, "ff": 13.5, "n": 5},
            "elo": 1510.0, "possession": 42.0, "ppda": 12.1,
            "xi_corner_boost": 0.55, "xi_card_risk": 0.72,
        },
        "referee": {"avg_cards": 4.4, "avg_fouls": 23.5, "n": 18},
        "weather": {"rain": True, "wind_kmh": 17.0, "bad_weather": True},
        "market": {"total_goals_line": 2.5, "goal_hdc_line": -0.75,
                   "total_corners_line": 9.5, "total_cards_line": 4.5},
    }
    sample_odds = [
        {"market_group": "CORNERS", "sub_type": "CORNERS_OU", "period": "FT",
         "side": "OVER", "line": 9.5, "selection_name": "Tài Góc 9.5 Cả Trận",
         "odds": 1.88, "opposite_odds": [1.92], "opening_odds": 1.95},
        {"market_group": "HDC", "sub_type": "HDC", "period": "FT",
         "side": "HOME", "line": -0.75,
         "selection_name": "Norwich chấp -0.75 Cả Trận",
         "odds": 1.92, "opposite_odds": [1.90], "opening_odds": 2.00},
        {"market_group": "CARDS", "sub_type": "CARDS_OU", "period": "FT",
         "side": "OVER", "line": 4.5, "selection_name": "Tài Thẻ 4.5 Cả Trận",
         "odds": 1.94, "opposite_odds": [1.86], "opening_odds": 1.96},
    ]
    # Bước 1: chạy lúc có đội hình trước trận.
    res_lineup = pipeline.run_match("norwich_lincoln", base_ctx, sample_odds)
    print("=== 1. TRƯỚC TRẬN (CÓ ĐỘI HÌNH) ===")
    print(json.dumps(res_lineup["top_picks"], ensure_ascii=False, indent=2))
    # Bước 2: phút 14 đang đá, nhà cái tạm khóa kèo -> UI vẫn giữ kèo cũ.
    live_ctx = {**base_ctx, "phase": "IN_PLAY",
                "live": {"minute": 14, "home_score": 0, "away_score": 0}}
    res_live = pipeline.run_match("norwich_lincoln", live_ctx, odds_feed=None,
                                  is_odds_suspended=True)
    print("\n=== 2. PHÚT 14 BỊ KHÓA ODDS (UI VẪN GIỮ KÈO TÍN NHẤT) ===")
    print(json.dumps({"ui_status": res_live["ui_status"],
                      "odds_suspended": res_live["odds_suspended"],
                      "top_picks": res_live["top_picks"]},
                     ensure_ascii=False, indent=2))
