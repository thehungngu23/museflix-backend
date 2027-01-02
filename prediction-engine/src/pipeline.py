"""Pipeline tích hợp: collectors -> derived -> 3 Engine độc lập ->
calibration -> ranker.

Lane B 01/01/2027 bổ sung/nối dữ kiện thật còn thiếu:
- derived (collectors.derived): Elo động team_ratings khi cấp
  rating_store (seed BXH/phong độ + prior mùa trước + FINISHED qua
  DataBooster), không cấp thì Elo tự tính last10 như cũ; H2H decay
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

from .collectors.derived import (apply_elo, apply_odds_history,
                                  enrich_context, enrich_slate,
                                  xg_from_enriched_statistics)
from .collectors.pre_match_api import load_snapshot
from .adapter import MARKET_MAP as _MARKET_MAP
from .adapter import apply_rating_store as _apply_rating_store
from .adapter import normalize_selection as _selection
from .core.confidence_scorer import devig_odds
from .core.devig import PHASE_ALPHA, alpha_for_phase, calibrate
from .core.ranker import rank_candidates, rank_slate
from .engines import cards_engine, corners_engine, goals_engine
from .engines.cards_engine import run_cards_engine
from .engines.corners_engine import run_corners_engine
from .engines.goals_engine import run_goals_engine
from .storage import PredictionStorage

ENGINES = (goals_engine, corners_engine, cards_engine)
_DEFAULT_BOOSTER = None


def _boost_referee(ctx, booster=None):
    """Bắt buộc trước CardsEngine mọi đường: DataBooster gắn tên +
    stats trọng tài (finished ledger/Supabase referee_stats/
    data/referees.json). Booster lỗi không làm vỡ evaluate nhưng
    missing referee_stats vẫn ghi thật ở inventory/_ctx_missing."""
    global _DEFAULT_BOOSTER
    try:
        if booster is None:
            if _DEFAULT_BOOSTER is None:
                from .collectors.data_booster import DataBooster
                _DEFAULT_BOOSTER = DataBooster()
            booster = _DEFAULT_BOOSTER
        return booster.boost_context(ctx)
    except Exception:
        return ctx

# Market map/selection normalization: src/adapter.py (MARKET_MAP,
# normalize_selection) — pipeline không tự dịch tên nhà cái nữa.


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
        if forecast.mu_home_h1 is None or forecast.mu_away_h1 is None:
            return None  # thiếu HT thật: không định giá H2 bịa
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
    # xG H1 thật nếu nguồn cấp; 0.0 là số thật, không dùng `or`.
    for side in ("home", "away"):
        v = num(src, side, "xg")
        if v is None:
            v = num(stats, side, "xg")
        if v is not None:
            out[f"h1_{side}_xg"] = v
    # Enriched FotMob/365 [{name,home,away}]: HT thì là xG H1, đang đá
    # là xG live tích luỹ (home_xg/away_xg); thiếu xG thật mới
    # estimated từ shots_on_target+big_chances, gắn cờ rõ.
    raw_info = ctx.raw_info or {}
    for cand in (raw_info.get("statistics"),
                 (raw_info.get("supplement") or {}).get("statistics")
                 if isinstance(raw_info.get("supplement"), dict) else None,
                 live.get("statistics")):
        meta = xg_from_enriched_statistics(cand)
        if not meta:
            continue
        for side in ("home", "away"):
            key = f"h1_{side}_xg" if state == "HALF_TIME" else f"{side}_xg"
            if meta.get(side + "_xg") is not None and key not in out:
                out[key] = meta[side + "_xg"]
        if meta.get("estimated"):
            out["xg_estimated"] = True
            out["xg_source"] = meta.get("source")
        break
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
                "rest_days": shock.get("rest_days"),
                "fatigue_factor": shock.get("fatigue_factor")}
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
            elif fallback.get(name, {}).get("xgf") is not None or \
                    fallback.get(name, {}).get("xga") is not None:
                for k in ("xgf", "xga", "xg_source", "xg_estimated",
                          "xgf_estimated", "xga_estimated"):
                    if fallback[name].get(k) is not None:
                        base[name][k] = fallback[name][k]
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


def _conflict_tags(kind, sel, line):
    """Tag hướng kèo khớp _OPPOSITE_TAGS của ranker (Top1-2 không
    mâu thuẫn). Chỉ gắn khi hướng rõ; chấp được chấp (line>0) không
    khẳng định đội mạnh hơn."""
    if kind == "OU":
        return ["OVER_GOALS"] if sel == "over" else ["UNDER_GOALS"]
    if kind == "CORNER_OU":
        return ["OVER_CORNERS"] if sel == "over" else ["UNDER_CORNERS"]
    if kind == "CARD_OU":
        return ["OVER_CARDS"] if sel == "over" else ["UNDER_CARDS"]
    if kind == "BTTS":
        return ["BTTS_YES"] if sel == "yes" else ["BTTS_NO"]
    if kind in ("1X2", "HDC") and sel in ("home", "away") \
            and (line is None or line <= 0):
        return ["HOME_WIN"] if sel == "home" else ["AWAY_WIN"]
    if kind == "CORNER_HDC" and sel in ("home", "away") \
            and (line is None or line <= 0):
        return ["HOME_MORE_CORNERS"] if sel == "home" \
            else ["AWAY_MORE_CORNERS"]
    return []


def _candidate_universe(ctx, candidates, forecasts, state):
    """Universe thật từ payload: đếm line/market có giá, market chưa
    map, engine bị fail-closed; hụt target 50 thì cảnh báo rõ."""
    from collections import Counter
    market_ids = Counter(m.id for m in ctx.markets())
    unmapped = sorted(mid for mid in market_ids if mid not in _MARKET_MAP)
    live_missing = {name: list(getattr(f, "live_missing", []) or [])
                    for name, f in forecasts.items()
                    if getattr(f, "live_missing", None)}
    preferred_odd_count = sum(
        1 for c in candidates if c["odd"] >= 1.8)
    target = 50
    warning = None
    if len(candidates) < target:
        warning = (
            "Candidate universe hụt: %d/%d candidate/trận (pool xét "
            "chọn: %d; odd ưu tiên >=1.8: %d, market trong payload: "
            "%s%s). Payload hiện tại chỉ có từng này line thật; không "
            "bịa alt-line. Cần ladder alt-line/H2/DC/BTTS-H1 thật từ "
            "backend sau redeploy để đạt ~%d." % (
                len(candidates), target, len(candidates),
                preferred_odd_count, ", ".join(sorted(market_ids)),
                ("; market chưa map: " + ", ".join(unmapped))
                if unmapped else "", target))
    return {"candidate_count": len(candidates),
            "eligible_count": len(candidates),
            "bookmakers": sorted({c.get("bookmaker") for c in candidates
                                   if c.get("bookmaker")}),
            "bookmaker_count": len({c.get("bookmaker")
                                     for c in candidates
                                     if c.get("bookmaker")}),
            "preferred_odd": 1.8,
            "preferred_odd_count": preferred_odd_count,
            "min_odd_filter_enabled": False,
            "candidates_target": target,
            "shortfall": max(0, target - len(candidates)),
            "markets_in_payload": dict(market_ids),
            "unmapped_markets": unmapped,
            "live_missing_by_engine": live_missing,
            "warning": warning}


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
        # Fail-closed live/HT (lane D P0-1): engine thiếu dữ kiện HT/
        # live thật thì không sinh candidate của engine đó ở mọi period
        # (FT/H2 đều phụ thuộc base count đã đá). Period H1 ở HT cũng
        # đóng cứng kể cả khi payload còn giá H1 cũ.
        if getattr(f, "live_missing", None):
            continue
        if period == "H1" and state == "HALF_TIME":
            continue
        entries = [(m, ln) for m in markets for ln in m.lines if ln.odd]
        # Devig theo cặp line: OU/HDC cặp theo |line|, 1X2/DC/BTTS cả
        # nhóm. Không tách theo bookmaker: payload H2 mỗi cửa một nhà
        # cái khác nhau, tách ra làm overround=1/odd -> p_market=1.
        # Overround tính từ giá tốt nhất mỗi cửa trong cặp.
        groups = {}
        groups_book = {}
        for m, ln in entries:
            if kind.endswith(("OU", "HDC")) and ln.line is not None:
                key = round(abs(ln.line), 2)
            else:
                key = None
            sel0 = _selection(ctx, market_id, ln.selection)
            slot = groups.setdefault(key, {})
            if sel0 and (sel0 not in slot or ln.odd > slot[sel0]):
                slot[sel0] = ln.odd
            # odds-lane: devig theo cap CUNG nha cai khi co du cua;
            # thieu moi fallback gia tot nhat thi truong.
            bkey = (key, (ln.bookmaker or m.bookmaker or "").lower())
            bslot = groups_book.setdefault(bkey, {})
            if sel0 and (sel0 not in bslot or ln.odd > bslot[sel0]):
                bslot[sel0] = ln.odd
        main_abs = None
        for m, ln in entries:
            if ln.is_main and ln.line is not None:
                main_abs = abs(ln.line)
                break
        for (m, ln) in entries:
            sel = _selection(ctx, market_id, ln.selection)
            if sel is None:
                continue
            # odds-lane: moi nha cai 1 candidate, khong dedupe mat
            # gia nha khac cung line (truoc day chi giu nha dau tien).
            dedupe = (market_id, sel, ln.line,
                      (ln.bookmaker or m.bookmaker or "").lower())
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
            book_pair = groups_book.get(
                (key, (ln.bookmaker or m.bookmaker or "").lower())) or {}
            # Cap cung nha chi dung khi du cua (1X2/DC 3, con lai 2);
            # thieu cua thi devig bang gia tot nhat thi truong nhu cu,
            # tranh overround hut (snapshot H2 moi market 1 value).
            _need = 3 if kind in ("1X2", "DC") else 2
            best_pair = book_pair if len(book_pair) >= _need else (
                groups.get(key) or {sel: ln.odd})
            overround = ln.overround if ln.overround and \
                len(best_pair) >= _need else \
                sum(1.0 / o for o in best_pair.values()) or 1.0
            if len(best_pair) < _need or overround < 0.90:
                # Alt-line một phía/thiếu cửa: chuẩn hoá cho
                # p_market=1.0 (Villa -1 H1 @9.5 p_raw 10% -> 94%).
                # Không devig được thì p_market = implied thô 1/odd.
                overround = 1.0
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
                # Mu thị trường thật suy từ line OU; market khác không
                # có mu tổng tương đương thì None, trace không ghi 0.00.
                "mu_market": abs(ln.line) if kind.endswith("OU")
                and ln.line is not None else None,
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
                "stale_known": m.age_sec is not None,
                "conflict_tags": _conflict_tags(kind, sel, ln.line),
                "pricing_note": "H2 mu=FT-H1 approx" if period == "H2"
                else None,
                "p_secondary_model": p_secondary,
                "opposite_odds": opposite,
                "missing": list((ctx.inventory or {}).get("missing", [])),
                "missing_fields": list(
                    (ctx.inventory or {}).get("missing", [])),
            })
    return out, forecasts


def _has_corners_matchcontext(ctx):
    """Góc thật cf+ca cả hai đội (layers hoặc flat), lane nhãn L1/L2."""
    for side in ("home", "away"):
        team = (ctx.teams or {}).get(side) or {}
        stats = team.get("stats")
        flat = getattr(stats, "flat", {}) or {}
        layers = flat.get("layers") or {}
        ok = any(
            _avg(src, "cornersFor") is not None
            and _avg(src, "cornersAgainst") is not None
            for src in layers.values() if isinstance(src, dict))
        if not ok:
            ok = (flat.get("avgCorners") is not None
                  and flat.get("avgCornersAgainst") is not None)
        if not ok:
            corner_layers = team.get("corner_layers") or {}
            ok = any(isinstance(v, dict) and v.get("cf") is not None
                     and v.get("ca") is not None
                     for v in corner_layers.values())
        if not ok:
            return False
    return True


def _elo_diff_of(ctx):
    """Elo home-away từ ctx dict production; thiếu một phía -> None."""
    elo = ctx.get("elo") or {}
    h = elo.get("home", (ctx.get("home") or {}).get("elo")
                if isinstance(ctx.get("home"), dict) else None)
    a = elo.get("away", (ctx.get("away") or {}).get("elo")
                if isinstance(ctx.get("away"), dict) else None)
    try:
        return float(h) - float(a) if h is not None and a is not None \
            else None
    except (TypeError, ValueError):
        return None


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
        "has_corners": _has_corners_matchcontext(ctx),
        "has_weather": bool(ctx.weather),
        "has_referee": bool((ctx.referee or {}).get("stats")),
        "lineup_confirmed": bool(lineup.get("official")),
        "official_lineup": bool(lineup.get("official")),
        # Lineup Shock derived thật (featured vắng mặt); thiếu nguồn -> None
        "lineup_shock": max(shock_vals) if shock_vals else None,
        "xg_h1": live.get("h1_home_xg"),
        "shots_in_box_h1": None,  # nguồn chưa cấp, fail-closed
        "corners_h1": (live.get("ht_home_corners") or 0)
        + (live.get("ht_away_corners") or 0)
        if live.get("ht_home_corners") is not None else None,
        # Cổng Tài thẻ ranker: Elo diff + thẻ/tỉ số H1 thật.
        "elo_diff": ((ctx.elo or {}).get("home")
                     - (ctx.elo or {}).get("away"))
        if (ctx.elo or {}).get("home") is not None
        and (ctx.elo or {}).get("away") is not None else None,
        "cards_h1": (live.get("ht_home_cards") or 0)
        + (live.get("ht_away_cards") or 0)
        if live.get("ht_home_cards") is not None
        and live.get("ht_away_cards") is not None else None,
        "ht_home_score": live.get("ht_home_score"),
        "ht_away_score": live.get("ht_away_score"),
    }


def _match_context(ctx, state, forecasts):
    live = _live_ctx(ctx, state)
    missing = list((ctx.inventory or {}).get("missing", []))
    # Thiếu live/HT thật ghi vào missing_fields để trace/gate nói đúng.
    for name, f in forecasts.items():
        for field in getattr(f, "live_missing", []) or []:
            missing.append("live.%s.%s" % (name, field))
    return {"match_id": ctx.fixture_id, "phase": state,
            "minute": live.get("minute"),
            "home": ctx.home, "away": ctx.away,
            "league": ctx.league, "league_name": ctx.league_name,
            "competition": (ctx.derived or {}).get("competition"),
            "official_lineup": bool((ctx.lineup or {}).get("official")),
            "script_tag": forecasts["goals"].script_tag,
            "engine_script_tags": {n: f.script_tag
                                   for n, f in forecasts.items()},
            "missing": missing, "missing_fields": missing,
            **_score_context(ctx, state)}


def predict_context(ctx, state="EARLY", config=None, rating_store=None,
                    booster=None):
    if rating_store is not None and not ctx.elo:
        apply_elo([ctx], rating_store=rating_store)
    _boost_referee(ctx, booster)
    if not ctx.derived:
        enrich_context(ctx)
    candidates, forecasts = build_candidates(ctx, state)
    context = _match_context(ctx, state, forecasts)
    result = rank_candidates(candidates, context, config)
    universe = _candidate_universe(ctx, candidates, forecasts, state)
    result["candidate_universe"] = universe
    result["warnings"] = [universe["warning"]] if universe["warning"] else []
    if universe["live_missing_by_engine"]:
        result["warnings"].append(
            "Fail-closed live/HT: engine thiếu dữ kiện thật %s; "
            "candidate của engine đó bị loại, không bịa 0-0. Giữ kèo "
            "cũ SWR ở lớp pipeline nếu đã có." % universe["live_missing_by_engine"])
    result["home"], result["away"] = ctx.home, ctx.away
    result["candidate_count"] = len(candidates)
    result["derived"] = ctx.derived
    result["elo"] = ctx.elo
    result["referee"] = ctx.referee
    result["engines"] = {
        name: {"mu_home_ft": round(f.mu_home_ft, 3),
               "mu_away_ft": round(f.mu_away_ft, 3),
               "mu_home_h1": round(f.mu_home_h1, 3)
               if f.mu_home_h1 is not None else None,
               "mu_away_h1": round(f.mu_away_h1, 3)
               if f.mu_away_h1 is not None else None,
               "script_tag": f.script_tag,
               "live_missing": list(getattr(f, "live_missing", []) or []),
               "notes": list(getattr(f, "notes", []))}
        for name, f in forecasts.items()}
    return result


def predict_snapshot(path, state="EARLY", config=None,
                     odds_history_path=None, rating_store=None,
                     booster=None):
    ctxs = load_snapshot(path, state=state)
    from pathlib import Path
    hist = Path(odds_history_path) if odds_history_path else \
        Path(path).parent / "odds-history.jsonl"
    history_info = apply_odds_history(ctxs, hist) if hist.exists() else None
    enrich_slate(ctxs, rating_store=rating_store)
    for ctx in ctxs:
        _boost_referee(ctx, booster)
    matches, universes = [], {}
    for ctx in ctxs:
        candidates, forecasts = build_candidates(ctx, state)
        universes[ctx.fixture_id] = _candidate_universe(
            ctx, candidates, forecasts, state)
        matches.append({"context": _match_context(ctx, state, forecasts),
                        "candidates": candidates})
    slate = rank_slate(matches, config)
    by_id = {m["context"]["match_id"]: m["context"] for m in matches}
    for r in slate.get("results", []):
        ctx = by_id.get(r.get("match_id")) or {}
        r["home"], r["away"] = ctx.get("home"), ctx.get("away")
        universe = universes.get(r.get("match_id"))
        if universe:
            r["candidate_universe"] = universe
            r["warnings"] = [universe["warning"]] \
                if universe["warning"] else []
    slate["odds_history"] = history_info
    slate["candidate_universe_warnings"] = [
        u["warning"] for u in universes.values() if u["warning"]]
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
# 2. Chống nhảy kèo gây nhiễu (min_switch_delta=4.5) CHỈ trong cùng
#    pha IN_PLAY: kèo mới chỉ thay kèo cũ khi Confidence Score cao
#    hơn ít nhất 4.5 điểm. Chuyển pha (đặc biệt EARLY ->
#    LINEUP_CONFIRMED khi lộ đội hình) và HALF_TIME luôn làm mới ngay,
#    không so điểm xuyên pha giữ lại kèo cũ đã tụt vì thiếu trụ cột
#    (lỗi 2, Sếp chốt 23:23).
# 3. Tự dọn kèo Hiệp 1 CHỈ khi đã có kèo thay thế: từ phút 43/HT,
#    kèo period=H1 cũ bị gỡ khi new_picks FT/H2 tính xong (hoặc khi
#    còn kèo FT cũ giữ khung). Nếu cả Top đều là H1 và odds đang khóa
#    chờ lên kèo H2 thì giữ nguyên hiển thị kèm nhãn "Hết hiệp 1 —
#    Đang chốt kèo Hiệp 2" + cờ settled, tuyệt đối không xóa trước
#    làm khung trống đúng lúc nghỉ giữa hiệp (lỗi 1, Sếp chốt 23:23).
#
# Sửa khi nối hệ (ghi rõ, không đổi lõi Sếp):
# - Smart quotes -> quotes Python chuẩn.
# - opening_odds thiếu để None (bản gốc float(get(..., odds)) bịa odds
#   ổn định -> S_market +8 oan); p_secondary_model thiếu để None.
# - p_calibrated của 3 engine là xác suất model thô: pipeline calibration
#   alpha theo pha (EARLY 0.40/LINEUP 0.45/IN_PLAY 0.50/HT 0.55, kéo về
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
# - Lane D: run_match đi qua ranker utility duy nhất như
#   predict_context/predict_snapshot (odd>=1.8 điểm cộng ưu tiên trong
#   S_market, không chặn cứng; shrinkage, Conflict Filter script_tag
#   thật, HT/IN_PLAY fail-closed SWR).
#   rank_candidates là đường chọn kèo duy nhất; select_top_picks
#   chỉ là wrapper tương thích trong ranker, pipeline không gọi.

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
        rating_store: Any = None,
        booster: Any = None,
    ):
        self.booster = booster
        # Elo động production (team_ratings): api.create_app cấp store
        # dùng chung DB/Supabase với storage; run_match nhận override
        # từng lượt. Không store -> elo chỉ từ payload, thiếu ghi thật.
        self.rating_store = rating_store
        self.max_picks = max_picks
        # Trong cùng pha IN_PLAY, kèo mới phải vượt kèo cũ ít nhất
        # min_switch_delta điểm mới đổi (chống nhấp nháy live). Delta
        # này không áp khi chuyển pha: đội hình chính thức lộ ra là
        # thông tin mới, phải chấm lại và đổi kèo ngay nếu thứ hạng đổi.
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
        """State gần nhất: RAM trước, thiếu thì đọc SQLite/Redis (restart).

        RAM chỉ thắng khi có top_picks thật: state rỗng trong RAM
        (legacy/lỗi cũ) không được che state có kèo trong storage.
        """
        cached = self._state_store.get(match_id)
        if cached and cached.get("top_picks"):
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
        """Khóa nhận diện bộ kèo cho pick_history (lỗi 3, Sếp 23:23).

        Chỉ pha + danh tính kèo (market_group/period/selection, theo
        thứ tự rank) mới tính là đổi. Odds KHÔNG nằm trong khóa: worker
        poll IN_PLAY mỗi 60 giây, giá nhảy từng phút mà selection giữ
        nguyên thì vẫn là cùng một kèo — đưa odds vào khóa là mỗi phút
        INSERT thêm một bộ dòng giống hệt, nhân bản ~90 dòng/trận và
        làm sai lệch GET /api/stats/winrate. Confidence/tier/minute/
        score đổi cũng không ghi lịch sử mới; state hiện tại vẫn được
        upsert mỗi lần poll, chỉ pick_history là không nhân bản.
        """
        def _norm(value: Any) -> str:
            return " ".join(str(value or "").split()).casefold()

        return (_norm(phase).upper(), tuple(
            (_norm(p.get("market_group")).upper(),
             _norm(p.get("period")).upper(),
             _norm(p.get("selection"))) for p in picks or []))

    def _persist_state(self, match_id: str, payload: Dict[str, Any],
                       prev_state: Dict[str, Any],
                       log_history: Optional[bool] = None) -> None:
        """Ghi RAM + SQLite/Redis; lỗi storage không làm vỡ dự đoán.

        pick_history chỉ ghi thêm dòng mới khi pha thay đổi (EARLY ->
        LINEUP_CONFIRMED -> IN_PLAY -> HALF_TIME) hoặc selection của
        bộ kèo thay đổi so với lần lưu trước. Poll live mỗi phút với
        cùng selection (dù odds/confidence nhảy) chỉ upsert state,
        log_history=False, không nhân bản lịch sử. SWR giữ kèo cũ qua
        pha mới truyền log_history=False tường minh: cùng bộ kèo chỉ
        đổi nhãn pha/đang-cập-nhật, không phải kèo mới để ghi sổ.
        """
        self._state_store[match_id] = deepcopy(payload)
        if self.storage is None:
            payload["storage"] = {"persistent": False, "mode": "memory"}
            return
        changed = log_history if log_history is not None else \
            self._picks_signature(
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

    @staticmethod
    def _pick_identity(pick: Dict[str, Any]) -> tuple:
        """Khóa nhận diện cùng một cửa kèo giữa hai lần chấm.

        Không dùng odds/score (hai thứ thay đổi mỗi lần chấm); dùng
        market + period + selection + line + side. Selection chuẩn hóa
        khoảng trắng/hoa-thường để nhãn nhà cái đổi nhẹ không làm mất
        dấu vết kèo cũ.
        """
        selection = " ".join(
            str(pick.get("selection") or "").strip().lower().split())
        line = pick.get("line")
        return (
            str(pick.get("market_group") or pick.get("market") or "")
            .strip().upper(),
            str(pick.get("period") or "FT").strip().upper(),
            selection,
            float(line) if isinstance(line, (int, float))
            and not isinstance(line, bool) else None,
            str(pick.get("side") or "").strip().upper(),
        )

    def _pick_switch_decision(
        self,
        prev_picks: List[Dict[str, Any]],
        new_picks: List[Dict[str, Any]],
        phase: str,
        prev_phase: Optional[str] = None,
    ) -> tuple:
        """Quyết định giữ/đổi kèo kèm lý do truy vết được.

        Luật (lỗi 2, Sếp chốt 23:23 01/01/2027): min_switch_delta chỉ
        chống nhấp nháy khi đang ở CÙNG pha IN_PLAY. Chuyển pha là
        thông tin mới (EARLY -> LINEUP_CONFIRMED lộ đội hình, LINEUP
        -> IN_PLAY bóng lăn, -> HALF_TIME có stats H1 thật) nên luôn
        nhận bộ kèo mới, tuyệt đối không so new_top - prev_top xuyên
        pha: kèo A 68 điểm EARLY tụt còn 62 khi thiếu tiền đạo, kèo B
        lên 69 thì phải đổi sang B ngay dù 69 - 68 = 1 < 4.5.
        """
        phase = _norm_phase(phase)
        if prev_phase is None and prev_picks:
            prev_phase = prev_picks[0].get("source_phase")
        prev_phase = _norm_phase(prev_phase) if prev_phase else None
        if not prev_picks:
            return False, "no_previous_picks"
        if not new_picks:
            # SWR: chưa có kèo mới thay thế thì giữ kèo cũ, khung
            # không trống (cơ chế 1), kể cả khi đang chuyển pha.
            return True, "no_new_picks_swr"
        if phase == "HALF_TIME":
            return False, "half_time_refresh"
        if phase == "IN_PLAY" and any(
                p.get("period") == "H1" for p in prev_picks):
            return False, "expired_h1_pick"
        if prev_phase is not None and prev_phase != phase:
            return False, "phase_transition:%s->%s" % (prev_phase, phase)
        if phase != "IN_PLAY":
            # EARLY/LINEUP_CONFIRMED chấm lại là có dữ kiện mới
            # (odds/đội hình sát giờ), không khóa kèo cũ bằng delta.
            return False, "non_live_refresh:%s" % phase
        prev_top = prev_picks[0]
        prev_top_score = float(prev_top.get("confidence_score", 0.0) or 0.0)
        new_top_score = float(
            new_picks[0].get("confidence_score", 0.0) or 0.0)
        # Cùng IN_PLAY nhưng chính kèo cũ đã bị chấm lại tụt mạnh
        # (>= delta) thì điểm cũ là số stale: đổi ngay, không chờ kèo
        # mới vượt điểm cũ đã hết đúng.
        prev_identity = self._pick_identity(prev_top)
        for cand in new_picks:
            if self._pick_identity(cand) != prev_identity:
                continue
            rescored = float(cand.get("confidence_score", 0.0) or 0.0)
            if prev_top_score - rescored >= self.min_switch_delta:
                return False, "prev_pick_rescored_down:%.1f->%.1f" % (
                    prev_top_score, rescored)
            break
        if (new_top_score - prev_top_score) < self.min_switch_delta:
            return True, "min_switch_delta_hold_in_play"
        return False, "new_pick_clearly_better_in_play"

    def _should_keep_previous_picks(
        self,
        prev_picks: List[Dict[str, Any]],
        new_picks: List[Dict[str, Any]],
        phase: str,
        prev_phase: Optional[str] = None,
    ) -> bool:
        """Giữ kèo cũ hay cập nhật kèo mới (xem _pick_switch_decision)."""
        keep, _reason = self._pick_switch_decision(
            prev_picks, new_picks, phase, prev_phase=prev_phase)
        return keep

    def _build_ui_status(
        self,
        phase: str,
        minute: Optional[int],
        is_odds_suspended: bool,
        used_fallback: bool,
        ctx: Optional[Dict[str, Any]] = None,
        fail_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Trạng thái khung DỰ ĐOÁN: chỉ khẳng định dữ kiện thật có mặt
        (lane C P1-2: không nói 'phân tích xG/trọng tài/thời tiết' hay
        'tính lại từ thống kê H1' khi nguồn thiếu)."""
        ctx = ctx or {}
        if fail_reason:
            return {"is_updating": True, "status_label": "Đang cập nhật",
                    "note": fail_reason}
        if phase == "EARLY":
            have = []
            if ctx.get("weather"):
                have.append("thời tiết")
            if (ctx.get("referee") or {}).get("avg_cards") is not None \
                    or (ctx.get("referee") or {}).get("stats"):
                have.append("trọng tài")
            home = ctx.get("home") or {}
            _layers = [home.get(k) or {} for k in ("season", "recent")]
            if any(l.get("xgf") is not None
                   and not l.get("xgf_estimated")
                   and not l.get("xg_estimated") for l in _layers):
                have.append("xG")
            elif any(l.get("xgf") is not None for l in _layers):
                have.append("xG ước tính từ sút trúng đích")
            note = ("Phân tích từ phong độ hai đội"
                    + (", " + ", ".join(have) if have else "")
                    + " trước trận"
                    + ("." if have else
                       " (chưa có xG/trọng tài/thời tiết thật)."))
            return {"is_updating": False, "status_label": "Dự đoán sớm",
                    "note": note}
        if phase == "LINEUP_CONFIRMED":
            # Pha LINEUP một mình không phải XI chính thức (lane
            # nhãn L1/L2): chưa official thì không ghi đã chốt.
            if ctx.get("official_lineup"):
                return {"is_updating": False,
                        "status_label": "Đã chốt đội hình",
                        "note": "Đã cập nhật theo đội hình chính thức "
                                "và giá kèo sát giờ."}
            return {"is_updating": True,
                    "status_label": "Chờ đội hình chính thức",
                    "note": "Chưa có đội hình chính thức; kèo lượt này "
                            "chỉ tham khảo nhẹ tới khi XI về."}
        if phase == "HALF_TIME":
            live = ctx.get("live") or {}
            ht_known = live.get("ht_home_score") is not None \
                or live.get("home_score") is not None
            return {"is_updating": not ht_known,
                    "status_label": "Kèo Hiệp 2 (HT)",
                    "note": ("Đã tính lại từ tỷ số/thống kê Hiệp 1 thật."
                             if ht_known else
                             "Chưa có thống kê Hiệp 1 thật; giữ kèo cũ, "
                             "không bịa HT 0-0.")}
        label_min = f"{minute}'" if minute is not None else "live"
        if is_odds_suspended or used_fallback:
            return {"is_updating": True,
                    "status_label": f"Đang đá · {label_min} · Đang cập nhật",
                    "note": "Đang chờ giá/dữ kiện mới — giữ nguyên kèo "
                            "gần nhất."}
        return {"is_updating": False,
                "status_label": f"Đang đá · {label_min} · Live",
                "note": "Kèo theo dõi trực tiếp theo diễn biến trên sân."}

    @staticmethod
    def _ctx_missing(ctx: Dict[str, Any], phase: str) -> List[str]:
        missing = []
        if not ctx.get("weather"):
            missing.append("weather")
        ref = ctx.get("referee") or {}
        if ref.get("avg_cards") is None and not ref.get("stats"):
            missing.append("referee_stats")
        for side in ("home", "away"):
            team = ctx.get(side) or {}
            _layers = [team.get(k) or {} for k in ("season", "recent")]
            # xG estimated từ avgOnTarget/bigChances ĐÃ vào engine thì
            # không còn "missing" ở payload production; nhãn estimated
            # ghi rõ ở data_quality/ui_status, không giả danh xG thật.
            # (Inventory snapshot vẫn ghi xg_layers missing cho xG thật.)
            if not any(l.get("xgf") is not None for l in _layers):
                missing.append(side + ".xg_layers")
            if team.get("elo") is None and not (ctx.get("elo") or {}).get(side):
                missing.append(side + ".elo")
            # Góc: chỉ missing khi cả season/venue/recent đều không có
            # cf+ca thật (layers FotMob/365/ESPN hoặc ledger Supabase).
            corner_layers = [team.get(k) or {} for k in
                             ("season", "venue", "recent", "recent5")]
            # corner_layers persist/seed (DataBooster) cũng là dữ kiện
            # thật: ctx chỉ mang corner_layers vẫn không missing oan.
            corner_layers += [v for v in
                              (team.get("corner_layers") or {}).values()
                              if isinstance(v, dict)]
            if not any(l.get("cf") is not None and l.get("ca") is not None
                       for l in corner_layers):
                missing.append(side + ".corners")
        return missing

    @staticmethod
    def _data_quality(ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Nhãn nguồn xG/Elo trong payload: thật hay estimated/seed."""
        out: Dict[str, Any] = {"xg": {}, "elo": ctx.get("elo") or {},
                               "referee": ctx.get("referee") or {},
                               "corners": {}}
        for side in ("home", "away"):
            team = ctx.get(side) or {}
            layers = [team.get(k) or {} for k in ("season", "recent")]
            real = next((l for l in layers
                         if l.get("xgf") is not None
                         and not l.get("xgf_estimated")
                         and not l.get("xg_estimated")), None)
            est = next((l for l in layers
                        if l.get("xgf") is not None), None)
            layer = real or est or {}
            out["xg"][side] = {
                "xgf": layer.get("xgf"), "xga": layer.get("xga"),
                "estimated": bool(est and not real),
                "source": layer.get("xg_source") or (
                    "xg-that" if real else None),
            }
            # Layers chuẩn season/venue/recent/recent10/recent5 cf+ca:
            # gộp corner_layers (persist/seed/teamStats) với season/
            # venue/recent/recent5 của ctx, recent10 alias của recent.
            # Trước đây payload production chỉ phơi recent={n,cf} và
            # missing corners dù lịch sử đã có ở nguồn khác.
            raw_layers = team.get("corner_layers") or {}
            canon_layers = {}
            for dst, srcs in (("season", ("season",)),
                              ("venue", ("venue",)),
                              ("recent", ("recent", "recent10")),
                              ("recent10", ("recent10", "recent")),
                              ("recent5", ("recent5",))):
                entry = {}
                for src in srcs:
                    for holder in (team.get(src),
                                   raw_layers.get(src)):
                        if not isinstance(holder, dict):
                            continue
                        for kk in ("n", "corner_n", "cf", "ca"):
                            if entry.get(kk) is None and \
                                    holder.get(kk) is not None:
                                entry[kk] = holder[kk]
                if entry.get("n") is None and \
                        entry.get("corner_n") is not None:
                    entry["n"] = entry["corner_n"]
                if entry.get("cf") is not None or \
                        entry.get("ca") is not None:
                    canon_layers[dst] = entry
            out["corners"][side] = {
                "layers": canon_layers,
                "source": team.get("corner_source"),
            }
            if team.get("elo") is not None:
                out["elo"].setdefault(side, team["elo"])
                if team.get("elo_source"):
                    out["elo"].setdefault("source",
                                          team["elo_source"])
        return out

    def run_match(
        self,
        match_id: str,
        ctx: Dict[str, Any],
        odds_feed: Optional[List[Dict[str, Any]]] = None,
        is_odds_suspended: bool = False,
        rating_store: Any = None,
        booster: Any = None,
    ) -> Dict[str, Any]:
        """Một đường production duy nhất (lane D P0-3):
        3 engine -> candidate triple -> calibration logit alpha ->
        ranker utility (odd>=1.8 điểm cộng ưu tiên S_market, không chặn
        cứng; shrinkage, Conflict Filter)
        -> Top 1-2 không mâu thuẫn -> SWR/min_switch_delta.
        Không còn đường max Confidence Score song song."""
        ctx = dict(ctx or {})
        _boost_referee(ctx, booster if booster is not None
                       else self.booster)
        phase = _norm_phase(ctx.get("phase"))
        ctx["phase"] = phase
        live = ctx.get("live") or {}
        minute_raw = live.get("minute")
        minute = int(minute_raw) if isinstance(minute_raw, (int, float)) \
            and not isinstance(minute_raw, bool) else None
        if phase == "HALF_TIME" and minute is None:
            minute = 45
        # Tỷ số chỉ hiển thị khi nguồn cấp thật, không bịa 0-0.
        if live.get("home_score") is not None \
                and live.get("away_score") is not None:
            score_str = f"{int(live['home_score'])}-{int(live['away_score'])}"
        elif live.get("ht_home_score") is not None \
                and live.get("ht_away_score") is not None:
            score_str = (f"{int(live['ht_home_score'])}-"
                         f"{int(live['ht_away_score'])}")
        else:
            score_str = None

        prev_state = self._load_prev_state(match_id)
        prev_picks: List[Dict[str, Any]] = deepcopy(
            prev_state.get("top_picks", []))
        prev_phase = prev_state.get("phase")
        if prev_phase and _PHASE_ORDER.get(prev_phase, 0) > \
                _PHASE_ORDER.get(phase, 0):
            kept = deepcopy(prev_state)
            kept["ui_status"] = {
                "is_updating": True, "status_label": "Đang cập nhật",
                "note": f"Không lùi pha {prev_phase} -> {phase}; giữ kèo "
                        "pha hiện tại."}
            return kept
        # Odd>=1.8 chỉ là điểm cộng ưu tiên: kèo cũ odd thấp hơn vẫn
        # hợp lệ để SWR giữ khung khi odds khóa, không tự gỡ làm rỗng.
        # Payload cũ/đường ghi khác dùng "odd" thay "odds": chuẩn hóa
        # alias, không lọc mất kèo cũ thành khung trống.
        normalized_prev = []
        for pick in prev_picks:
            if not isinstance(pick, dict):
                continue
            odds = pick.get("odds", pick.get("odd"))
            if isinstance(odds, (int, float)) \
                    and not isinstance(odds, bool) and odds > 1.0:
                pick["odds"] = float(odds)
                normalized_prev.append(pick)
        prev_picks = normalized_prev
        # Lỗi 1 (Sếp chốt 23:23): KHÔNG xóa kèo H1 trước khi có kèo
        # mới thay thế. Cả Top đều H1 + phút 43+/HT + odds khóa chờ
        # lên kèo H2 mà xóa ngay thì prev_picks=[] -> khung trống
        # đúng lúc nghỉ giữa hiệp. Chỉ dọn H1 khi còn kèo FT/H2 cũ
        # giữ khung; nếu chỉ còn H1 thì giữ hiển thị kèm cờ settled
        # (HT) / sắp chốt (phút 43+) cho tới khi new_picks thay thế.
        h1_expiring = phase == "HALF_TIME" or (
            minute is not None and minute >= 43)
        non_h1_prev = [p for p in prev_picks if p.get("period") != "H1"]
        h1_only_stale = bool(h1_expiring and prev_picks
                             and not non_h1_prev)
        if h1_expiring and non_h1_prev:
            prev_picks = non_h1_prev
        elif h1_only_stale:
            for p in prev_picks:
                p["settled"] = phase == "HALF_TIME"
                p["display_status"] = (
                    "Đã chốt Hiệp 1" if phase == "HALF_TIME"
                    else "Sắp chốt Hiệp 1")

        def swr_payload(reason, suspended=True):
            # Lane nhãn L1/L2: kèo giữ SWR ở EARLY/LINEUP là
            # fallback -> luôn Tham khảo nhẹ, không giữ nhãn mạnh
            # của lượt trước khi giá/dữ kiện đang khóa. HT giữ chuẩn.
            shown_picks = prev_picks
            if phase in ("EARLY", "LINEUP_CONFIRMED") and prev_picks:
                shown_picks = deepcopy(prev_picks)
                for pick in shown_picks:
                    pick["confidence_label"] = "THAM KHẢO"
                    pick["display_label"] = "Tham khảo nhẹ"
                    pick["badge"] = "⚪ THAM KHẢO"
                    pick["tier"] = "LOW"
                    pick["is_fallback"] = True
                    pick["label_gate_ok"] = False
                    fails = list(pick.get("label_gate_fails") or [])
                    if "kèo fallback giữ khung (SWR)" not in fails:
                        fails.append("kèo fallback giữ khung (SWR)")
                    pick["label_gate_fails"] = fails
                    score = pick.get("confidence_score")
                    if isinstance(score, (int, float)):
                        pick["confidence_score"] = min(float(score), 59.0)
            ui_status = self._build_ui_status(
                phase, minute, True, True, ctx, fail_reason=reason)
            if h1_only_stale:
                # Kèo H1 cũ chỉ còn vai trò giữ khung, không phải kèo
                # đang chạy: nhãn nói thẳng đang chốt kèo Hiệp 2.
                ui_status = {
                    "is_updating": True,
                    "status_label": (
                        "Hết hiệp 1 — Đang chốt kèo Hiệp 2"
                        if phase == "HALF_TIME" else
                        f"Đang đá · {minute}' · Sắp hết hiệp 1 — "
                        "Đang chốt kèo Hiệp 2"),
                    "note": "Kèo Hiệp 1 đã chốt, đang chờ nhà cái mở "
                            "kèo Hiệp 2 để thay thế. " + reason}
            return {
                "match_id": match_id, "phase": phase, "minute": minute,
                "score": score_str,
                "updated_at": prev_state.get(
                    "updated_at", datetime.now(timezone.utc).isoformat()),
                "odds_suspended": suspended, "fail_closed": True,
                "kept_previous_picks": bool(prev_picks),
                "is_fallback": bool(prev_picks),
                "h1_picks_settled": h1_only_stale,
                "ui_status": ui_status,
                "top_picks": shown_picks,
                "engines_meta": prev_state.get("engines_meta", {}),
                "storage": {"persistent": self.storage is not None,
                            "mode": "sqlite" if self.storage else "memory"},
            }

        def return_swr(payload):
            # SWR phải bền vững: GET/frontend đọc state đã lưu, nên
            # pha mới (IN_PLAY/HT) + is_updating + pick cũ được ghi
            # đè payload pha trước, không kẹt nhãn LINEUP cũ và không
            # để đường ghi khác lấp bằng payload rỗng. Chỉ ghi khi có
            # pick cũ thật; chưa từng có kèo thì không tạo state rỗng
            # (GET 404 rõ ràng). Không ghi pick_history: cùng bộ kèo.
            if payload.get("top_picks"):
                self._persist_state(match_id, payload, prev_state,
                                    log_history=False)
            return payload

        if is_odds_suspended or not odds_feed:
            if prev_picks:
                return return_swr(swr_payload(
                    "Odds đang khóa/rỗng — giữ kèo gần nhất, đang cập nhật."))
            return swr_payload(
                "Chưa có kèo nào được tính cho trận này và odds đang "
                "khóa/rỗng — chờ odds mở lại, không bịa kèo.")

        # Elo động: adapter đã cấp thì ctx có elo; caller dựng ctx tay
        # (hoặc adapter không store) thì run_match tự seed từ
        # standing/form qua rating_store của lượt này / của pipeline.
        store = rating_store if rating_store is not None \
            else self.rating_store
        if store is not None:
            _apply_rating_store(ctx, store)

        g_cfg = self.lgb_configs.get("goals", {})
        c_cfg = self.lgb_configs.get("corners", {})
        k_cfg = self.lgb_configs.get("cards", {})
        outs = {}
        for name, runner, cfg in (
                ("goals", run_goals_engine, g_cfg),
                ("corners", run_corners_engine, c_cfg),
                ("cards", run_cards_engine, k_cfg)):
            outs[name] = runner(self._engine_ctx(ctx, name), odds_feed,
                                cfg.get("model_path"), cfg.get("schema_path"))

        # Fail-closed HT/IN_PLAY: mọi engine thiếu dữ kiện live thật
        # (hoặc không engine nào sinh candidate) -> giữ kèo cũ SWR +
        # nhãn thiếu, không pick mới bịa.
        live_missing = {n: o.get("live_missing") for n, o in outs.items()
                        if o.get("live_missing")}
        missing = self._ctx_missing(ctx, phase)
        for name, fields in live_missing.items():
            missing += ["live.%s.%s" % (name, f) for f in fields]

        # Lane nhãn L1/L2: cờ đủ dữ kiện từ dữ kiện thật, không suy
        # từ pha/engine has_lineup (engine gán has_lineup theo pha).
        official_lineup = bool(ctx.get("official_lineup"))
        has_xg_real = all(
            any((ctx.get(s) or {}).get(k, {}).get("xgf") is not None
                and not (ctx.get(s) or {}).get(k, {}).get(
                    "xgf_estimated")
                and not (ctx.get(s) or {}).get(k, {}).get(
                    "xg_estimated")
                for k in ("season", "recent"))
            for s in ("home", "away"))
        has_corners_real = not any(
            m.endswith(".corners") for m in missing)

        alpha = alpha_for_phase(phase)
        family_map = {"CORNERS_OU": "Corner", "CORNERS_HDC": "Corner",
                      "CORNERS_1X2": "Corner", "CORNERS": "Corner",
                      "CORNER_OU": "Corner", "CORNER_HDC": "Corner",
                      "CARDS_OU": "Card", "CARDS_HDC": "Card",
                      "CARDS_1X2": "Card", "CARDS": "Card",
                      "CARD_OU": "Card", "CARD_HDC": "Card"}
        uncertainty = min(0.85, 0.22 + 0.05 * len(missing))
        ranker_candidates = []
        for engine_name, out in outs.items():
            if out.get("live_missing"):
                continue
            mu = out.get("mu") or {}
            for cand in out.get("candidates", []):
                odds = cand.get("odds")
                p_win = cand.get("p_win", cand.get("p_raw_model",
                                                   cand.get("p_calibrated")))
                if not isinstance(odds, (int, float)) or odds <= 1.0:
                    continue
                if not isinstance(p_win, (int, float)) \
                        or not 0.0 < float(p_win) < 1.0:
                    continue
                period = str(cand.get("period") or "FT").upper()
                if period == "H1" and (phase == "HALF_TIME"
                                       or (minute is not None
                                           and minute >= 43)):
                    continue
                p_push = float(cand.get("p_push") or 0.0)
                p_lose = float(cand.get("p_lose")
                               if cand.get("p_lose") is not None
                               else max(0.0, 1.0 - p_win - p_push))
                opposite = [float(x) for x in cand.get("opposite_odds", [])
                            if isinstance(x, (int, float)) and x > 1.0]
                mu_model = (mu.get("total_h1") if period == "H1"
                            else mu.get("total_h2") if period == "H2"
                            else mu.get("total_ft"))
                ranker_candidates.append({
                    "match_id": match_id,
                    "market": family_map.get(
                        str(cand.get("market_group") or "").upper(),
                        str(cand.get("market_group") or "").upper()),
                    "market_group": cand.get("market_group"),
                    "period": period, "selection": cand.get("selection"),
                    "side": cand.get("side") or cand.get("selection"),
                    "line": cand.get("line"), "odd": float(odds),
                    "engine": engine_name,
                    "script_tag": out.get("script_tag"),
                    "p_win": float(p_win), "p_push": p_push,
                    "p_lose": p_lose, "p_raw": float(p_win),
                    "alpha": alpha,
                    "p_market": devig_odds(float(odds), opposite),
                    "p_implied": devig_odds(float(odds), opposite),
                    "opposite_odds": opposite,
                    "opening_odd": cand.get("opening_odds"),
                    "previous_odd": cand.get("previous_odd"),
                    "bookmaker": cand.get("bookmaker"),
                    "provider": cand.get("provider"),
                    "source": cand.get("source"),
                    "alt_distance": cand.get("dist_from_main") or 0.0,
                    "is_main_line": cand.get("is_main_line"),
                    "consensus_books": cand.get("consensus_books"),
                    "consensus_known": cand.get("consensus_books")
                    is not None,
                    "p_secondary_model": cand.get("p_secondary_model"),
                    "mu_model": mu_model,
                    "mu_market": abs(cand["line"]) if cand.get("line")
                    is not None and str(cand.get("market_group") or "")
                    .endswith("OU") else None,
                    "uncertainty": uncertainty,
                    "stale_known": False,
                    "conflict_tags": list(cand.get("conflict_tags") or []),
                    # XI chỉ khi official thật; cand.has_lineup của
                    # engine là suy từ pha nên không dùng cho nhãn.
                    "lineup_confirmed": official_lineup,
                    "official_lineup": official_lineup,
                    "has_xg": has_xg_real,
                    "has_corners": has_corners_real,
                    "lineup_shock": cand.get("lineup_shock"),
                    "context_matched": bool(cand.get("context_matched")),
                    "missing": missing, "missing_fields": missing,
                    "phase": phase, "minute": minute,
                })

        if not ranker_candidates:
            reason = ("Thiếu dữ kiện live/HT thật (%s) — giữ kèo cũ, "
                      "không bịa tỷ số/góc/thẻ HT để pick mới."
                      % (live_missing or "không candidate hợp lệ"))
            payload = swr_payload(reason, suspended=False)
            payload["engines_meta"] = {
                n: {"mode": o["model_mode"], "mu": o["mu"],
                    "notes": o.get("notes", []),
                    "live_missing": o.get("live_missing", []),
                    "candidates": len(o.get("candidates", []))}
                for n, o in outs.items()}
            payload["engines_meta"]["total_candidates_evaluated"] = 0
            return return_swr(payload)

        context = {
            "match_id": match_id, "phase": phase, "minute": minute,
            "league": ctx.get("league_slug") or ctx.get("league_id"),
            "league_name": ctx.get("league_name"),
            "competition": ctx.get("competition"),
            "official_lineup": official_lineup,
            "script_tag": outs["goals"].get("script_tag"),
            "missing": missing, "missing_fields": missing,
            # has_xg_10 là cờ xG THẬT cho ranker: estimated không
            # được hưởng, dù payload không còn ghi missing xg.
            "has_xg_10": has_xg_real,
            "has_corners": has_corners_real,
            "xg_estimated": any(
                v.get("estimated")
                for v in self._data_quality(ctx)["xg"].values()),
            "has_weather": bool(ctx.get("weather")),
            "has_referee": "referee_stats" not in missing,
            # Chỉ XI official thật; pha LINEUP chưa XI vẫn False.
            "lineup_confirmed": official_lineup,
            "corners_h1": (live.get("ht_home_corners") or 0)
            + (live.get("ht_away_corners") or 0)
            if live.get("ht_home_corners") is not None else None,
            "xg_h1": live.get("h1_home_xg"),
            # Cổng Tài thẻ ranker: Elo diff + thẻ/tỉ số H1 thật.
            "elo_diff": _elo_diff_of(ctx),
            "cards_h1": (live.get("ht_home_cards") or 0)
            + (live.get("ht_away_cards") or 0)
            if live.get("ht_home_cards") is not None
            and live.get("ht_away_cards") is not None else None,
            "ht_home_score": live.get("ht_home_score",
                                     live.get("home_score")),
            "ht_away_score": live.get("ht_away_score",
                                     live.get("away_score")),
        }
        ranked = rank_candidates(ranker_candidates, context)
        if not ranked.get("pick"):
            payload = swr_payload(
                ranked.get("error") or "Không xếp được kèo từ candidate "
                "hiện có; giữ kèo cũ nếu có.", suspended=False)
            payload["candidate_universe"] = ranked.get("candidate_universe")
            payload["warnings"] = ranked.get("warnings", [])
            payload["filtered"] = ranked.get("filtered", [])
            payload["missing_fields"] = missing
            payload["data_quality"] = self._data_quality(ctx)
            return return_swr(payload)

        badge_by_label = {"TÍN CAO": "🟢 TÍN CAO",
                          "CÂN NHẮC": "🟡 CÂN NHẮC",
                          "THAM KHẢO": "⚪ THAM KHẢO"}
        tier_by_label = {"TÍN CAO": "HIGH", "CÂN NHẮC": "MEDIUM",
                         "THAM KHẢO": "LOW"}
        new_picks = []
        for pick in ranked.get("top_picks", [])[:self.max_picks]:
            conf = pick["score_detail"]["confidence"]
            label = pick["confidence_label"]
            new_picks.append({
                "rank": pick["rank"],
                "market_group": pick["candidate"].get("market_group")
                or pick["family"],
                "period": pick["period"],
                "selection": pick["selection"],
                "side": pick["side"], "line": pick["line"],
                "odds": pick["odd"], "engine": pick["engine"],
                "bookmaker": (pick.get("candidate") or {}).get("bookmaker"),
                "provider": (pick.get("candidate") or {}).get("provider"),
                "source": (pick.get("candidate") or {}).get("source"),
                "source_phase": phase,
                "confidence_score": pick["score"],
                "badge": badge_by_label[label], "tier": tier_by_label[label],
                "confidence_label": label,
                "display_label": pick.get("display_label"),
                "label_gate_ok": pick.get("label_gate_ok", True),
                "label_gate_fails": pick.get("label_gate_fails", []),
                "is_fallback": bool(pick.get("is_fallback")),
                "official_lineup": official_lineup,
                "has_xg": has_xg_real,
                "has_corners": has_corners_real,
                "model_prob": pick["p_cal"],
                "p_calibrated": pick["p_cal"],
                "p_raw_model": pick["p_raw"], "alpha": pick["alpha"],
                "implied_prob": pick["p_implied"], "edge": pick["edge"],
                "p_win": pick["p_win"], "p_push": pick["p_push"],
                "p_lose": pick["p_lose"], "W": pick["W"],
                "W_definition": pick["W_definition"],
                "utility": pick["utility"],
                "breakdown": conf["breakdown"],
                "risk_parts": conf["risk_parts"],
                "conflict_tags": list(
                    pick["candidate"].get("conflict_tags") or []),
                "script_tag": pick["script_tag"],
            })

        used_fallback, switch_reason = self._pick_switch_decision(
            prev_picks, new_picks, phase, prev_phase=prev_phase)
        final_picks = prev_picks if used_fallback else new_picks

        engines_meta = {
            n: {"mode": o["model_mode"], "mu": o["mu"],
                "notes": o.get("notes", []),
                "script_tag": o.get("script_tag"),
                "live_missing": o.get("live_missing", []),
                "candidates": len(o.get("candidates", []))}
            for n, o in outs.items()}
        engines_meta["total_candidates_evaluated"] = len(ranker_candidates)
        universe = dict(ranked.get("candidate_universe") or {})
        from collections import Counter as _Counter
        universe["odds_feed_count"] = len(odds_feed or [])
        universe["odds_by_market_period"] = dict(_Counter(
            "%s.%s" % (str(o.get("sub_type") or o.get("market_group")
                           or "?").upper(),
                       str(o.get("period") or "FT").upper())
            for o in (odds_feed or []) if isinstance(o, dict)))
        universe["candidates_by_market_period"] = dict(_Counter(
            "%s.%s" % (str(c.get("market_group") or c.get("market")
                           or "?").upper(), c.get("period") or "FT")
            for c in ranker_candidates))
        universe["capped"] = False
        result_payload = {
            "match_id": match_id, "phase": phase, "minute": minute,
            "score": score_str,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "odds_suspended": False, "fail_closed": False,
            "kept_previous_picks": used_fallback,
            "pick_switch": {
                "kept_previous": used_fallback,
                "reason": switch_reason,
                "prev_phase": prev_phase,
                "phase": phase,
                "min_switch_delta": self.min_switch_delta,
            },
            "ui_status": self._build_ui_status(
                phase, minute, False, used_fallback, ctx),
            "official_lineup": official_lineup,
            "has_xg": has_xg_real,
            "has_corners": has_corners_real,
            "is_fallback": bool(
                used_fallback
                or (final_picks and final_picks[0].get("is_fallback"))),
            "label_gate_ok": ranked.get("label_gate_ok", True),
            "label_gate_fails": ranked.get("label_gate_fails", []),
            "top_picks": final_picks,
            "engines_meta": engines_meta,
            "candidate_universe": universe,
            "warnings": ranked.get("warnings", []),
            "trace": ranked.get("trace"),
            "filtered": ranked.get("filtered", []),
            "missing_fields": missing,
            "data_quality": self._data_quality(ctx),
        }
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
        "official_lineup": True,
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
