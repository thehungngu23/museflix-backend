"""Collector live: tỷ số live, stats H1 (góc/lỗi/thẻ/xG nếu nguồn có) + bảng kèo live.
Nguồn thật: match-info (info.liveStats/footballLive/score/clock/phase) +
odds-pl?force=1 (odds.phase, markets live). Snapshot tiền trận liveStats=null —
chỉ có khi trận đang đá; thiếu thì ghi missing, không bịa stats H1.
Stale-While-Revalidate: fetch lỗi/odds khóa (available=False hoặc markets rỗng)
thì GIỮ markets cũ, gán previous_odd từ giá cũ khi có giá mới (biến động kèo),
đánh dấu status='stale-kept' + stale_reason, không làm trắng kèo.
"""
from __future__ import annotations
from .pre_match_api import fetch_match_info, fetch_odds, normalize_market, DEFAULT_BASE, _inventory


def extract_live(info: dict) -> dict:
    info = info or {}
    return {"score_home": info.get("homeScore"), "score_away": info.get("awayScore"),
            "clock": info.get("clock"), "period": info.get("period"),
            "phase": info.get("phase"), "status": info.get("status"),
            "stats": info.get("liveStats"), "football_live": info.get("footballLive")}


def merge_odds(ctx, odds: dict) -> object:
    """Gộp odds mới vào ctx; giữ giá cũ làm previous_odd; odds rỗng/khóa -> giữ cũ (SWR)."""
    odds = odds or {}
    new_markets = odds.get("markets") or []
    if not odds.get("available") or not new_markets:
        if ctx.markets():
            ctx.odds["status"] = "stale-kept"
            ctx.odds["stale_reason"] = odds.get("staleReason") or odds.get("error") or "odds-unavailable-kept-previous"
        else:
            ctx.odds["available"] = False
            ctx.odds["stale_reason"] = odds.get("staleReason") or odds.get("error") or "odds-unavailable"
        ctx.inventory = _inventory(ctx)
        return ctx
    old = {(m.id, ln.selection): ln.odd for m in ctx.markets() for ln in m.lines}
    markets = [normalize_market(m, ctx.odds_movement) for m in new_markets]
    for m in markets:
        for ln in m.lines:
            if (m.id, ln.selection) in old and old[(m.id, ln.selection)] != ln.odd:
                ln.previous_odd = old[(m.id, ln.selection)]  # giá ngay trước, ưu tiên hơn movement cũ
    ctx.odds.update({"available": True, "bookmaker": odds.get("bookmaker"),
                     "source": odds.get("source"), "fetched_at": odds.get("fetchedAt"),
                     "age_sec": odds.get("ageSec"), "status": odds.get("oddsStatus"),
                     "stale_reason": odds.get("staleReason"), "phase": odds.get("phase"),
                     "cached": odds.get("cached"), "markets": markets})
    ctx.raw_odds = odds
    ctx.inventory = _inventory(ctx)
    return ctx


def refresh_live(ctx, league: str, base_url=None, at_half_time: bool = False):
    """IN_PLAY/HALF_TIME: refresh score+stats H1+kèo live (force=1).
    at_half_time=True -> state HALF_TIME (lượt 3), ngược lại IN_PLAY."""
    base = base_url or DEFAULT_BASE
    date = (ctx.kickoff_iso or "")[:10]
    try:
        info = fetch_match_info(league, date, ctx.home, ctx.away, ctx.kickoff_ms,
                                ctx.fixture_id, base)
        live = extract_live(info)
        ctx.score.update({"home": live["score_home"], "away": live["score_away"],
                          "clock": live["clock"], "period": live["period"],
                          "phase": live["phase"], "status": live["status"]})
        ctx.live = {"stats": live["stats"], "football_live": live["football_live"]}
        if live["stats"] is None and live["football_live"] is None:
            ctx.inventory.setdefault("missing", []).append("live_stats_h1")
    except Exception as e:  # noqa: BLE001 - giữ dữ kiện cũ, ghi rõ
        ctx.inventory.setdefault("missing", []).append(f"live_info_refresh_failed:{e}")
    try:
        odds = fetch_odds(league, date, ctx.home, ctx.away, ctx.kickoff_ms,
                          force=True, base_url=base)
    except Exception as e:  # noqa: BLE001
        odds = {"available": False, "error": str(e), "markets": []}
    merge_odds(ctx, odds)
    ctx.state = "HALF_TIME" if at_half_time else "IN_PLAY"
    return ctx
