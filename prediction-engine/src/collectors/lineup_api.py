"""Collector đội hình sát giờ: XI chính thức/dự kiến + bench + chấn thương có tên.
Nguồn: info.lineup của match-info (cùng endpoint pre_match_api, gọi lại ở T-40m).
Dạng thật: lineup{predicted:bool, home/away{formation, coach, startXI[Player],
substitutes[Player], unavailable?, doubtful?, official?, newsSignals?, method?},
inference?, predictedNote?}; Player{name, athleteId, number, pos, posDetail,
formationPlace, starter, predictedStarter, officialStarter, startConfidence,
doubtful...}. Một số giải dùng startingXI/subbedOff thay startXI — xử cả hai.
Chấn thương: info.injuries{home,away}[{name,status,reason,detail,chance,source}].
"""
from __future__ import annotations


def _players(raw) -> list:
    out = []
    for p in raw or []:
        if isinstance(p, dict):
            out.append({"name": p.get("name"), "number": p.get("number"),
                        "pos": p.get("pos"), "pos_detail": p.get("posDetail"),
                        "formation_place": p.get("formationPlace"),
                        "athlete_id": p.get("athleteId"),
                        "official_starter": p.get("officialStarter"),
                        "predicted_starter": p.get("predictedStarter"),
                        "start_confidence": p.get("startConfidence"),
                        "doubtful": p.get("doubtful"), "raw": p})
        elif p:
            out.append({"name": str(p), "raw": p})
    return out


def normalize_lineup(info: dict) -> dict:
    lu = (info or {}).get("lineup") or {}
    result = {"predicted": lu.get("predicted"), "inference": lu.get("inference"),
              "predicted_note": lu.get("predictedNote")}
    official_any = False
    for side in ("home", "away"):
        s = lu.get(side) or {}
        xi = _players(s.get("startXI") or s.get("startingXI"))
        official = bool(s.get("official")) or (
            bool(xi) and all(p.get("official_starter") for p in xi))
        official_any = official_any or official
        result[side] = {"formation": s.get("formation"), "coach": s.get("coach"),
                        "start_xi": xi, "bench": _players(s.get("substitutes")),
                        "unavailable": _players(s.get("unavailable")),
                        "doubtful": _players(s.get("doubtful")),
                        "official": official, "raw": s}
    result["official"] = official_any and lu.get("predicted") is not True
    return result


def lineup_names(ctx, side: str) -> list:
    return [p["name"] for p in (ctx.lineup.get(side) or {}).get("start_xi", []) if p.get("name")]


def refresh_lineup(ctx, league: str, base_url=None):
    """T-40m: gọi lại match-info, cập nhật lineup/injuries/player_heat vào ctx,
    chuyển state LINEUP_CONFIRMED nếu XI chính thức. Lỗi fetch: giữ nguyên ctx
    cũ + ghi missing (Stale-While-Revalidate, không trắng)."""
    from .pre_match_api import fetch_match_info, DEFAULT_BASE, _inventory
    date = (ctx.kickoff_iso or "")[:10]
    try:
        info = fetch_match_info(league, date, ctx.home, ctx.away, ctx.kickoff_ms,
                                ctx.fixture_id, base_url or DEFAULT_BASE)
    except Exception as e:  # noqa: BLE001
        ctx.inventory["missing"].append(f"lineup_refresh_failed:{e}")
        return ctx
    if not info.get("available", True) and not info.get("lineup"):
        ctx.inventory["missing"].append("lineup_refresh_unavailable")
        return ctx
    ctx.lineup = normalize_lineup(info)
    if info.get("injuries"):
        ctx.injuries = info["injuries"]
    if info.get("playerHeat") or info.get("fotmobHeat"):
        ctx.player_heat = info.get("playerHeat") or info.get("fotmobHeat")
    ctx.raw_info = info
    if ctx.lineup.get("official"):
        ctx.state = "LINEUP_CONFIRMED"
    ctx.inventory = _inventory(ctx)
    return ctx
