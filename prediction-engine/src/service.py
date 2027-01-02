"""PredictionService: logic khung DỰ ĐOÁN CỦA MUSE (không routing).

Gộp bản thừa 23:12 01/01/2027: trước đây logic này nằm trong
src/api/routes.py kèm stdlib http handler song song với FastAPI
src/api.py — deploy dễ chạy nhầm server cũ. Nay routing duy nhất là
FastAPI src/api.py (uvicorn src.api:app); file này chỉ giữ service
framework-free để api.py và src/worker.py (snapshot mode) dùng chung:
đăng ký trận vào sổ, rank candidate trực tiếp, advance pha, frame
toàn slate, rank slate. handle_request/make_handler/serve (server
stdlib thứ hai) đã xóa.
"""
from __future__ import annotations

from copy import deepcopy

from .core.ranker import rank_candidates, rank_slate
from .core.state_manager import StateManager, PHASES

TITLE = "DỰ ĐOÁN CỦA MUSE"
SCORE_NOTE = ("Score 0-100 = clamp(S_prob<=45 + S_edge<=25 + S_market<=15 + S_context<=15 - P_risk<=25, 0, 100) (TÍN CAO >=75, "
              "CÂN NHẮC 60-74, THAM KHẢO <60), không phải xác suất thắng; "
              "tỷ lệ ăn thắng/hòa/thua đi kèm từng kèo.")


class PredictionService:
    """Giữ StateManager + config, phục vụ rank/display cho API và worker."""

    def __init__(self, config=None, state_manager=None):
        self.config = config or {}
        self.state = state_manager or StateManager(
            stale_sec=self.config.get("max_stale_sec", 900))

    # ---------------------------------------------------------- khung hiển thị
    def frame(self, now=None):
        matches = self.state.list_display(now=now, only_ledger=True)
        excluded = [m.match_id for m in self.state.matches.values()
                    if not m.in_ledger]
        return {
            "title": TITLE,
            "score_note": SCORE_NOTE,
            "phases": list(PHASES),
            "matches": matches,
            "excluded_match_ids": excluded,
        }

    def match_display(self, match_id, now=None):
        display = self.state.get_display(match_id, now=now)
        if not display.get("ok"):
            return 404, {"error": display.get("reason")}
        return 200, {"title": TITLE, "score_note": SCORE_NOTE, **display}

    # ---------------------------------------------------------- ghi dữ kiện
    def register(self, body):
        body = body or {}
        if not body.get("match_id") or not body.get("kickoff"):
            return 400, {"error": "Thiếu match_id hoặc kickoff."}
        state = self.state.register_match(
            body["match_id"], body["kickoff"], now=body.get("now"),
            home=body.get("home", ""), away=body.get("away", ""))
        return 200, {"match_id": state.match_id, "in_ledger": state.in_ledger,
                     "excluded_reason": state.excluded_reason,
                     "phase": state.phase,
                     "schedule": self.state.activation_schedule(state)}

    def rank_match(self, match_id, body):
        body = body or {}
        state = self.state.get(match_id)
        if state is None:
            # Chưa đăng ký: nếu body có kickoff thì đăng ký trước (luật vào sổ).
            if body.get("kickoff"):
                status, payload = self.register({**body, "match_id": match_id})
                if status != 200:
                    return status, payload
                state = self.state.get(match_id)
            else:
                return 404, {"error": "Trận %s chưa vào sổ, thiếu kickoff." % match_id}
        if not state.in_ledger:
            return 200, {"match_id": match_id, "in_ledger": False,
                         "excluded_reason": state.excluded_reason, "pick": None}

        now = body.get("now")
        self.state.advance(match_id, now=now,
                           lineup_confirmed=bool(body.get("lineup_confirmed")),
                           half_time=bool(body.get("half_time")),
                           match_minute=body.get("match_minute"))
        phase = body.get("phase") or state.phase
        if phase not in PHASES:
            return 400, {"error": "Pha không hợp lệ: %s" % phase}
        # Không backdate: client khai pha sớm hơn pha thật của sổ thì
        # dùng pha thật (lane C P1-6). Odd>=1.8 chỉ là điểm cộng ưu
        # tiên; config min_odd riêng của người dùng mới bật filter.
        if PHASES.index(phase) < PHASES.index(state.phase):
            phase = state.phase
        context = dict(body.get("context") or {})
        context["match_id"] = match_id
        context["phase"] = phase
        if body.get("match_minute") is not None:
            context["minute"] = body.get("match_minute")
        result = rank_candidates(body.get("candidates") or [], context,
                                 body.get("config") or self.config)
        stored = None
        if result.get("pick"):
            stored = self.state.update_pick(
                match_id, phase, result["pick"], now=now,
                odds_locked=bool(body.get("odds_locked")),
                stale_sec=body.get("stale_sec"))
        display = self.state.get_display(match_id, now=now)
        pick = (stored or {}).get("pick") or result.get("pick")
        kept_stale = bool((stored or {}).get("kept_stale"))
        revalidate = bool((stored or {}).get("revalidate_pending"))
        if pick is None:
            # Candidate rỗng/odds khóa chuyển pha: SWR trả pick cũ
            # đang hiển thị, không trả None làm caller tưởng trống
            # kèo rồi ghi đè. Chưa từng có pick thì None + is_updating.
            kept = (display.get("current") or {}).get("pick")
            if kept is not None:
                pick = kept
                kept_stale = True
                revalidate = True
        # Lane nhãn L1/L2: kèo giữ stale/fallback ở EARLY/LINEUP
        # luôn Tham khảo nhẹ; HT giữ chuẩn cũ.
        label = result.get("confidence_label")
        display_label = result.get("display_label")
        score = result.get("score")
        is_fallback = result.get("is_fallback")
        if kept_stale and phase in ("EARLY", "LINEUP_CONFIRMED") \
                and isinstance(pick, dict):
            pick = deepcopy(pick)
            pick["confidence_label"] = "THAM KHẢO"
            pick["label"] = "THAM KHẢO"
            pick["display_label"] = "Tham khảo nhẹ"
            pick["is_fallback"] = True
            pick["label_gate_ok"] = False
            if isinstance(pick.get("score"), (int, float)):
                pick["score"] = min(float(pick["score"]), 59.0)
                score = pick["score"]
            label, display_label, is_fallback = (
                "THAM KHẢO", "Tham khảo nhẹ", True)
        return 200, {
            "title": TITLE, "score_note": SCORE_NOTE,
            "match_id": match_id, "phase": phase,
            "pick": pick,
            "kept_stale": kept_stale,
            "kept_previous_picks": kept_stale,
            "is_updating": bool(revalidate or pick is None),
            "revalidate_pending": revalidate,
            "runner_up": result.get("runner_up"),
            "ranking": result.get("ranking"),
            "filtered": result.get("filtered"),
            "confidence_label": label,
            "display_label": display_label,
            "label_gate_ok": result.get("label_gate_ok", True)
            and not (kept_stale
                     and phase in ("EARLY", "LINEUP_CONFIRMED")),
            "label_gate_fails": result.get("label_gate_fails", []),
            "score": score,
            "is_fallback": is_fallback,
            "gate_fails": result.get("gate_fails"),
            "trace": result.get("trace"),
            "shadow_log": result.get("shadow_log"),
            "display": display,
        }

    def advance_match(self, match_id, body):
        body = body or {}
        result = self.state.advance(
            match_id, now=body.get("now"),
            lineup_confirmed=bool(body.get("lineup_confirmed")),
            half_time=bool(body.get("half_time")),
            match_minute=body.get("match_minute"))
        if not result.get("ok"):
            return 400, {"error": result.get("reason"), **result}
        return 200, {**result,
                     "display": self.state.get_display(match_id, now=body.get("now"))}

    def rank_slate(self, body):
        body = body or {}
        result = rank_slate(body.get("matches") or [],
                            body.get("config") or self.config)
        return 200, {"title": TITLE, "score_note": SCORE_NOTE, **result}
