"""Endpoint khung DỰ ĐOÁN CỦA MUSE — lane C, không thêm dependency.

Hai cách dùng:
1. Framework-free: handle_request(service, method, path, body) -> (status, dict)
   để gắn vào bất kỳ server nào của Museflix/backend.
2. stdlib http.server: make_handler(service) -> BaseHTTPRequestHandler class.

Routes:
    GET  /health
    GET  /api/predictions                      khung DỰ ĐOÁN CỦA MUSE (toàn slate)
    GET  /api/predictions/{match_id}           1 trận: kèo pha trước + pha hiện tại
    POST /api/matches                          đăng ký trận vào sổ {match_id, kickoff, home, away, now}
    POST /api/predictions/{match_id}/rank      {candidates, context, phase, now,
                                                lineup_confirmed, half_time, odds_locked}
    POST /api/predictions/{match_id}/advance   {now, lineup_confirmed, half_time, match_minute}
    POST /api/slate/rank                       {matches: [{context, candidates}], config}

Mọi pick trả kèm score + confidence_label (TÍN CAO/CÂN NHẮC/THAM KHẢO)
+ tỷ lệ ăn thắng/hòa/thua. Score != xác suất thắng.
"""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.ranker import rank_candidates, rank_slate  # noqa: E402
from src.core.state_manager import StateManager, PHASES, to_ts  # noqa: E402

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
        context = dict(body.get("context") or {})
        context.setdefault("match_id", match_id)
        context.setdefault("phase", phase)
        result = rank_candidates(body.get("candidates") or [], context,
                                 body.get("config") or self.config)
        stored = None
        if result.get("pick"):
            stored = self.state.update_pick(
                match_id, phase, result["pick"], now=now,
                odds_locked=bool(body.get("odds_locked")),
                stale_sec=body.get("stale_sec"))
        return 200, {
            "title": TITLE, "score_note": SCORE_NOTE,
            "match_id": match_id, "phase": phase,
            "pick": (stored or {}).get("pick") or result.get("pick"),
            "kept_stale": bool((stored or {}).get("kept_stale")),
            "revalidate_pending": bool((stored or {}).get("revalidate_pending")),
            "runner_up": result.get("runner_up"),
            "ranking": result.get("ranking"),
            "filtered": result.get("filtered"),
            "confidence_label": result.get("confidence_label"),
            "score": result.get("score"),
            "is_fallback": result.get("is_fallback"),
            "gate_fails": result.get("gate_fails"),
            "trace": result.get("trace"),
            "shadow_log": result.get("shadow_log"),
            "display": self.state.get_display(match_id, now=now),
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


def handle_request(service, method, path, body=None, query=None):
    """Handler thuần: (service, method, path, body) -> (status, payload dict)."""
    method = str(method or "GET").upper()
    path = "/" + str(path or "/").strip("/")
    parts = [p for p in path.split("/") if p]
    now = (query or {}).get("now") or (body or {}).get("now")

    if method == "GET" and path in ("/health", "/api/health"):
        return 200, {"ok": True, "title": TITLE}
    if method == "GET" and parts == ["api", "predictions"]:
        return 200, service.frame(now=now)
    if method == "GET" and len(parts) == 3 and parts[:2] == ["api", "predictions"]:
        return service.match_display(parts[2], now=now)
    if method == "POST" and parts == ["api", "matches"]:
        return service.register(body)
    if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "predictions"] \
            and parts[3] == "rank":
        return service.rank_match(parts[2], body)
    if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "predictions"] \
            and parts[3] == "advance":
        return service.advance_match(parts[2], body)
    if method == "POST" and parts == ["api", "slate", "rank"]:
        return service.rank_slate(body)
    return 404, {"error": "Không có route %s %s" % (method, path)}


def make_handler(service):
    """BaseHTTPRequestHandler cho stdlib http.server (không dependency)."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, method):
            parsed = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            body = None
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    body = None
            status, payload = handle_request(service, method, parsed.path,
                                             body=body, query=query)
            data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._reply("GET")

        def do_POST(self):
            self._reply("POST")

        def log_message(self, *args):  # im lặng, worker tự log
            pass

    return Handler


def serve(host="127.0.0.1", port=8765, config=None):  # pragma: no cover
    from http.server import HTTPServer
    service = PredictionService(config=config)
    HTTPServer((host, port), make_handler(service)).serve_forever()


if __name__ == "__main__":  # pragma: no cover
    serve(port=int(os.environ.get("PORT", "8765")))
