"""Worker kích hoạt 4 pha DỰ ĐOÁN CỦA MUSE — lane C.

Lịch: EARLY ở T-6h, LINEUP_CONFIRMED ở T-40m (khi XI chính thức),
IN_PLAY lúc kickoff, HALF_TIME lúc nghỉ giữa hiệp.

Chạy một vòng với snapshot file (collector/engine lane khác ghi snapshot):
    python3 worker.py --once --snapshot snapshot.json [--now ISO] [--out out.json]
        [--state state.json] [--shadow-log shadow.jsonl]

Snapshot format:
{
  "now": "2027-01-01T18:00:00+07:00",          // tùy chọn, --now đè
  "config": {...},                              // tùy chọn (settings.yaml đã nạp)
  "matches": [{
     "match_id": "m1", "home": "A", "away": "B",
     "kickoff": "2027-01-01T20:00:00+07:00",
     "lineup_confirmed": true, "half_time": false, "match_minute": 0,
     "odds_locked": false,
     "context": {"script_tag": "home_press", "script": "...",
                 "missing_fields": []},
     "candidates": [Candidate...],              // kèo pha hiện tại
     "candidates_by_phase": {"EARLY": [...], "HALF_TIME": [...]}
  }]
}

Luật: trận đã bóng lăn lúc capture đầu bị bỏ khỏi sổ; trận trong sổ đi đủ
4 pha; odds khóa/stale giữ kèo cũ (SWR) kèm nhãn tuổi + revalidate nền;
mỗi pha đúng 1 kèo odd>=1.8 không bỏ trận; shadow log ghi mọi candidate
(p_raw/alpha/p_cal/score/nhãn) để chấm calibration sau.
Không đẩy live, không commit — worker chỉ đọc snapshot, ghi state/out local.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.api.routes import PredictionService, TITLE, SCORE_NOTE  # noqa: E402
from src.core.ranker import append_shadow_log  # noqa: E402
from src.core.state_manager import (  # noqa: E402
    PHASES, StateManager, EARLY_LEAD_SEC, LINEUP_LEAD_SEC, to_ts)


def due_actions(state, now_ts):
    """Việc đến hạn cho 1 trận tại thời điểm now (theo lịch kích hoạt)."""
    actions = []
    schedule = [
        ("EARLY", state.kickoff_ts - EARLY_LEAD_SEC, "T-6h"),
        ("LINEUP_CONFIRMED", state.kickoff_ts - LINEUP_LEAD_SEC,
         "T-40m (chờ XI chính thức)"),
        ("IN_PLAY", state.kickoff_ts, "kickoff"),
        ("HALF_TIME", state.kickoff_ts + 50 * 60, "HT dự kiến (+50m)"),
    ]
    current_idx = PHASES.index(state.phase)
    for phase, at_ts, trigger in schedule:
        if PHASES.index(phase) >= current_idx and now_ts >= at_ts:
            actions.append({"phase": phase, "trigger": trigger,
                            "due_since_sec": int(now_ts - at_ts)})
    return actions


def run_once(snapshot, now=None, service=None, shadow_log_path=None):
    """Một vòng worker trên snapshot dict. Trả payload khung hiển thị."""
    snapshot = snapshot or {}
    now_value = now if now is not None else snapshot.get("now")
    now_ts = to_ts(now_value) if now_value is not None else time.time()
    service = service or PredictionService(config=snapshot.get("config"))
    results = []

    for match in snapshot.get("matches") or []:
        match_id = match.get("match_id")
        if not match_id or not match.get("kickoff"):
            results.append({"match_id": match_id,
                            "error": "Thiếu match_id/kickoff, bỏ qua."})
            continue
        # Capture đầu quyết định vào sổ hay bỏ (trận mới đá bỏ khỏi sổ).
        state = service.state.register_match(
            match_id, match["kickoff"], now=now_ts,
            home=match.get("home", ""), away=match.get("away", ""))
        if not state.in_ledger:
            results.append({"match_id": match_id, "in_ledger": False,
                            "excluded_reason": state.excluded_reason})
            continue

        actions = due_actions(state, now_ts)
        service.state.advance(
            match_id, now=now_ts,
            lineup_confirmed=bool(match.get("lineup_confirmed")),
            half_time=bool(match.get("half_time")),
            match_minute=match.get("match_minute"))

        phase = state.phase
        by_phase = match.get("candidates_by_phase") or {}
        candidates = by_phase.get(phase)
        if candidates is None:
            candidates = match.get("candidates") or []
        active = service.state.is_active(state, now_ts)
        entry = {"match_id": match_id, "phase": phase, "active": active,
                 "due_actions": actions, "in_ledger": True}
        if active and candidates:
            context = dict(match.get("context") or {})
            context.setdefault("match_id", match_id)
            context.setdefault("phase", phase)
            status, payload = service.rank_match(match_id, {
                "candidates": candidates, "context": context, "phase": phase,
                "now": now_ts,
                "lineup_confirmed": bool(match.get("lineup_confirmed")),
                "half_time": bool(match.get("half_time")),
                "match_minute": match.get("match_minute"),
                "odds_locked": bool(match.get("odds_locked")),
                "stale_sec": match.get("stale_sec"),
            })
            entry.update({
                "status": status,
                "pick": payload.get("pick"),
                "confidence_label": payload.get("confidence_label"),
                "score": payload.get("score"),
                "kept_stale": payload.get("kept_stale"),
                "revalidate_pending": payload.get("revalidate_pending"),
                "trace": payload.get("trace"),
                "display": payload.get("display"),
            })
            if shadow_log_path and payload.get("shadow_log"):
                append_shadow_log(shadow_log_path, payload["shadow_log"])
                entry["shadow_logged"] = len(payload["shadow_log"])
        elif not active:
            entry["note"] = "Chưa tới T-6h, EARLY chưa kích hoạt."
        else:
            # Không candidate mới: SWR giữ kèo cũ nếu có, không trống kèo.
            entry["note"] = "Snapshot không có candidate pha này; giữ kèo cũ nếu có (SWR)."
            entry["display"] = service.state.get_display(match_id, now=now_ts)
        results.append(entry)

    return {"title": TITLE, "score_note": SCORE_NOTE, "now_ts": now_ts,
            "results": results,
            "frame": service.frame(now=now_ts),
            "_service": service}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Worker DỰ ĐOÁN CỦA MUSE (lane C)")
    parser.add_argument("--once", action="store_true",
                        help="chạy đúng một vòng rồi thoát")
    parser.add_argument("--snapshot", required=True, help="file snapshot JSON")
    parser.add_argument("--now", default=None, help="ISO-8601 hoặc epoch")
    parser.add_argument("--out", default=None, help="ghi payload ra file JSON")
    parser.add_argument("--state", default=None,
                        help="file state JSON: nạp nếu có, ghi lại sau vòng chạy")
    parser.add_argument("--shadow-log", default=None,
                        help="file JSONL ghi shadow log calibration")
    args = parser.parse_args(argv)
    if not args.once:
        parser.error("Bản lane C chỉ chạy --once với snapshot (lịch thật do "
                     "scheduler ngoài gọi mỗi phút).")

    with open(args.snapshot, encoding="utf-8") as fh:
        snapshot = json.load(fh)
    service = PredictionService(config=snapshot.get("config"))
    if args.state and os.path.exists(args.state):
        with open(args.state, encoding="utf-8") as fh:
            service.state = StateManager.from_dict(json.load(fh))

    payload = run_once(snapshot, now=args.now, service=service,
                       shadow_log_path=args.shadow_log)
    payload.pop("_service", None)

    if args.state:
        with open(args.state, "w", encoding="utf-8") as fh:
            json.dump(service.state.to_dict(), fh, ensure_ascii=False, indent=2)
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
