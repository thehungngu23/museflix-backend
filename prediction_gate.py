"""Cong kiem tra nhanh cho workflow prediction */5 (02/01/2027).

Workflow Prediction HT chay moi 5 phut de khong nhay qua cua HT ~15 phut,
nhung khung gio trong lich thi khong duoc chay nang (hut fixtures 5 ngay +
odds/match-info + evaluate) de tiet kiem phut Actions va quota odds.

Cong nay chi hut fixtures -1..+1 ngay tu backend Node (1 request, timeout
ngan) va quyet dinh active=true khi co it nhat 1 tran BONG DA:
  - sap da trong 6 tieng toi (cua EARLY T-6h), hoac
  - dang LIVE / nghi giua hiep HT, hoac
  - vua ket thuc trong khoang 30 phut gan nhat (uoc luong tu kickoff,
    fixtures khong co gio ket thuc that: cua so kickoff+90m..kickoff+150m).
Khong co tran nao nhu tren -> active=false, workflow bo qua buoc nang.

Fail-open: loi mang/timeout/du lieu hong -> active=true. Cong tiet kiem
khong bao gio duoc lam lo moc HT/FINISHED that; chay thua 1 vong nhe
re hon bo lo Lượt 3. Bam tay workflow_dispatch thi ep active=true
(env PREDICTION_GATE_FORCE=1) de Sếp kiem duong chay that bat cu luc nao.

Stdlib only, chay bang python3 co san tren runner (khong setup-python).
Ghi active/reason vao GITHUB_OUTPUT khi chay trong Actions.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

NODE_BASE = os.environ.get(
    "MUSEFLIX_RAILWAY_BASE",
    "https://stremio-vip-addon-production.up.railway.app").rstrip("/")
UPCOMING_WINDOW_SEC = 6 * 3600        # cua EARLY T-6h
LIVE_MAX_AGE_SEC = 4 * 3600           # live cu hon 4h tu kickoff = stale
FINISHED_FROM_SEC = 90 * 60           # FT som nhat ~kickoff+105m, lay 90m
FINISHED_TO_SEC = 150 * 60            # ~ket thuc (115m) + 30m vua xong + du

_LIVE_STATUS = {"in", "in_progress", "live", "playing"}
_LIVE_PHASE = {"live", "halftime", "half_time", "ht", "in_progress"}
_FINISHED = {"full", "post", "ft", "finished", "aet", "pen", "ended"}
_SCHEDULED = {"scheduled", "pre", "ns", "not_started", "delayed", ""}


def _kickoff_ts(ev):
    kick = ev.get("kickoffMs")
    if isinstance(kick, (int, float)) and not isinstance(kick, bool):
        return kick / 1000.0
    raw = str(ev.get("date") or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(
            raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def evaluate_gate(events, now_ts):
    """(active, counts) tu danh sach fixtures that. Chi bong da:
    fixtures ghi sport='soccer'; sport='football' la NFL, khong tinh.
    Thieu sport thi van tinh (fail-open theo tung tran)."""
    counts = {"upcoming_6h": 0, "live_ht": 0, "finished_recent": 0,
              "soccer_total": 0}
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        sport = str(ev.get("sport") or "").strip().lower()
        if sport and sport != "soccer":
            continue
        counts["soccer_total"] += 1
        status = str(ev.get("status") or "").strip().lower()
        phase = str(ev.get("phase") or "").strip().lower()
        detail = str(ev.get("statusDetail") or "").strip().lower()
        kick = _kickoff_ts(ev)
        if status in _LIVE_STATUS or phase in _LIVE_PHASE \
                or detail in ("ht", "halftime", "half_time"):
            if kick is None or now_ts - kick <= LIVE_MAX_AGE_SEC:
                counts["live_ht"] += 1
            continue
        if status in _FINISHED or phase in _FINISHED:
            if kick is not None and \
                    FINISHED_FROM_SEC <= now_ts - kick <= FINISHED_TO_SEC:
                counts["finished_recent"] += 1
            continue
        if status in _SCHEDULED or phase in _SCHEDULED:
            if kick is not None and \
                    -30 * 60 <= kick - now_ts <= UPCOMING_WINDOW_SEC:
                counts["upcoming_6h"] += 1
    active = bool(counts["upcoming_6h"] or counts["live_ht"]
                  or counts["finished_recent"])
    return active, counts


def fetch_events(node_base=NODE_BASE, timeout=8):
    today = datetime.now(timezone.utc).date()
    dates = ",".join(str(today + timedelta(days=d)) for d in (-1, 0, 1))
    url = node_base + "/api/sports/fixtures?" + urllib.parse.urlencode(
        {"dates": dates})
    req = urllib.request.Request(
        url, headers={"User-Agent": "museflix-prediction-gate/1.0",
                      "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        raise ValueError("fixtures khong co events list")
    return events


def main(argv=None):
    started = time.time()
    if os.environ.get("PREDICTION_GATE_FORCE") == "1":
        active, reason, counts = True, "forced_workflow_dispatch", {}
    else:
        try:
            events = fetch_events(
                timeout=float(os.environ.get("PREDICTION_GATE_TIMEOUT", "8")))
            active, counts = evaluate_gate(events, time.time())
            reason = "match_window" if active else "no_match_window"
        except Exception as err:  # fail-open: khong lo HT vi cong loi
            active, counts = True, {}
            reason = f"gate_error_fail_open:{type(err).__name__}:{err}"
    elapsed = round(time.time() - started, 2)
    print("PREDICTION_GATE " + json.dumps(
        {"active": active, "reason": reason, "counts": counts,
         "elapsed_sec": elapsed}, ensure_ascii=False))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"active={'true' if active else 'false'}\n")
            fh.write(f"reason={reason}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
