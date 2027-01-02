"""Worker quét lịch thi đấu, gọi POST /api/predictions/evaluate đúng mốc.

Bản Sếp yêu cầu 23:06 01/01/2027: tự động quét lịch và gọi evaluate ở
T-6h (EARLY), T-40m (LINEUP_CONFIRMED) và HT (HALF_TIME).

Nguồn lịch (crawler của Museflix ghi ra, worker chỉ đọc — không tự bịa
trận): file JSON ``--fixtures`` hoặc URL JSON ``--fixtures-url``. Mỗi trận:

    {"match_id": "...", "kickoff": "2027-01-02T20:00:00+07:00" (hoặc ms),
     "status": "NS|LIVE|HT|FT", "minute": 0, "has_lineup": false,
     "match_data": {...raw cho adapter...}, "odds_data": [...]}

``match_data``/``odds_data`` thiếu thì worker gửi phần trận còn lại làm
match_data (adapter tự ghi thiếu dữ kiện, không bịa). File có thể là list
trận hoặc {"matches": [...]} / {"fixtures": [...]}.

Luật mốc:
- EARLY: tới T-6h là bắn; worker khởi động muộn vẫn bắn bù 1 lần miễn
  trận chưa bóng lăn. Đã bóng lăn mà chưa từng bắn thì bỏ (không hồi tố
  kèo trước trận cho trận đang đá — luật "trận mới đá bỏ").
- LINEUP_CONFIRMED: tới T-40m; nguồn ghi rõ has_lineup=false thì chờ XI
  thật, quá T-10m vẫn chưa XI thì bắn với has_lineup=false nguyên trạng
  (adapter xếp EARLY, ghi rõ chờ XI — không khẳng định đã có đội hình).
- HALF_TIME: nguồn báo status HT/half_time là bắn ngay; nguồn không có
  status live thì ước lượng kickoff+50m (ghi rõ estimated trong log).
  Quá kickoff+80m chưa bắn thì bỏ mốc HT (đã sang H2 sâu).
- Mỗi (match_id, mốc) bắn đúng 1 lần thành công: state file bền vững qua
  restart; POST lỗi không đánh dấu đã bắn, vòng sau thử lại (retry trong
  vòng có backoff). --dry-run chỉ in việc sẽ bắn, không POST/không ghi state.

Chạy:
    uvicorn src.api:app --host 0.0.0.0 --port 8000        # terminal 1
    python3 -m src.worker --fixtures data/fixtures.json   # terminal 2, lặp
    python3 -m src.worker --fixtures data/fixtures.json --once --dry-run

API base: --api-base hoặc env MUSE_PREDICTION_API
(mặc định http://127.0.0.1:8000). Stdlib only.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

EARLY_LEAD_SEC = 6 * 3600
LINEUP_LEAD_SEC = 40 * 60
LINEUP_WAIT_UNTIL_LEAD_SEC = 10 * 60   # chờ XI tới T-10m rồi bắn nguyên trạng
HT_ESTIMATE_AFTER_SEC = 50 * 60        # không có status: ước lượng HT
HT_DEADLINE_AFTER_SEC = 80 * 60        # quá mốc này bỏ HT
TRIGGERS = ("EARLY", "LINEUP_CONFIRMED", "HALF_TIME")


def parse_kickoff(value: Any) -> Optional[float]:
    """ISO-8601 / epoch giây / epoch ms -> epoch giây; rác -> None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value / 1000.0 if value > 1e11 else float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        num = float(text)
        return num / 1000.0 if num > 1e11 else num
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def load_fixtures(path: Optional[str] = None,
                  url: Optional[str] = None,
                  timeout: float = 15.0) -> List[Dict[str, Any]]:
    """Đọc lịch từ file hoặc URL JSON; trả list trận (dict)."""
    if url:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    elif path:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        raise ValueError("Thiếu --fixtures hoặc --fixtures-url")
    if isinstance(data, dict):
        data = data.get("matches") or data.get("fixtures") or []
    return [m for m in data if isinstance(m, dict)]


def _status(match: Dict[str, Any]) -> str:
    md = match.get("match_data") or {}
    return str(match.get("status") or md.get("status") or "NS").upper()


def _has_lineup(match: Dict[str, Any]) -> Optional[bool]:
    md = match.get("match_data") or {}
    for src in (match, md):
        if "has_lineup" in src:
            return bool(src["has_lineup"])
    return None


def due_triggers(match: Dict[str, Any], now_ts: float,
                 fired: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Các mốc đến hạn chưa bắn cho 1 trận tại now_ts.

    Trả list {trigger, reason, estimated?}; mốc đang chờ XI nằm ở
    reason="waiting_lineup" với due=False để log rõ, không bắn.
    """
    match_id = match.get("match_id") or match.get("id")
    # Hỗ trợ cả match_id và web_match_id
    match_id = match.get("match_id") or match.get("web_match_id") or match.get("id")
    # Tự động lấy kickoff nếu thiếu (giả sử có thể fetch từ match_data)
    kickoff_raw = match.get("kickoff") or match.get("kickoffMs") or match.get("kickoff_ms") or match.get("date")
    if not kickoff_raw:
        md = match.get("match_data") or {}
        kickoff_raw = md.get("kickoff")

    kickoff_ts = parse_kickoff(kickoff_raw)
    if not match_id or kickoff_ts is None:
        return [{"trigger": None, "due": False,
                 "reason": "thiếu match_id/kickoff, bỏ qua"}]
    status = _status(match)
    finished = status in ("FT", "AET", "PEN", "FINISHED")
    out: List[Dict[str, Any]] = []

    def already(trigger: str) -> bool:
        return f"{match_id}:{trigger}" in fired

    # EARLY — T-6h, bắn bù trước bóng lăn, không hồi tố sau kickoff.
    if not already("EARLY") and not finished:
        if kickoff_ts - EARLY_LEAD_SEC <= now_ts < kickoff_ts:
            late = now_ts - (kickoff_ts - EARLY_LEAD_SEC)
            out.append({"trigger": "EARLY", "due": True,
                        "reason": "T-6h" if late < 300
                        else f"bắn bù EARLY (muộn {int(late // 60)}m, chưa bóng lăn)"})

    # LINEUP_CONFIRMED — T-40m, chờ XI thật tới T-10m.
    if not already("LINEUP_CONFIRMED") and not finished:
        if kickoff_ts - LINEUP_LEAD_SEC <= now_ts < kickoff_ts:
            lineup = _has_lineup(match)
            if lineup is False and now_ts < kickoff_ts - LINEUP_WAIT_UNTIL_LEAD_SEC:
                out.append({"trigger": "LINEUP_CONFIRMED", "due": False,
                            "reason": "waiting_lineup: tới T-40m nhưng chưa có XI, chờ"})
            else:
                out.append({"trigger": "LINEUP_CONFIRMED", "due": True,
                            "reason": "T-40m, XI đã xác nhận" if lineup
                            else "T-40m, nguồn chưa ghi XI (bắn nguyên trạng)"})

    # HALF_TIME — status HT thật, hoặc ước lượng kickoff+50m khi thiếu status.
    if not already("HALF_TIME") and not finished:
        md = match.get("match_data") or {}
        is_ht = status in ("HT", "HALF_TIME") or bool(
            match.get("half_time") or md.get("half_time") or md.get("is_halftime"))
        if is_ht and now_ts <= kickoff_ts + HT_DEADLINE_AFTER_SEC:
            out.append({"trigger": "HALF_TIME", "due": True,
                        "reason": "status HT từ nguồn"})
        elif (status in ("NS", "") and now_ts >= kickoff_ts + HT_ESTIMATE_AFTER_SEC
              and now_ts <= kickoff_ts + HT_DEADLINE_AFTER_SEC):
            out.append({"trigger": "HALF_TIME", "due": True, "estimated": True,
                        "reason": "ước lượng HT kickoff+50m (nguồn không có status live)"})
    return out


def build_payload(match: Dict[str, Any], trigger: str) -> Dict[str, Any]:
    """Payload POST evaluate; gắn status/minute/has_lineup đúng mốc vào
    match_data để adapter nhận diện pha, không sửa dữ kiện gốc khác."""
    match_id = match.get("match_id") or match.get("id")
    raw_md = match.get("match_data")
    if isinstance(raw_md, dict):
        match_data = copy.deepcopy(raw_md)
    else:
        match_data = {k: copy.deepcopy(v) for k, v in match.items()
                      if k not in ("match_id", "id", "kickoff", "kickoffMs",
                                   "kickoff_ms", "odds_data")}
    if trigger == "EARLY":
        match_data.setdefault("status", "NS")
        match_data.setdefault("minute", 0)
        match_data.setdefault("has_lineup", False)
    elif trigger == "LINEUP_CONFIRMED":
        match_data.setdefault("status", "NS")
        match_data.setdefault("minute", 0)
        if _has_lineup(match) is True:
            match_data["has_lineup"] = True
    elif trigger == "HALF_TIME":
        match_data["status"] = "HT"
        match_data.setdefault("minute", 45)
        match_data["is_halftime"] = True
    return {"match_id": str(match_id), "match_data": match_data,
            "odds_data": copy.deepcopy(match.get("odds_data"))}


def post_evaluate(api_base: str, payload: Dict[str, Any],
                  timeout: float = 20.0) -> Tuple[int, Dict[str, Any]]:
    url = api_base.rstrip("/") + "/api/predictions/evaluate"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8") or "{}")
        except Exception:
            detail = {}
        return exc.code, detail


def load_state(path: Optional[str]) -> Dict[str, Any]:
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data.get("fired") or {}
    return {}


def save_state(path: Optional[str], fired: Dict[str, Any]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"fired": fired}, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def run_once(fixtures: List[Dict[str, Any]], now_ts: float,
             fired: Dict[str, Any],
             poster: Callable[[Dict[str, Any]], Tuple[int, Dict[str, Any]]],
             dry_run: bool = False, retries: int = 2,
             sleep: Callable[[float], None] = time.sleep) -> List[Dict[str, Any]]:
    """Một vòng quét: bắn mọi mốc đến hạn, ghi fired khi POST thành công."""
    log: List[Dict[str, Any]] = []
    for match in fixtures:
        match_id = match.get("match_id") or match.get("id")
        for item in due_triggers(match, now_ts, fired):
            entry = {"match_id": match_id, "trigger": item["trigger"],
                     "reason": item["reason"]}
            if not item["due"]:
                entry["action"] = "wait" if item["trigger"] else "skip"
                log.append(entry)
                continue
            payload = build_payload(match, item["trigger"])
            if dry_run:
                entry["action"] = "dry_run"
                log.append(entry)
                continue
            status, resp = 0, {}
            for attempt in range(retries + 1):
                try:
                    status, resp = poster(payload)
                except Exception as exc:  # API chưa lên/mạng lỗi: thử lại
                    status, resp = 0, {"error": str(exc)}
                if 200 <= status < 300:
                    break
                if attempt < retries:
                    sleep(2.0 * (attempt + 1))
            entry["http_status"] = status
            if 200 <= status < 300:
                fired[f"{match_id}:{item['trigger']}"] = {
                    "fired_at": datetime.fromtimestamp(
                        now_ts, tz=timezone.utc).isoformat(),
                    "reason": item["reason"],
                    "estimated": bool(item.get("estimated")),
                    "top_picks": len(resp.get("top_picks") or []),
                }
                entry["action"] = "fired"
                entry["top_picks"] = len(resp.get("top_picks") or [])
            else:
                entry["action"] = "failed_will_retry_next_scan"
                entry["error"] = resp.get("error") or resp.get("detail") or resp
            log.append(entry)
    return log


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Worker DỰ ĐOÁN CỦA MUSE: quét lịch, gọi evaluate "
                    "T-6h / T-40m / HT")
    parser.add_argument("--fixtures", default=None, help="file JSON lịch thi đấu")
    parser.add_argument("--fixtures-url", default=None,
                        help="URL JSON lịch thi đấu (crawler Museflix)")
    parser.add_argument("--api-base",
                        default=os.environ.get("MUSE_PREDICTION_API",
                                               "http://127.0.0.1:8000"))
    parser.add_argument("--state", default="data/worker_state.json",
                        help="file state chống bắn trùng qua restart")
    parser.add_argument("--interval", type=float, default=60.0,
                        help="giây giữa 2 vòng quét (mặc định 60)")
    parser.add_argument("--once", action="store_true", help="quét 1 vòng rồi thoát")
    parser.add_argument("--dry-run", action="store_true",
                        help="chỉ in mốc sẽ bắn, không POST/không ghi state")
    parser.add_argument("--now", default=None,
                        help="ISO-8601/epoch để test mốc (mặc định giờ thật)")
    args = parser.parse_args(argv)
    if not args.fixtures and not args.fixtures_url:
        parser.error("cần --fixtures hoặc --fixtures-url (nguồn lịch thật)")

    fired = load_state(args.state)
    poster = lambda payload: post_evaluate(args.api_base, payload)  # noqa: E731
    while True:
        now_ts = parse_kickoff(args.now) if args.now else time.time()
        if now_ts is None:
            parser.error("--now không đọc được")
        try:
            fixtures = load_fixtures(args.fixtures, args.fixtures_url)
        except Exception as exc:
            print(json.dumps({"error": f"đọc lịch lỗi: {exc}"},
                             ensure_ascii=False), flush=True)
            if args.once:
                return 1
            time.sleep(args.interval)
            continue
        log = run_once(fixtures, now_ts, fired, poster, dry_run=args.dry_run)
        if not args.dry_run:
            save_state(args.state, fired)
        stamp = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
        for entry in log:
            print(json.dumps({"at": stamp, **entry}, ensure_ascii=False),
                  flush=True)
        if not log:
            print(json.dumps({"at": stamp, "action": "idle",
                              "matches": len(fixtures)}, ensure_ascii=False),
                  flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
