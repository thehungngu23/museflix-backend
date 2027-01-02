"""Worker quét lịch thi đấu, gọi POST /api/predictions/evaluate đúng mốc.

Bản Sếp yêu cầu 23:06 01/01/2027: tự động quét lịch và gọi evaluate ở
T-6h (EARLY), T-40m (LINEUP_CONFIRMED) và HT (HALF_TIME); trận kết thúc
(FT/AET/PEN/FINISHED) bắn thêm mốc FINISHED đúng 1 lần/trận tới
POST /api/predictions/finished để chốt sổ.

Nguồn lịch (crawler của Museflix ghi ra, worker chỉ đọc — không tự bịa
trận): file JSON ``--fixtures`` hoặc URL JSON ``--fixtures-url``. Mỗi trận:

    {"web_match_id": "...", "match_id": "...",
     "kickoff": "2027-01-02T20:00:00+07:00" (hoặc ms),
     "status": "NS|LIVE|HT|FT", "minute": 0, "has_lineup": false,
     "match_data": {...raw cho adapter...}, "odds_data": [...]}

ID chuẩn của trận là ``web_match_id`` (ID web Museflix dùng để đọc
GET /api/predictions/{id}) khi nguồn có cấp — ở cấp trận hoặc trong
``match_data``; thiếu mới rơi về ``match_id``/``id``. Mọi đường (xét mốc,
payload, log, khóa state chống bắn trùng, snapshot) đều dùng ID chuẩn
này, không trộn ID nội bộ của nguồn vào.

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
- FINISHED: nguồn báo FT/AET/PEN/FINISHED là bắn 1 lần/trận tới
  /api/predictions/finished, payload kèm nguyên ``match`` gốc (tỉ số/
  status thật của nguồn) để API chốt sổ; không cần kickoff, không hạn
  chót (chốt muộn vẫn đúng), và trận đã kết thúc không bắn bù
  EARLY/LINEUP/HALF_TIME nữa.
- Mỗi (ID chuẩn, mốc) bắn đúng 1 lần thành công: state file bền vững qua
  restart; POST lỗi không đánh dấu đã bắn, vòng sau thử lại (retry trong
  vòng có backoff). --dry-run chỉ in việc sẽ bắn, không POST/không ghi state.

Chạy:
    uvicorn src.api:app --host 0.0.0.0 --port 8000        # terminal 1
    python3 -m src.worker --fixtures data/fixtures.json   # terminal 2, lặp
    python3 -m src.worker --fixtures data/fixtures.json --once --dry-run
    python3 -m src.worker --snapshot snapshot.json [--now ISO] [--out out.json]
        [--snapshot-state state.json] [--shadow-log shadow.jsonl]

Worker duy nhất của hệ (worker.py gốc đã gộp vào đây 23:12 01/01/2027
và xóa): fixtures mode gọi evaluate, snapshot mode rank candidate có
sẵn qua PredictionService. Đừng tạo lại worker thứ hai ở gốc repo.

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
HT_CATCHUP_MAX_MINUTE = 65             # lỡ HT, đầu H2 vẫn bắn bù Lượt 3
FINISHED_STATUSES = ("FT", "AET", "PEN", "FINISHED")
TRIGGERS = ("EARLY", "LINEUP_CONFIRMED", "HALF_TIME", "FINISHED")
EVALUATE_PATH = "/api/predictions/evaluate"
FINISHED_PATH = "/api/predictions/finished"
_DEFAULT_BOOSTER = None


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
    # Date-only "2027-01-02" KHÔNG phải kickoff: hiểu thành nửa đêm UTC
    # làm mọi mốc EARLY/LINEUP/HT qua từ sáng và cron bắn 0 (lỗi thật
    # 02/01/2027). Thiếu giờ thì fail-closed trả None, log rõ thiếu kickoff.
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return None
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


_STATUS_MAP = {
    "SCHEDULED": "NS", "PRE": "NS", "NOT_STARTED": "NS", "TBD": "NS",
    "IN": "LIVE", "LIVE": "LIVE", "IN_PLAY": "LIVE", "1H": "LIVE",
    "2H": "LIVE", "ET": "LIVE", "POST": "FT", "FULL": "FT",
    "FULL_TIME": "FT", "FINISHED": "FINISHED",
    "FT": "FT", "AET": "AET", "PEN": "PEN", "HT": "HT",
    "HALF_TIME": "HT", "HALFTIME": "HT", "HALF-TIME": "HT",
    # Hoãn/hủy/bỏ dở/tạm dừng (02/01/2027): canonical rõ để
    # due_triggers không bắn EARLY/LINEUP/HT và không chốt sổ như
    # FINISHED. Bảng đầy đủ ở src/match_status.py.
    "POSTPONED": "POSTPONED", "PST": "POSTPONED",
    "CANCELLED": "CANCELLED", "CANCELED": "CANCELLED",
    "CANC": "CANCELLED", "ABANDONED": "ABANDONED", "ABD": "ABANDONED",
    "SUSPENDED": "SUSPENDED", "SUSP": "SUSPENDED",
    "INTERRUPTED": "SUSPENDED", "INT": "SUSPENDED",
    "DELAYED": "DELAYED",
}
# Status không bắn mốc Dự đoán nào và không phải FINISHED.
NO_TRIGGER_STATUSES = ("POSTPONED", "CANCELLED", "ABANDONED",
                       "SUSPENDED")


def _status(match: Dict[str, Any]) -> str:
    """Chuẩn hóa status, phase/statusDetail thắng status chung.

    Fixtures ESPN thật 02/01/2027 Brighton-Man Utd lúc HT:
    status="in", phase="halftime", statusDetail="HT". Bản cũ đọc
    status trước nên ra LIVE, is_ht=False, Lượt 3 không bao giờ bắn
    (estimated chỉ khi NS). FT vẫn thắng HT cũ/stale.
    """
    md = match.get("match_data") or {}
    if not isinstance(md, dict):
        md = {}
    values = []
    for src in (match, md):
        for key in ("phase", "statusDetail", "status_detail", "status"):
            raw = str(src.get(key) or "").strip().upper()
            if raw.startswith("STATUS_"):
                raw = raw[len("STATUS_"):]
            if raw:
                values.append(_STATUS_MAP.get(raw, raw))
    # Hoãn/hủy/bỏ dở thắng mọi trường còn lại (fixtures
    # status=full + phase=canceled là CANCELLED, không FINISHED);
    # tạm dừng thắng HT/LIVE cũ; DELAYED thắng SCHEDULED chung.
    for wanted in (NO_TRIGGER_STATUSES[:3], FINISHED_STATUSES,
                   ("SUSPENDED",), ("HT",), ("DELAYED",)):
        for value in values:
            if value in wanted:
                return value
    return values[-1] if values else "NS"


def _minute(match: Dict[str, Any]) -> int:
    md = match.get("match_data") or {}
    if not isinstance(md, dict):
        md = {}
    for src in (match, md):
        try:
            minute = int(float(src.get("minute")))
        except (TypeError, ValueError):
            continue
        if minute > 0:
            return minute
    return 0


def _has_lineup(match: Dict[str, Any]) -> Optional[bool]:
    md = match.get("match_data") or {}
    for src in (match, md):
        if "has_lineup" in src:
            return bool(src["has_lineup"])
    return None


def _web_match_id(match: Dict[str, Any]) -> Optional[str]:
    """web_match_id của nguồn (cấp trận hoặc trong match_data), dạng str."""
    md = match.get("match_data")
    for src in (match, md if isinstance(md, dict) else {}):
        value = src.get("web_match_id")
        if value is not None and str(value) != "":
            return str(value)
    return None


def _match_id(match: Dict[str, Any]) -> Optional[str]:
    """ID chuẩn của trận: web_match_id thắng match_id/id nội bộ.

    Web Museflix đọc dự đoán theo web_match_id nên payload/state/log
    phải khóa theo ID này; chỉ khi nguồn không cấp web_match_id mới
    dùng match_id/id như cũ. Luôn trả str để khóa state và payload
    khớp nhau kể cả khi nguồn cấp ID dạng số.
    """
    web = _web_match_id(match)
    if web is not None:
        return web
    md = match.get("match_data")
    for src in (match, md if isinstance(md, dict) else {}):
        for key in ("match_id", "id"):
            value = src.get(key)
            if value is not None and str(value) != "":
                return str(value)
    return None


def _norm_team(value: Any) -> str:
    import re as _re
    import unicodedata as _ud
    text = _ud.normalize("NFKD", str(value or ""))
    text = "".join(c for c in text if not _ud.combining(c)).lower()
    text = _re.sub(r"[^a-z0-9]+", " ", text.replace("&", " and ")).strip()
    text = _re.sub(r"\b(fc|afc|cf|sc|club|the)\b", " ", text)
    text = _re.sub(r"\s+", " ", text).strip()
    return {"brighton hove albion": "brighton",
            "brighton and hove albion": "brighton",
            "man utd": "manchester united",
            "man united": "manchester united",
            "man city": "manchester city",
            "tottenham hotspur": "tottenham",
            "wolverhampton wanderers": "wolverhampton",
            "wolves": "wolverhampton"}.get(text, text)


def dedupe_matches(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Khử trùng cùng trận nhiều ID (espn_ thắng af_ thắng mfx_ thắng
    s365_): khóa (môn, nhà chuẩn, khách chuẩn, kickoff giờ hoặc ngày).
    Bản thắng thiếu trường nào thì lấp từ bản thua, không ghi đè."""
    def priority(m):
        wid = str(_match_id(m) or "")
        for i, prefix in enumerate(("espn_", "af_", "mfx_", "s365_")):
            if wid.startswith(prefix):
                return i
        return 4

    best: Dict[Any, Dict[str, Any]] = {}
    order: List[Any] = []
    for m in matches or []:
        if not isinstance(m, dict):
            continue
        kick = parse_kickoff(m.get("kickoff") or m.get("kickoffMs")
                             or m.get("kickoff_ms"))
        when = int(kick // 3600) if kick else str(m.get("date") or "")[:10]
        home = m.get("home") if isinstance(m.get("home"), str) else ""
        away = m.get("away") if isinstance(m.get("away"), str) else ""
        if home and away:
            key = (str(m.get("sport") or "").lower(), _norm_team(home),
                   _norm_team(away), when)
        else:
            key = ("id", _match_id(m))
        if key not in best:
            best[key] = dict(m)
            order.append(key)
            continue
        cur = best[key]
        winner, loser = (dict(m), cur) if priority(m) < priority(cur) \
            else (cur, dict(m))
        for k, v in loser.items():
            if winner.get(k) in (None, "", [], {}) and v not in (None, "", [], {}):
                winner[k] = v
        best[key] = winner
    return [best[k] for k in order]


def due_triggers(match: Dict[str, Any], now_ts: float,
                 fired: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Các mốc đến hạn chưa bắn cho 1 trận tại now_ts.

    Trả list {trigger, reason, estimated?}; mốc đang chờ XI nằm ở
    reason="waiting_lineup" với due=False để log rõ, không bắn.
    """
    match_id = _match_id(match)
    kickoff_ts = parse_kickoff(
        match.get("kickoff") or match.get("kickoffMs")
        or match.get("kickoff_ms") or match.get("date"))
    if not match_id:
        return [{"trigger": None, "due": False,
                 "reason": "thiếu web_match_id/match_id, bỏ qua"}]
    status = _status(match)
    finished = status in FINISHED_STATUSES
    out: List[Dict[str, Any]] = []
    # Hoãn/hủy/bỏ dở/tạm dừng: không mốc Dự đoán, không FINISHED
    # (không ghi Elo/trọng tài như trận xong). Trận hoãn có lịch mới
    # thì nguồn cấp kickoff/status mới, vòng sau xét lại bình thường.
    if status in NO_TRIGGER_STATUSES:
        return [{"trigger": None, "due": False,
                 "reason": f"status {status}: không bắn Dự đoán/"
                           "FINISHED"}]

    def already(trigger: str) -> bool:
        record = fired.get(f"{match_id}:{trigger}")
        if record is None:
            return False
        # Evaluate 200 nhưng top_picks rỗng (odds khóa/candidate
        # rỗng lúc chuyển pha) chưa phải mốc xong: còn cửa sổ thì
        # vòng sau revalidate tiếp tới khi có kèo, SWR giữ kèo cũ
        # trong lúc chờ. FINISHED không cần kèo, bắn 1 lần là xong.
        if trigger != "FINISHED" and isinstance(record, dict) \
                and record.get("top_picks") == 0:
            return False
        return True

    # FINISHED — status kết thúc từ nguồn là chốt sổ đúng 1 lần/trận.
    # Không cần kickoff và không hạn chót; trận đã xong không bắn bù
    # các mốc trước trận/HT nữa.
    if finished:
        if not already("FINISHED"):
            out.append({"trigger": "FINISHED", "due": True,
                        "reason": f"status {status} từ nguồn, chốt sổ 1 lần"})
        return out
    if kickoff_ts is None:
        return [{"trigger": None, "due": False,
                 "reason": "thiếu kickoff, bỏ qua"}]

    # EARLY — T-6h, bắn bù trước bóng lăn, không hồi tố sau kickoff.
    if not already("EARLY"):
        if kickoff_ts - EARLY_LEAD_SEC <= now_ts < kickoff_ts:
            late = now_ts - (kickoff_ts - EARLY_LEAD_SEC)
            out.append({"trigger": "EARLY", "due": True,
                        "reason": "T-6h" if late < 300
                        else f"bắn bù EARLY (muộn {int(late // 60)}m, chưa bóng lăn)"})

    # LINEUP_CONFIRMED — T-40m, chờ XI thật tới T-10m.
    if not already("LINEUP_CONFIRMED"):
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
    if not already("HALF_TIME"):
        md = match.get("match_data") or {}
        is_ht = status in ("HT", "HALF_TIME") or bool(
            match.get("half_time") or md.get("half_time") or md.get("is_halftime"))
        if is_ht and now_ts <= kickoff_ts + HT_DEADLINE_AFTER_SEC:
            out.append({"trigger": "HALF_TIME", "due": True,
                        "reason": "status/phase HT từ nguồn"})
        elif (status == "LIVE" and 46 <= _minute(match) <= HT_CATCHUP_MAX_MINUTE
              and now_ts <= kickoff_ts + HT_DEADLINE_AFTER_SEC):
            # Cron */30 (hoặc Actions trễ) có thể nhảy qua trọn HT
            # ~15m: đầu H2 chưa từng bắn Lượt 3 thì bắn bù theo tỉ số/
            # phút thật, quá phút 65/+80m mới bỏ.
            out.append({"trigger": "HALF_TIME", "due": True,
                        "estimated": True,
                        "reason": "bắn bù Lượt 3 đầu H2 (lỡ cửa HT, "
                                  f"phút {_minute(match)} từ nguồn)"})
        elif (status in ("NS", "") and now_ts >= kickoff_ts + HT_ESTIMATE_AFTER_SEC
              and now_ts <= kickoff_ts + HT_DEADLINE_AFTER_SEC):
            out.append({"trigger": "HALF_TIME", "due": True, "estimated": True,
                        "reason": "ước lượng HT kickoff+50m (nguồn không có status live)"})
    return out


def _boost_referee(match_data: Dict[str, Any]) -> Dict[str, Any]:
    """Bắt buộc trước evaluate/CardsEngine: DataBooster gắn tên +
    stats trọng tài từ officials/general/refereeStats, finished
    ledger, Supabase referee_stats và data/referees.json. Import lười
    để fixtures mode vẫn nhẹ; lỗi booster không chặn POST, API còn
    boost lại lần nữa trong pipeline."""
    global _DEFAULT_BOOSTER
    try:
        if _DEFAULT_BOOSTER is None:
            from .collectors.data_booster import DataBooster
            _DEFAULT_BOOSTER = DataBooster()
        return _DEFAULT_BOOSTER.boost_context(match_data)
    except Exception:
        return match_data


def build_payload(match: Dict[str, Any], trigger: str) -> Dict[str, Any]:
    """Payload POST cho 1 mốc; gắn status/minute/has_lineup đúng mốc vào
    match_data để adapter nhận diện pha, không sửa dữ kiện gốc khác.

    ``match_id`` trong payload là ID chuẩn (web_match_id nếu nguồn có);
    ``web_match_id`` chỉ xuất hiện khi nguồn thật sự cấp. Payload mang
    ``trigger`` + ``endpoint`` để poster định tuyến: EARLY/LINEUP/HT tới
    /api/predictions/evaluate, FINISHED tới /api/predictions/finished
    kèm nguyên ``match`` gốc cho API chốt sổ theo tỉ số thật.
    """
    match_id = _match_id(match)
    web_match_id = _web_match_id(match)
    raw_md = match.get("match_data")
    if isinstance(raw_md, dict):
        match_data = copy.deepcopy(raw_md)
    else:
        match_data = {k: copy.deepcopy(v) for k, v in match.items()
                      if k not in ("web_match_id", "match_id", "id",
                                   "kickoff", "kickoffMs", "kickoff_ms",
                                   "odds_data")}
    if web_match_id is not None:
        match_data.setdefault("web_match_id", web_match_id)
    for key in ("officials", "general", "referee", "refereeStats",
                "referee_stats", "supplement", "info"):
        if match_data.get(key) in (None, "", [], {}) and \
                match.get(key) not in (None, "", [], {}):
            match_data[key] = copy.deepcopy(match[key])
    if isinstance(match.get("league"), str):
        match_data.setdefault("league_slug", match["league"])
    for side in ("home", "away"):
        name = match.get(side)
        if isinstance(name, str) and name:
            cur = match_data.get(side)
            if isinstance(cur, dict):
                cur.setdefault("name", name)
            elif not cur:
                match_data[side] = {"name": name}
    for src, dst in (("home_score", "home_score"), ("away_score", "away_score"),
                     ("homeScore", "home_score"), ("awayScore", "away_score")):
        if match_data.get(dst) in (None, "") and match.get(src) not in (None, ""):
            try:
                match_data[dst] = int(float(match[src]))
            except (TypeError, ValueError):
                pass
    if match.get("kickoff"):
        match_data.setdefault("kickoff", match["kickoff"])
    if isinstance(match.get("league"), dict):
        match_data.setdefault("league", match["league"])
    elif match.get("league"):
        # Mã giải chuỗi từ fixtures ("eng.1") là tên/mã, không phải
        # dict thông số giải adapter chờ: gắn league_name, không
        # gắn league chuỗi (evaluate từng 422 AttributeError).
        match_data.setdefault("league_name", str(match["league"]))
        if isinstance(match_data.get("league"), str):
            match_data.pop("league", None)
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
        if not match_data.get("minute"):
            match_data["minute"] = _minute(match) or 45
        match_data["is_halftime"] = True
    elif trigger == "FINISHED":
        status = _status(match)
        match_data["status"] = status if status in FINISHED_STATUSES else "FT"
        match_data.setdefault("minute", 90)
        match_data["is_finished"] = True
    if trigger != "FINISHED":
        _boost_referee(match_data)
    payload: Dict[str, Any] = {
        "match_id": match_id,
        "trigger": trigger,
        "endpoint": FINISHED_PATH if trigger == "FINISHED" else EVALUATE_PATH,
        "match_data": match_data,
        "odds_data": copy.deepcopy(match.get("odds_data") or []),
    }
    if web_match_id is not None:
        payload["web_match_id"] = web_match_id
    if trigger == "FINISHED":
        payload["match"] = copy.deepcopy(match)
    return payload


def _post_json(api_base: str, path: str, payload: Dict[str, Any],
               timeout: float = 20.0) -> Tuple[int, Dict[str, Any]]:
    url = api_base.rstrip("/") + path
    # trigger/endpoint là khóa định tuyến nội bộ của poster, không gửi
    # lên API (tránh vỡ schema request phía API).
    wire = {k: v for k, v in payload.items()
            if k not in ("trigger", "endpoint")}
    body = json.dumps(wire, ensure_ascii=False).encode("utf-8")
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


def post_evaluate(api_base: str, payload: Dict[str, Any],
                  timeout: float = 20.0) -> Tuple[int, Dict[str, Any]]:
    return _post_json(api_base, EVALUATE_PATH, payload, timeout=timeout)


def post_finished(api_base: str, payload: Dict[str, Any],
                  timeout: float = 20.0) -> Tuple[int, Dict[str, Any]]:
    return _post_json(api_base, FINISHED_PATH, payload, timeout=timeout)


def post_payload(api_base: str, payload: Dict[str, Any],
                 timeout: float = 20.0) -> Tuple[int, Dict[str, Any]]:
    """Poster mặc định của fixtures mode: định tuyến theo payload.

    Chỉ hai endpoint đã biết; payload lạ/thiếu endpoint rơi về evaluate
    như hành vi cũ, riêng trigger FINISHED luôn tới /finished.
    """
    path = payload.get("endpoint")
    if path not in (EVALUATE_PATH, FINISHED_PATH):
        path = (FINISHED_PATH if payload.get("trigger") == "FINISHED"
                else EVALUATE_PATH)
    return _post_json(api_base, path, payload, timeout=timeout)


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
    """Một vòng quét: bắn mọi mốc đến hạn, ghi fired khi POST thành công.

    Log và khóa state đều theo ID chuẩn (web_match_id nếu có) để khớp
    due_triggers/build_payload; FINISHED đi qua cùng poster, payload tự
    mang endpoint /api/predictions/finished + nguyên ``match`` gốc.
    """
    log: List[Dict[str, Any]] = []
    for match in dedupe_matches(fixtures):
        match_id = _match_id(match)
        web_match_id = _web_match_id(match)
        for item in due_triggers(match, now_ts, fired):
            entry = {"match_id": match_id, "trigger": item["trigger"],
                     "reason": item["reason"]}
            if web_match_id is not None:
                entry["web_match_id"] = web_match_id
            if not item["due"]:
                entry["action"] = "wait" if item["trigger"] else "skip"
                log.append(entry)
                continue
            # Evaluate không odds là pick rác/fail-closed rỗng và có
            # thể đè SWR tốt: fail-closed tại worker (bước workflow
            # chạy worker trên active_matches trần thành vô hại, vòng
            # thật đi qua prediction_cron đã nạp odds). FINISHED
            # không cần odds.
            if item["trigger"] != "FINISHED" and not (match.get("odds_data") or []):
                entry["action"] = "skip_no_odds"
                entry["reason"] = (item["reason"] +
                                   " | thiếu odds_data, không evaluate chay")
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
                record = {
                    "match_id": match_id,
                    "trigger": item["trigger"],
                    "fired_at": datetime.fromtimestamp(
                        now_ts, tz=timezone.utc).isoformat(),
                    "reason": item["reason"],
                    "estimated": bool(item.get("estimated")),
                    "top_picks": len(resp.get("top_picks") or []),
                }
                if web_match_id is not None:
                    record["web_match_id"] = web_match_id
                fired[f"{match_id}:{item['trigger']}"] = record
                entry["action"] = "fired"
                entry["top_picks"] = len(resp.get("top_picks") or [])
                if "settled" in resp:
                    settled = resp["settled"]
                    entry["settled"] = (settled if isinstance(settled, int)
                                         else len(settled or []))
            else:
                entry["action"] = "failed_will_retry_next_scan"
                entry["error"] = resp.get("error") or resp.get("detail") or resp
            log.append(entry)
    return log



# ==============================================================================
# SNAPSHOT MODE (gộp từ worker.py gốc lane C, xóa bản thừa 23:12 01/01/2027)
# Worker duy nhất là file này. Hai chế độ, một entry point:
# - fixtures mode (mặc định): quét lịch -> POST /api/predictions/evaluate.
# - snapshot mode (--snapshot): một vòng trên snapshot candidate có sẵn
#   (candidates/candidates_by_phase) qua PredictionService + StateManager:
#   luật vào sổ (trận đã đá lúc capture đầu bị bỏ), advance 4 pha, SWR giữ
#   kèo khi odds khóa, shadow log calibration. Không POST evaluate.
# ==============================================================================

def _snapshot_deps():
    """Import lười: fixtures mode giữ stdlib-only, không kéo ranker/service."""
    from .core.ranker import append_shadow_log
    from .core.state_manager import (
        PHASES, StateManager, EARLY_LEAD_SEC, LINEUP_LEAD_SEC, to_ts)
    from .service import PredictionService, TITLE, SCORE_NOTE
    return (append_shadow_log, PHASES, StateManager, EARLY_LEAD_SEC,
            LINEUP_LEAD_SEC, to_ts, PredictionService, TITLE, SCORE_NOTE)


def due_snapshot_actions(state, now_ts):
    """Việc đến hạn cho 1 trận tại thời điểm now (theo lịch kích hoạt)."""
    (_, PHASES, _, EARLY_LEAD_SEC, LINEUP_LEAD_SEC, _, _, _, _) = \
        _snapshot_deps()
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



def run_snapshot_once(snapshot, now=None, service=None, shadow_log_path=None):
    """Một vòng worker trên snapshot dict. Trả payload khung hiển thị."""
    (append_shadow_log, _, _, _, _, to_ts, PredictionService,
     TITLE, SCORE_NOTE) = _snapshot_deps()
    snapshot = snapshot or {}
    now_value = now if now is not None else snapshot.get("now")
    now_ts = to_ts(now_value) if now_value is not None else time.time()
    service = service or PredictionService(config=snapshot.get("config"))
    results = []

    for match in snapshot.get("matches") or []:
        # Cùng luật ID chuẩn với fixtures mode: web_match_id thắng.
        match_id = _match_id(match)
        web_match_id = _web_match_id(match)
        if not match_id or not match.get("kickoff"):
            results.append({"match_id": match_id,
                            "error": "Thiếu web_match_id/match_id/kickoff, "
                                     "bỏ qua."})
            continue
        # Capture đầu quyết định vào sổ hay bỏ (trận mới đá bỏ khỏi sổ).
        state = service.state.register_match(
            match_id, match["kickoff"], now=now_ts,
            home=match.get("home", ""), away=match.get("away", ""))
        if not state.in_ledger:
            results.append({"match_id": match_id, "in_ledger": False,
                            "excluded_reason": state.excluded_reason})
            continue

        actions = due_snapshot_actions(state, now_ts)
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
        if web_match_id is not None:
            entry["web_match_id"] = web_match_id
        if active and candidates:
            context = dict(match.get("context") or {})
            context["match_id"] = match_id
            if web_match_id is not None:
                context.setdefault("web_match_id", web_match_id)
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



def _run_snapshot_cli(args) -> int:
    """CLI snapshot mode: --snapshot file [--now --out --snapshot-state
    --shadow-log]. State là StateManager JSON (khác --state chống bắn
    trùng của fixtures mode)."""
    (_, _, StateManager, _, _, _, PredictionService, _, _) = \
        _snapshot_deps()
    with open(args.snapshot, encoding="utf-8") as fh:
        snapshot = json.load(fh)
    service = PredictionService(config=snapshot.get("config"))
    if args.snapshot_state and os.path.exists(args.snapshot_state):
        with open(args.snapshot_state, encoding="utf-8") as fh:
            service.state = StateManager.from_dict(json.load(fh))
    payload = run_snapshot_once(snapshot, now=args.now, service=service,
                                shadow_log_path=args.shadow_log)
    payload.pop("_service", None)
    if args.snapshot_state:
        with open(args.snapshot_state, "w", encoding="utf-8") as fh:
            json.dump(service.state.to_dict(), fh,
                      ensure_ascii=False, indent=2)
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Worker DỰ ĐOÁN CỦA MUSE: quét lịch, gọi evaluate "
                    "T-6h / T-40m / HT và finished khi trận kết thúc")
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
    parser.add_argument("--snapshot", default=None,
                        help="snapshot mode: file snapshot JSON candidate, "
                             "chạy 1 vòng qua PredictionService rồi thoát")
    parser.add_argument("--out", default=None,
                        help="snapshot mode: ghi payload ra file JSON")
    parser.add_argument("--snapshot-state", default=None,
                        help="snapshot mode: file StateManager JSON")
    parser.add_argument("--shadow-log", default=None,
                        help="snapshot mode: file JSONL shadow log")
    args = parser.parse_args(argv)
    if args.snapshot:
        return _run_snapshot_cli(args)
    if not args.fixtures and not args.fixtures_url:
        parser.error("cần --fixtures/--fixtures-url (nguồn lịch thật) "
                     "hoặc --snapshot")

    fired = load_state(args.state)
    # post_payload định tuyến evaluate vs finished theo payload.
    poster = lambda payload: post_payload(args.api_base, payload)  # noqa: E731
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
