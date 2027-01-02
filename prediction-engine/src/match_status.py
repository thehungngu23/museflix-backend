"""Chuẩn hoá trạng thái trận dùng chung backend sync/cron/DataBooster.

Lỗi gốc 02/01/2027: mỗi nguồn ghi một kiểu (ESPN STATUS_FULL_TIME /
state=post, fixtures Node status=in+phase=halftime, API-Football
PST/CANC/ABD/SUSP, 365/FotMob postponed/cancelled...) và mỗi nơi tự
đoán lại, nên trận hoãn/hủy/tạm dừng/dở dang có thể kẹt IN_PLAY/HT
cũ, hoặc tệ hơn lọt vào DataBooster như trận đã xong (Elo/trọng tài
sai). Module này là MỘT bảng map duy nhất:

Canonical: SCHEDULED, DELAYED, IN_PLAY, HT, ET, PEN, SUSPENDED,
POSTPONED, CANCELLED, ABANDONED, FINISHED.

- PEN = đang đá luân lưu (live). API-Football "PEN" nghĩa là ĐÃ xong
  sau luân lưu, "P" mới là đang đá: truyền source="api-football"
  để phân biệt; không rõ nguồn thì "PEN" giữ nghĩa đã xong như
  worker cũ (FINISHED_STATUSES) để không phá sổ FINISHED.
- Ưu tiên khi nhiều trường mâu thuẫn (status/phase/statusDetail):
  POSTPONED/CANCELLED/ABANDONED > FINISHED > SUSPENDED >
  HT/ET/PEN > IN_PLAY > DELAYED > SCHEDULED. Ví dụ fixtures
  status=full + phase=canceled -> CANCELLED, không phải FINISHED.
- Chỉ FINISHED mới được ghi DataBooster (Elo + trọng tài);
  hoãn/hủy/bỏ dở/tạm dừng tuyệt đối không.

Cửa sổ Trực tiếp (Sếp chốt 21:53 02/01/2027):
- IN_PLAY/HT/ET/PEN: live tới kickoff+180m, quá trần là bản stale
  (nguồn kẹt), loại khỏi Trực tiếp, nhãn "Chờ cập nhật".
- SCHEDULED qua kickoff: dự phòng coi như đang đá trong
  [kickoff, kickoff+135m] khi có nguồn phát (sources>0); quá 15m
  vẫn không tín hiệu live thì nhãn "Chậm giờ/Chờ cập nhật" (vẫn
  giữ dự phòng tới +135m nếu có nguồn, quá +135m loại hẳn).
- POSTPONED nhãn "Trận hoãn", CANCELLED "Trận hủy",
  ABANDONED "Trận bỏ dở", SUSPENDED "Tạm dừng": không live,
  không Dự đoán như trận sắp đá.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, Optional

SCHEDULED = "SCHEDULED"
DELAYED = "DELAYED"
IN_PLAY = "IN_PLAY"
HT = "HT"
ET = "ET"
PEN = "PEN"
SUSPENDED = "SUSPENDED"
POSTPONED = "POSTPONED"
CANCELLED = "CANCELLED"
ABANDONED = "ABANDONED"
FINISHED = "FINISHED"

CANONICAL = (SCHEDULED, DELAYED, IN_PLAY, HT, ET, PEN, SUSPENDED,
             POSTPONED, CANCELLED, ABANDONED, FINISHED)
LIVE_STATUSES = (IN_PLAY, HT, ET, PEN)
TERMINAL_NOT_FINISHED = (POSTPONED, CANCELLED, ABANDONED)
# Không bắn mốc Dự đoán (EARLY/LINEUP/HT) và không ghi DataBooster.
NO_PREDICTION_STATUSES = TERMINAL_NOT_FINISHED + (SUSPENDED,)

LIVE_CAP_SEC = 180 * 60          # trần IN_PLAY/HT/ET/PEN từ kickoff
SCHEDULED_FALLBACK_SEC = 135 * 60  # SCHEDULED qua giờ dự phòng
DELAYED_AFTER_SEC = 15 * 60      # quá 15m không tín hiệu = chậm giờ

_LABELS = {
    SCHEDULED: "Sắp đá", DELAYED: "Chậm giờ", IN_PLAY: "Trực tiếp",
    HT: "Nghỉ giữa hiệp", ET: "Hiệp phụ", PEN: "Luân lưu",
    SUSPENDED: "Tạm dừng", POSTPONED: "Trận hoãn",
    CANCELLED: "Trận hủy", ABANDONED: "Trận bỏ dở",
    FINISHED: "Kết thúc",
}

# Khóa đã bỏ dấu/gạch: "STATUS_FULL_TIME" -> "status full time".
_MAP = {
    # Sắp đá
    "scheduled": SCHEDULED, "pre": SCHEDULED, "ns": SCHEDULED,
    "not started": SCHEDULED, "tbd": SCHEDULED, "upcoming": SCHEDULED,
    "status scheduled": SCHEDULED, "fixture": SCHEDULED,
    # Chậm giờ (chưa hoãn hẳn)
    "delayed": DELAYED, "status delayed": DELAYED,
    "delay": DELAYED, "late": DELAYED,
    # Đang đá
    "in": IN_PLAY, "in play": IN_PLAY, "inplay": IN_PLAY,
    "in progress": IN_PLAY, "live": IN_PLAY, "playing": IN_PLAY,
    "1h": IN_PLAY, "2h": IN_PLAY, "first half": IN_PLAY,
    "second half": IN_PLAY, "status in progress": IN_PLAY,
    "status first half": IN_PLAY, "status second half": IN_PLAY,
    # Nghỉ giữa hiệp / hiệp phụ / luân lưu đang đá
    "ht": HT, "halftime": HT, "half time": HT,
    "status halftime": HT, "status half time": HT,
    "et": ET, "extra time": ET, "status extra time": ET,
    "bt": ET, "break time": ET, "period break": ET,
    "p": PEN, "penalties": PEN, "penalty shootout": PEN,
    "status penalties": PEN, "status penalty shootout": PEN,
    "pen live": PEN, "shootout": PEN,
    # Tạm dừng / gián đoạn (có thể đá tiếp, chưa xong)
    "suspended": SUSPENDED, "status suspended": SUSPENDED,
    "susp": SUSPENDED, "interrupted": SUSPENDED, "int": SUSPENDED,
    "status interrupted": SUSPENDED,
    # Hoãn / hủy / bỏ dở: terminal nhưng KHÔNG phải kết thúc
    "postponed": POSTPONED, "status postponed": POSTPONED,
    "pst": POSTPONED, "postpone": POSTPONED,
    "cancelled": CANCELLED, "canceled": CANCELLED,
    "status cancelled": CANCELLED, "status canceled": CANCELLED,
    "canc": CANCELLED, "cancel": CANCELLED,
    "abandoned": ABANDONED, "status abandoned": ABANDONED,
    "abd": ABANDONED, "abandon": ABANDONED,
    # Kết thúc thật (AWD/WO = xử thắng/không đến sân: có kết quả
    # chính thức nhưng không đá; vẫn FINISHED cho sổ, Elo theo tỉ
    # số nguồn cấp nếu có — DataBooster vẫn đòi tỉ số thật).
    "finished": FINISHED, "full": FINISHED, "post": FINISHED,
    "ft": FINISHED, "full time": FINISHED,
    "status full time": FINISHED, "status final": FINISHED,
    "final": FINISHED, "ended": FINISHED, "aet": FINISHED,
    "after extra time": FINISHED, "awd": FINISHED, "wo": FINISHED,
    "walkover": FINISHED, "awarded": FINISHED,
    "pen finished": FINISHED, "finished pen": FINISHED,
    "status final pen": FINISHED, "status full time pen": FINISHED,
}

# "pen" trần: API-Football = đã xong sau luân lưu; nguồn khác ghi
# PEN cho pha luân lưu đang đá. Mặc định giữ nghĩa cũ của worker
# (FINISHED) trừ khi caller nói rõ pha đang đá bằng pen_live/P.
_PEN_BY_SOURCE = {"api-football": FINISHED, "apifootball": FINISHED,
                  "af": FINISHED}

_PRIORITY = (POSTPONED, CANCELLED, ABANDONED, FINISHED, SUSPENDED,
             HT, ET, PEN, IN_PLAY, DELAYED, SCHEDULED)


def _key(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def normalize_status(value: Any, source: Optional[str] = None) -> Optional[str]:
    """Một giá trị status thô -> canonical, rác/thiếu -> None."""
    key = _key(value)
    if not key:
        return None
    if key == "pen":
        return _PEN_BY_SOURCE.get(_key(source).replace(" ", "-"),
                                  FINISHED)
    if key in _MAP:
        return _MAP[key]
    # ESPN STATUS_* lạ: cắt tiền tố rồi tra lại (STATUS_POSTPONED...).
    if key.startswith("status "):
        return _MAP.get(key[len("status "):])
    return None


def canonical_status(values: Iterable[Any],
                     source: Optional[str] = None) -> Optional[str]:
    """Nhiều trường (status/phase/statusDetail...) -> canonical theo
    ưu tiên terminal > finished > suspended > ht/et/pen > live.
    Không trường nào nhận diện được -> None (caller tự quyết)."""
    found = set()
    for value in values or ():
        canon = normalize_status(value, source=source)
        if canon:
            found.add(canon)
    for canon in _PRIORITY:
        if canon in found:
            return canon
    return None


def status_from_match(match: Any,
                      source: Optional[str] = None) -> Optional[str]:
    """Canonical từ dict trận mọi nguồn: xét status/state/phase/
    statusDetail/detail ở cấp trận + match_data/fixture/info lồng."""
    if not isinstance(match, dict):
        return normalize_status(match, source=source)
    src = source or match.get("source") or match.get("provider")
    values = []
    for container in (match, match.get("match_data"),
                      match.get("fixture"), match.get("info")):
        if not isinstance(container, dict):
            continue
        for key in ("canonical_status", "status", "state", "phase",
                    "statusDetail", "status_detail", "detail",
                    "shortDetail", "match_status", "matchStatus"):
            if container.get(key) not in (None, ""):
                values.append(container[key])
        status_obj = container.get("status")
        if isinstance(status_obj, dict):
            values.extend(status_obj.get(k) for k in
                          ("short", "long", "name", "state", "detail"))
            type_obj = status_obj.get("type")
            if isinstance(type_obj, dict):
                values.extend(type_obj.get(k) for k in
                              ("name", "state", "detail", "shortDetail"))
    return canonical_status(values, source=src)


def label_vi(canonical: Optional[str]) -> str:
    return _LABELS.get(canonical or "", "Chờ cập nhật")


def is_finished(canonical: Optional[str]) -> bool:
    """Chỉ FINISHED mới ghi DataBooster/Elo/trọng tài."""
    return canonical == FINISHED


def classify_live(canonical: Optional[str], kickoff_ts: Optional[float],
                  now_ts: float, sources: int = 0) -> Dict[str, Any]:
    """Phân loại Trực tiếp theo cửa sổ Sếp chốt (xem docstring).

    Trả {status, is_live, provisional, delayed, label, reason}:
    provisional=True là SCHEDULED qua giờ được dự phòng coi đang đá
    nhờ có nguồn phát; delayed=True là quá 15m không tín hiệu.
    """
    status = canonical or SCHEDULED
    out = {"status": status, "is_live": False, "provisional": False,
           "delayed": False, "label": label_vi(status), "reason": ""}
    if status in TERMINAL_NOT_FINISHED or status in (SUSPENDED, FINISHED):
        out["reason"] = "terminal_or_suspended_not_live"
        return out
    age = None if kickoff_ts is None else now_ts - kickoff_ts
    if status in LIVE_STATUSES:
        if age is not None and age > LIVE_CAP_SEC:
            out.update(label="Chờ cập nhật",
                       reason="live_stale_over_kickoff_plus_180m")
            return out
        out.update(is_live=True, reason="source_live_within_180m")
        return out
    # SCHEDULED / DELAYED
    if age is None or age < 0:
        out["reason"] = "not_kicked_off"
        return out
    if age > DELAYED_AFTER_SEC:
        out.update(delayed=True, label="Chậm giờ/Chờ cập nhật")
    if age <= SCHEDULED_FALLBACK_SEC and sources > 0:
        out.update(is_live=True, provisional=True,
                   reason="scheduled_fallback_with_source")
        if not out["delayed"]:
            out["label"] = "Trực tiếp"
    else:
        out["reason"] = ("scheduled_no_source" if sources <= 0
                         else "scheduled_over_kickoff_plus_135m")
    return out


__all__ = [
    "SCHEDULED", "DELAYED", "IN_PLAY", "HT", "ET", "PEN", "SUSPENDED",
    "POSTPONED", "CANCELLED", "ABANDONED", "FINISHED", "CANONICAL",
    "LIVE_STATUSES", "TERMINAL_NOT_FINISHED", "NO_PREDICTION_STATUSES",
    "LIVE_CAP_SEC", "SCHEDULED_FALLBACK_SEC", "DELAYED_AFTER_SEC",
    "normalize_status", "canonical_status", "status_from_match",
    "label_vi", "is_finished", "classify_live",
]
