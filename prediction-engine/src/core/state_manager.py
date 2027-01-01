"""State manager 4 pha cho DỰ ĐOÁN CỦA MUSE — lane C.

Sếp chốt 4 trạng thái: EARLY, LINEUP_CONFIRMED, IN_PLAY, HALF_TIME.
Kích hoạt: EARLY ở T-6h, LINEUP_CONFIRMED ở T-40m khi XI chính thức,
IN_PLAY lúc bóng lăn, HALF_TIME lúc nghỉ giữa hiệp.

Luật áp đầy đủ:
- Trận mới đá bỏ khỏi sổ: chỉ trận chưa bóng lăn lúc capture đầu mới vào
  sổ; trận đã vào sổ thì đi đủ 4 pha, không bị loại giữa chừng.
- Mỗi pha lưu pick riêng; hiển thị rõ kèo pha trước + kèo pha hiện tại
  nên vào (vd "Kèo hiệp 1: giữ nguyên ..." / "Kèo hiệp 2 nên vào: ..."),
  không nói "giữ kèo" chung chung.
- Stale-While-Revalidate: odds khóa/stale thì giữ pick cũ kèm nhãn tuổi
  + cờ revalidate nền, không bao giờ trống kèo khi đã có pick.
- Pick lưu kèm score + confidence_label (TÍN CAO/CÂN NHẮC/THAM KHẢO)
  + tỷ lệ ăn thắng/hòa/thua. Score != xác suất thắng.
"""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone

PHASES = ("EARLY", "LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME")

PHASE_LABELS = {
    "EARLY": "Sớm (T-6h)",
    "LINEUP_CONFIRMED": "Đội hình chính thức (T-40m)",
    "IN_PLAY": "Đang đá (hiệp 1)",
    "HALF_TIME": "Nghỉ giữa hiệp (chuẩn bị hiệp 2)",
}

# Nhãn hiển thị kèo pha trước / pha hiện tại — rõ ràng từng pha.
_PREVIOUS_LABEL = {
    "LINEUP_CONFIRMED": "Kèo pha sớm (trước đội hình): giữ nguyên",
    "IN_PLAY": "Kèo trước trận (đội hình chính thức): giữ nguyên",
    "HALF_TIME": "Kèo hiệp 1: giữ nguyên",
}
_CURRENT_LABEL = {
    "EARLY": "Kèo pha sớm nên vào",
    "LINEUP_CONFIRMED": "Kèo sau đội hình chính thức nên vào",
    "IN_PLAY": "Kèo hiệp 1 nên vào",
    "HALF_TIME": "Kèo hiệp 2 nên vào",
}

EARLY_LEAD_SEC = 6 * 3600       # T-6h
LINEUP_LEAD_SEC = 40 * 60       # T-40m
DEFAULT_STALE_SEC = 900         # odds cũ hơn 15 phút coi là stale


def to_ts(value) -> float:
    """Chấp nhận epoch, datetime, hoặc ISO-8601 string -> epoch giây."""
    if value is None:
        return time.time()
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    text = str(value).strip()
    try:
        return float(text)  # epoch dạng chuỗi từ CLI/query
    except ValueError:
        pass
    text = text.replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _age_label(age_sec) -> str:
    age = max(0, int(age_sec or 0))
    if age < 60:
        return "odds %ds trước" % age
    if age < 3600:
        return "odds %d phút trước" % (age // 60)
    return "odds %.1f giờ trước" % (age / 3600.0)


@dataclass
class MatchState:
    match_id: str
    kickoff_ts: float
    home: str = ""
    away: str = ""
    phase: str = "EARLY"
    in_ledger: bool = True
    excluded_reason: str = ""
    picks: dict = field(default_factory=dict)      # phase -> pick record
    history: list = field(default_factory=list)    # nhật ký chuyển pha/pick
    lineup_confirmed: bool = False
    revalidate_pending: bool = False
    last_odds_ts: float = 0.0

    def to_dict(self):
        return deepcopy(self.__dict__)

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: v for k, v in data.items()
                      if k in cls.__dataclass_fields__})


class StateManager:
    """Máy trạng thái 4 pha + sổ pick + SWR cho nhiều trận."""

    def __init__(self, stale_sec=DEFAULT_STALE_SEC):
        self.stale_sec = stale_sec
        self.matches = {}

    # ---------------------------------------------------------- vào sổ
    def register_match(self, match_id, kickoff, now=None, home="", away=""):
        """Capture đầu: trận đã bóng lăn thì bỏ khỏi sổ; chưa đá thì vào sổ.

        Trận đã có trong sổ: trả nguyên trạng (đi đủ 4 pha, không loại).
        """
        now_ts = to_ts(now)
        kickoff_ts = to_ts(kickoff)
        existing = self.matches.get(str(match_id))
        if existing is not None:
            return existing
        state = MatchState(match_id=str(match_id), kickoff_ts=kickoff_ts,
                           home=home or "", away=away or "")
        if now_ts >= kickoff_ts:
            state.in_ledger = False
            state.excluded_reason = (
                "Trận đã bóng lăn lúc capture đầu — bỏ khỏi sổ "
                "(chỉ trận chưa đá mới vào sổ).")
            state.history.append({"event": "excluded", "at": now_ts,
                                  "reason": state.excluded_reason})
        else:
            state.history.append({"event": "entered_ledger", "at": now_ts,
                                  "kickoff_ts": kickoff_ts})
        self.matches[state.match_id] = state
        return state

    def get(self, match_id):
        return self.matches.get(str(match_id))

    # ---------------------------------------------------------- chuyển pha
    def due_phase(self, state, now=None, lineup_confirmed=False,
                  half_time=False, match_minute=None):
        """Pha đáng lẽ đang ở, theo thời gian + sự kiện XI/kickoff/HT."""
        now_ts = to_ts(now)
        if half_time or (match_minute is not None and match_minute >= 45
                         and now_ts >= state.kickoff_ts):
            return "HALF_TIME"
        if now_ts >= state.kickoff_ts:
            return "IN_PLAY"
        if lineup_confirmed or state.lineup_confirmed:
            return "LINEUP_CONFIRMED"
        return "EARLY"

    def can_transition(self, state, target, now=None, lineup_confirmed=False,
                       half_time=False, match_minute=None):
        """Guard chuyển pha. Trả (được_phép, lý_do)."""
        now_ts = to_ts(now)
        if target not in PHASES:
            return False, "Pha không hợp lệ: %s" % target
        if not state.in_ledger:
            return False, "Trận ngoài sổ, không chuyển pha."
        cur, tgt = PHASES.index(state.phase), PHASES.index(target)
        if tgt < cur:
            return False, "Không lùi pha (%s -> %s)." % (state.phase, target)
        if tgt == cur:
            return True, "Đang ở pha %s." % target
        if target == "LINEUP_CONFIRMED":
            if not (lineup_confirmed or state.lineup_confirmed):
                return False, "Chưa có XI chính thức, chưa vào LINEUP_CONFIRMED."
            if now_ts >= state.kickoff_ts:
                return False, "Đã bóng lăn, bỏ qua LINEUP_CONFIRMED sang IN_PLAY."
        if target == "IN_PLAY" and now_ts < state.kickoff_ts:
            return False, "Chưa tới giờ bóng lăn."
        if target == "HALF_TIME":
            if now_ts < state.kickoff_ts:
                return False, "Trận chưa đá, chưa có nghỉ giữa hiệp."
            if not (half_time or (match_minute is not None and match_minute >= 45)):
                return False, "Chưa tới nghỉ giữa hiệp (cần sự kiện HT hoặc phút >=45)."
        return True, "OK"

    def transition(self, match_id, target, now=None, lineup_confirmed=False,
                   half_time=False, match_minute=None):
        state = self.get(match_id)
        if state is None:
            return {"ok": False, "reason": "Không thấy trận %s" % match_id}
        if lineup_confirmed:
            state.lineup_confirmed = True
        ok, reason = self.can_transition(state, target, now, lineup_confirmed,
                                         half_time, match_minute)
        if not ok:
            return {"ok": False, "reason": reason, "phase": state.phase}
        if state.phase != target:
            state.history.append({"event": "phase", "from": state.phase,
                                  "to": target, "at": to_ts(now)})
            state.phase = target
        return {"ok": True, "reason": reason, "phase": state.phase}

    def advance(self, match_id, now=None, lineup_confirmed=False,
                half_time=False, match_minute=None):
        """Tự chuyển tới pha đến hạn (đi tuần tự, ghi nhật ký từng bước)."""
        state = self.get(match_id)
        if state is None or not state.in_ledger:
            return {"ok": False, "reason": "Trận ngoài sổ hoặc không tồn tại.",
                    "phase": getattr(state, "phase", None)}
        if lineup_confirmed:
            state.lineup_confirmed = True
        target = self.due_phase(state, now, lineup_confirmed, half_time,
                                match_minute)
        # Đi từng pha một để sổ đủ dấu vết 4 pha; pha bị sự kiện nhảy qua
        # (vd XI xác nhận sát giờ đá) vẫn ghi "skipped_by_event".
        while PHASES.index(state.phase) < PHASES.index(target):
            nxt = PHASES[PHASES.index(state.phase) + 1]
            ok, reason = self.can_transition(state, nxt, now, lineup_confirmed,
                                             half_time, match_minute)
            if ok:
                self.transition(match_id, nxt, now, lineup_confirmed,
                                half_time, match_minute)
            else:
                state.history.append({"event": "phase_skipped_by_event",
                                      "phase": nxt, "at": to_ts(now),
                                      "reason": reason})
                state.phase = nxt
        return {"ok": True, "phase": state.phase,
                "active": self.is_active(state, now)}

    def is_active(self, state, now=None) -> bool:
        """EARLY chỉ kích hoạt từ T-6h; các pha sau luôn active."""
        if state.phase != "EARLY":
            return True
        return to_ts(now) >= state.kickoff_ts - EARLY_LEAD_SEC

    def activation_schedule(self, state):
        """Lịch kích hoạt worker cho 1 trận."""
        return [
            {"phase": "EARLY", "at_ts": state.kickoff_ts - EARLY_LEAD_SEC,
             "trigger": "T-6h"},
            {"phase": "LINEUP_CONFIRMED",
             "at_ts": state.kickoff_ts - LINEUP_LEAD_SEC,
             "trigger": "T-40m + XI chính thức"},
            {"phase": "IN_PLAY", "at_ts": state.kickoff_ts,
             "trigger": "kickoff"},
            {"phase": "HALF_TIME", "at_ts": state.kickoff_ts + 50 * 60,
             "trigger": "HT (sự kiện nghỉ giữa hiệp; +50m chỉ là mốc dự kiến)"},
        ]

    # ---------------------------------------------------------- pick + SWR
    def update_pick(self, match_id, phase, pick, now=None, odds_locked=False,
                    stale_sec=None, odds_ts=None):
        """Ghi pick cho 1 pha theo Stale-While-Revalidate.

        Odds khóa/stale mà đã có pick cũ (pha này hoặc pha trước): giữ pick
        cũ, gắn nhãn tuổi + revalidate_pending=True, KHÔNG ghi đè, không
        trống kèo. Odds tươi: ghi pick mới, tắt cờ revalidate.
        """
        state = self.get(match_id)
        if state is None:
            return {"ok": False, "reason": "Không thấy trận %s" % match_id}
        if not state.in_ledger:
            return {"ok": False, "reason": state.excluded_reason}
        if phase not in PHASES:
            return {"ok": False, "reason": "Pha không hợp lệ: %s" % phase}
        now_ts = to_ts(now)
        if stale_sec is None:
            stale_sec = (pick or {}).get("stale_sec", 0)
        stale_sec = float(stale_sec or 0)
        is_stale = bool(odds_locked or (pick or {}).get("odds_locked")
                        or stale_sec > self.stale_sec)

        existing = state.picks.get(phase) or self._latest_pick_before(state, phase)
        if is_stale and existing:
            kept = deepcopy(existing)
            age = now_ts - float(kept.get("captured_at") or now_ts)
            kept["swr_kept"] = True
            kept["odds_locked"] = bool(odds_locked)
            kept["stale_age_sec"] = int(max(age, stale_sec))
            kept["stale_label"] = (
                "Giữ kèo cũ (%s%s) — odds đang %s, đang revalidate nền."
                % (_age_label(max(age, stale_sec)),
                   ", pha %s" % kept.get("phase"),
                   "khóa" if odds_locked else "stale"))
            kept["revalidate_pending"] = True
            state.picks[phase] = kept
            state.revalidate_pending = True
            state.history.append({"event": "swr_keep", "phase": phase,
                                  "at": now_ts, "stale_sec": stale_sec,
                                  "odds_locked": bool(odds_locked)})
            return {"ok": True, "kept_stale": True, "pick": kept,
                    "revalidate_pending": True}

        if not pick:
            # Không có pick mới mà cũng không có pick cũ: báo thiếu, không bịa.
            return {"ok": False, "reason": "Không có pick để ghi.",
                    "kept_stale": False}
        record = deepcopy(pick)
        record.update({
            "phase": phase,
            "captured_at": now_ts,
            "odds_ts": to_ts(odds_ts) if odds_ts else now_ts - stale_sec,
            "stale_sec": stale_sec,
            "swr_kept": False,
            "revalidate_pending": bool(is_stale),
            "stale_label": (_age_label(stale_sec) + " — odds stale, đang "
                            "revalidate nền.") if is_stale else _age_label(stale_sec),
            # Nhãn phân tầng + score + tỷ lệ ăn luôn đi kèm pick.
            "confidence_label": record.get("confidence_label")
                                or record.get("label"),
            "score": record.get("score"),
            "win_push_lose": {
                "p_win": record.get("p_win"), "p_push": record.get("p_push"),
                "p_lose": record.get("p_lose")},
        })
        state.picks[phase] = record
        state.last_odds_ts = record["odds_ts"]
        state.revalidate_pending = bool(is_stale)
        state.history.append({"event": "pick", "phase": phase, "at": now_ts,
                              "label": record["confidence_label"],
                              "score": record["score"]})
        return {"ok": True, "kept_stale": False, "pick": record,
                "revalidate_pending": state.revalidate_pending}

    def _latest_pick_before(self, state, phase):
        idx = PHASES.index(phase)
        for prev in reversed(PHASES[:idx]):
            if prev in state.picks:
                return state.picks[prev]
        return None

    # ---------------------------------------------------------- hiển thị
    def get_display(self, match_id, now=None):
        """Khung hiển thị: kèo pha trước + kèo pha hiện tại nên vào.

        Không bao giờ trống kèo nếu đã từng có pick (SWR giữ kèo cũ).
        """
        state = self.get(match_id)
        if state is None:
            return {"ok": False, "reason": "Không thấy trận %s" % match_id}
        now_ts = to_ts(now)
        phase = state.phase
        current = state.picks.get(phase)
        previous = self._latest_pick_before(state, phase)
        display_current, current_is_kept = current, False
        if display_current is None and previous is not None:
            display_current = deepcopy(previous)
            display_current["swr_kept"] = True
            display_current["revalidate_pending"] = True
            age = now_ts - float(previous.get("captured_at") or now_ts)
            display_current["stale_age_sec"] = int(age)
            display_current["stale_label"] = (
                "Chưa có kèo pha %s (odds khóa/chưa revalidate xong) — tạm "
                "giữ kèo pha trước (%s)." % (phase, _age_label(age)))
            current_is_kept = True

        def block(label, pick):
            if pick is None:
                return {"label": label, "pick": None,
                        "text": "%s: chưa có kèo." % label}
            desc = pick.get("description") or "%s %s %s @%s" % (
                pick.get("family") or pick.get("market"), pick.get("side"),
                pick.get("line") or "", pick.get("odd"))
            text = "%s: %s — %s (score %s, thắng/hòa/thua %s/%s/%s)" % (
                label, desc, pick.get("confidence_label") or pick.get("label"),
                pick.get("score"),
                _pct(pick.get("p_win")), _pct(pick.get("p_push")),
                _pct(pick.get("p_lose")))
            if pick.get("stale_label"):
                text += ". " + pick["stale_label"]
            return {"label": label, "pick": pick, "text": text}

        return {
            "ok": True,
            "match_id": state.match_id,
            "home": state.home, "away": state.away,
            "kickoff_ts": state.kickoff_ts,
            "phase": phase,
            "phase_label": PHASE_LABELS[phase],
            "active": self.is_active(state, now_ts),
            "in_ledger": state.in_ledger,
            "excluded_reason": state.excluded_reason,
            "previous": block(_PREVIOUS_LABEL.get(phase, "Kèo pha trước: giữ nguyên"),
                              previous) if previous or phase != "EARLY" else None,
            "current": block(_CURRENT_LABEL[phase], display_current),
            "current_is_swr_kept": current_is_kept,
            "revalidate_pending": bool(state.revalidate_pending or current_is_kept),
            "score_note": "Score = clamp(S_prob<=45 + S_edge<=25 + S_market<=15 + S_context<=15 - P_risk<=25, 0, 100), không phải xác suất thắng.",
        }

    def list_display(self, now=None, only_ledger=True):
        out = []
        for state in self.matches.values():
            if only_ledger and not state.in_ledger:
                continue
            out.append(self.get_display(state.match_id, now))
        return out

    # ---------------------------------------------------------- lưu/nạp
    def to_dict(self):
        return {"stale_sec": self.stale_sec,
                "matches": {k: v.to_dict() for k, v in self.matches.items()}}

    @classmethod
    def from_dict(cls, data):
        mgr = cls(stale_sec=(data or {}).get("stale_sec", DEFAULT_STALE_SEC))
        for match_id, raw in ((data or {}).get("matches") or {}).items():
            mgr.matches[str(match_id)] = MatchState.from_dict(raw)
        return mgr


def _pct(value):
    try:
        return "%.1f%%" % (float(value) * 100)
    except (TypeError, ValueError):
        return "?"
