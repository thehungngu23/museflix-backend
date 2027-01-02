"""DataBooster: tích lũy dữ kiện thật từ trận ĐÃ kết thúc vào SQLite.

Mục đích: bổ sung (boost) hai lớp dữ kiện hay thiếu ở snapshot trước trận
— thống kê trọng tài và đối đầu trực tiếp (H2H) — bằng cách ghi mỗi trận
đã đá xong đúng một lần rồi tổng hợp lại khi cần:

- ``process_finished_match(match) -> bool``: ghi 1 trận đã kết thúc.
  Idempotent: trận đã có (theo ``match_id``/``fixture_id`` nếu nguồn cấp,
  ngược lại theo ngày + giải + cặp đội) thì trả ``False`` và KHÔNG ghi
  đè/không đếm trùng; ghi mới trả ``True``. Bản ghi đầu tiên thắng —
  sửa tỉ số sai phải xử lý ngoài lớp này, không âm thầm ghi đè.
- ``get_referee_stats(name)``: ``{name, n, avg_cards, avg_fouls, ...}``
  đúng contract cards engine đang đọc (``avg_cards`` là điểm thẻ
  vàng + 2*đỏ, khớp pipeline/build_dataset). Chưa có dữ kiện -> ``None``
  (fail-closed, không bịa trung bình).
- Elo động (02/01/2027, src/team_ratings.py): mỗi trận ghi qua đây
  cập nhật ``team_ratings`` đúng một lần (sổ applied theo match_key,
  POST lại không cộng delta hai lần; trận đá trước mốc seed BXH bị
  bỏ qua để không đếm trùng). Lọc đa giải (Sếp 19:27): chỉ Domestic
  League + UCL/UEL/UECL cập nhật Elo; Carabao/FA/Copa/giao hữu vẫn
  vào sổ trọng tài/H2H nhưng Elo delta=0. ``get_elo`` trận cúp mượn
  rating giải chính.
- ``get_h2h(home, away)``: tổng hợp định hướng theo đội nhà/khách của
  trận SẮP đá (đảo sân vẫn quy về đúng phía), kèm ``goals``/``cards``/
  ``corners`` đúng shape engine đọc và danh sách trận gốc mới nhất trước.
  Chưa gặp nhau -> ``n=0``, ``matches=[]``.

Đường dẫn DB: tham số ``db_path`` > env ``MUSE_DATA_BOOSTER_DB`` >
``DATA_BOOSTER_DB_PATH`` > ``MUSE_PREDICTIONS_DB`` (env sẵn có của
pipeline/api, dùng chung file DB dự đoán, bảng riêng có tiền tố
``data_booster_``) > ``data/muse_predictions.db`` ở gốc engine.
Khởi tạo tự động: tạo thư mục + bảng + index ngay trong ``__init__``,
gọi lại nhiều lần không sao. ``db_path=":memory:"`` giữ một connection
dùng chung như ``src/storage.py``.

Thiếu dữ kiện để ``None``, tuyệt đối không coi là 0: trận không có số
thẻ/phạm lỗi/góc vẫn vào H2H bàn thắng, nhưng không vào mẫu số của
trung bình thẻ/phạm lỗi/góc (mẫu riêng ghi ở ``n_cards``/``n_fouls``/
``n_corners``). Điểm thẻ chỉ tính khi có cả vàng lẫn đỏ, hoặc nguồn cấp
thẳng card points; chỉ có vàng thì không tự suy đỏ = 0.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from ..match_status import FINISHED as _CANON_FINISHED
    from ..match_status import status_from_match
    from ..storage import BOOSTER_COLUMNS, BOOSTER_TABLE_SQL
    from ..supabase_store import SupabaseStore
    from ..team_ratings import TeamRatingStore
except ImportError:  # import thẳng module (không qua package src)
    from match_status import FINISHED as _CANON_FINISHED  # type: ignore
    from match_status import status_from_match  # type: ignore
    from storage import BOOSTER_COLUMNS, BOOSTER_TABLE_SQL  # type: ignore
    from supabase_store import SupabaseStore  # type: ignore
    from team_ratings import TeamRatingStore  # type: ignore

_AUTO = object()

ENV_DB_PATH = "MUSE_DATA_BOOSTER_DB"
_ENV_FALLBACKS = ("DATA_BOOSTER_DB_PATH", "MUSE_PREDICTIONS_DB")
_DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / \
    "muse_predictions.db"
_TABLE = "data_booster_finished_matches"
_REFEREES_JSON = Path(__file__).resolve().parents[2] / "data" / "referees.json"
_referee_seed_cache = None

# Trạng thái rõ ràng CHƯA kết thúc: process_finished_match từ chối để
# tỉ số live/dở dang không lọt vào thống kê trọng tài/H2H.
_UNFINISHED = {
    "scheduled", "not started", "ns", "tbd", "postponed", "cancelled",
    "canceled", "abandoned", "live", "in play", "in progress",
    "first half", "second half", "half time", "halftime", "ht",
    "early", "lineup confirmed",
}


def _norm_key(value: Any) -> str:
    """Khóa so khớp tên: bỏ dấu, thường hóa, gộp ký tự lạ thành khoảng trắng."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _first(sources: List[Any], keys) -> Any:
    """Giá trị đầu tiên khác None/rỗng, xét nguồn theo thứ tự ưu tiên."""
    for src in sources:
        if src is None:
            continue
        for key in keys:
            value = _get(src, key)
            if value is not None and value != "":
                return value
    return None


def _as_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict) or not isinstance(value, (str, int, float)):
        value = _first([value], ("name", "teamName", "full_name",
                                  "fullName", "title"))
    text = str(value or "").strip()
    return text or None


def _as_count(value: Any, field: str) -> Optional[int]:
    """Số đếm nguyên >= 0; None giữ nguyên None (thiếu != 0)."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("%s không hợp lệ: %r" % (field, value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s không phải số: %r" % (field, value))
    if number < 0 or number != int(number):
        raise ValueError("%s phải là số nguyên >= 0: %r" % (field, value))
    return int(number)


def _as_date(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Epoch mili-giây (kickoffMs) hoặc giây.
        seconds = value / 1000.0 if value > 10_000_000_000 else value
        return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
    return str(value).strip() or None


def _avg(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


class DataBooster:
    """Kho trận đã kết thúc (SQLite) -> thống kê trọng tài + H2H."""

    def __init__(self, db_path: Optional[str] = None,
                 supabase: Any = _AUTO):
        if not db_path:
            db_path = os.environ.get(ENV_DB_PATH)
        if not db_path:
            for env in _ENV_FALLBACKS:
                db_path = os.environ.get(env)
                if db_path:
                    break
        self.db_path = str(db_path) if db_path else str(_DEFAULT_DB)
        self._lock = threading.Lock()
        self._mem_conn: Optional[sqlite3.Connection] = None
        # Lớp bền Supabase (02/01/2027): env sẵn có -> hydrate cột
        # chuẩn hóa từ muse_finished_ledger + mirror mỗi trận ghi.
        # supabase=False tắt hẳn; lỗi Supabase không chặn SQLite.
        if supabase is _AUTO:
            self.supabase = SupabaseStore.from_env()
        elif supabase:
            self.supabase = supabase
        else:
            self.supabase = None
        if self.db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(parent, exist_ok=True)
        self._init_db()
        self._hydrate_from_supabase()
        # Elo động cùng file DB + cùng client Supabase; hydrate
        # ratings chạy SAU finished để lỗi chưa chạy migration 018
        # hiện ở supabase_status thay vì bị hydrate 017 che mất.
        # db :memory: chia sẻ connection/lock với booster.
        if self.db_path == ":memory:":
            self.ratings = TeamRatingStore(
                self.db_path, supabase=self.supabase or False,
                conn=self._connect(), lock=self._lock)
        else:
            self.ratings = TeamRatingStore(
                self.db_path, supabase=self.supabase or False)

    @property
    def supabase_status(self) -> str:
        if not self.supabase:
            return ("disabled (thiếu SUPABASE_URL/"
                    "SUPABASE_SERVICE_ROLE_KEY); SQLite only")
        return self.supabase.status

    def _hydrate_from_supabase(self) -> None:
        if not self.supabase:
            return
        try:
            rows = self.supabase.list_finished()
        except Exception:
            return
        with self._lock:
            conn = self._connect()
            try:
                for row in rows:
                    if not row.get("match_key") or not row.get("home") \
                            or not row.get("away") \
                            or row.get("home_goals") is None \
                            or row.get("away_goals") is None:
                        continue
                    values = [row.get(c) for c in BOOSTER_COLUMNS]
                    values[-1] = str(row.get("created_at") or
                                     datetime.now(
                                         timezone.utc).isoformat())
                    conn.execute(
                        "INSERT OR IGNORE INTO %s (%s) VALUES (%s)"
                        % (_TABLE, ", ".join(BOOSTER_COLUMNS),
                           ", ".join("?" * len(BOOSTER_COLUMNS))),
                        values)
                conn.commit()
            finally:
                if conn is not self._mem_conn:
                    conn.close()

    def _mirror_to_supabase(self, row: Dict[str, Any]) -> bool:
        """Mirror cột chuẩn hóa vào muse_finished_ledger cùng dòng
        ledger (khóa match_key); payload/status của ledger giữ nguyên
        vì upsert chỉ SET cột có mặt trong body."""
        if not self.supabase:
            return False
        record = {c: row.get(c) for c in BOOSTER_COLUMNS
                  if c != "created_at"}
        record["booster_status"] = "processed"
        record["booster_done"] = True
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            self.supabase.upsert_finished(record)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------ DB core
    def _connect(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(
                    ":memory:", check_same_thread=False)
                self._mem_conn.row_factory = sqlite3.Row
            return self._mem_conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False,
                               timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        """Tạo bảng/index nếu chưa có; gọi lại bao nhiêu lần cũng được."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(BOOSTER_TABLE_SQL)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_booster_referee "
                    "ON %s (referee_key, league_key)" % _TABLE)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_booster_pair "
                    "ON %s (pair_key, played_at)" % _TABLE)
                conn.commit()
            finally:
                if conn is not self._mem_conn:
                    conn.close()

    # Alias công khai cho chỗ gọi muốn khởi tạo tường minh.
    initialize = _init_db
    init_db = _init_db

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None

    def __enter__(self) -> "DataBooster":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------- Chuẩn hoá vào
    @staticmethod
    def _side_stat(sources, side_sources, side, aliases, nested_keys,
                   field):
        value = _first(sources, aliases)
        if value is None:
            value = _first(side_sources, nested_keys)
        return _as_count(value, field)

    def _normalize(self, match: Any) -> Dict[str, Any]:
        if match is None:
            raise ValueError("match không được rỗng")
        fixture = _get(match, "fixture")
        info = _get(match, "info")
        sources = [match, fixture, info]

        status = _first(sources, ("status", "state", "phase",
                                  "match_status", "matchStatus"))
        # Canonical dùng chung (src/match_status.py): xét MỌI trường
        # status/phase/statusDetail, terminal thắng finished, nên
        # full+canceled / in+halftime / suspended / postponed /
        # abandoned đều bị từ chối, không ghi Elo/trọng tài như trận
        # xong. Không có status nào nhận diện được thì giữ hành vi
        # cũ (caller khẳng định đã xong, ví dụ dataset lịch sử).
        canonical = status_from_match(match) \
            if isinstance(match, dict) else None
        if canonical is not None and canonical != _CANON_FINISHED:
            raise ValueError(
                "trận chưa kết thúc (status=%r, canonical=%s); "
                "chỉ ghi trận FINISHED" % (status, canonical))
        status_key = re.sub(r"^status ", "", _norm_key(status))
        if status is not None and status_key in _UNFINISHED:
            raise ValueError(
                "trận chưa kết thúc (status=%r); chỉ ghi trận đã đá xong"
                % (status,))

        teams = _get(match, "teams") or {}
        home = _as_name(_first(sources, (
            "home", "home_team", "homeTeam", "home_name", "homeName"))
            or _get(teams, "home"))
        away = _as_name(_first(sources, (
            "away", "away_team", "awayTeam", "away_name", "awayName"))
            or _get(teams, "away"))
        if not home or not away:
            raise ValueError("thiếu tên đội nhà/khách: %r / %r"
                             % (home, away))
        if _norm_key(home) == _norm_key(away):
            raise ValueError("đội nhà và đội khách trùng nhau: %r" % home)

        # Tỉ số: field phẳng, score dict/list/"2-1", hoặc MatchContext.score.
        score = _first(sources, ("score", "final_score", "finalScore",
                                 "result"))
        score_home = score_away = None
        if isinstance(score, dict):
            score_home = _first([score], ("home", "home_goals",
                                          "homeScore", "home_score"))
            score_away = _first([score], ("away", "away_goals",
                                          "awayScore", "away_score"))
        elif isinstance(score, (list, tuple)) and len(score) == 2:
            score_home, score_away = score
        elif isinstance(score, str):
            found = re.fullmatch(r"\s*(\d+)\s*[-:]\s*(\d+)\s*", score)
            if found:
                score_home, score_away = found.groups()
        flat_home = _first(sources, (
            "home_goals", "home_goal", "home_score", "homeScore",
            "homeGoals", "goals_home", "FTHG"))
        flat_away = _first(sources, (
            "away_goals", "away_goal", "away_score", "awayScore",
            "awayGoals", "goals_away", "FTAG"))
        home_goals = _as_count(
            flat_home if flat_home is not None else score_home,
            "home_goals")
        away_goals = _as_count(
            flat_away if flat_away is not None else score_away,
            "away_goals")
        if home_goals is None or away_goals is None:
            raise ValueError(
                "thiếu tỉ số cuối trận (home_goals/away_goals); "
                "không bịa 0-0")

        played_at = _as_date(_first(sources, (
            "date", "played_at", "playedAt", "kickoff", "kickoff_iso",
            "kickoffIso", "kickoff_time", "start_time", "datetime",
            "kickoff_ms", "kickoffMs")))
        league = _as_name(_first(sources, (
            "league", "div", "competition", "league_id", "leagueId",
            "league_name", "leagueName")))
        league_name = _as_name(_first(sources, (
            "league_name", "leagueName", "competition_name",
            "competitionName")))
        # Nhãn mùa cho Elo rollover/prior (không vào cột booster,
        # chỉ đi kèm row sang team_ratings.apply_finished).
        season = _first(sources, (
            "season", "season_name", "seasonName", "group",
            "competition_season", "competitionSeason"))
        match_id = _first(sources, (
            "match_id", "matchId", "fixture_id", "fixtureId",
            "event_id", "eventId", "id"))
        match_id = str(match_id).strip() if match_id is not None else None
        if match_id:
            match_key = "id:" + match_id
        elif played_at:
            match_key = "cmp:%s|%s|%s|%s" % (
                played_at, _norm_key(league), _norm_key(home),
                _norm_key(away))
        else:
            raise ValueError(
                "thiếu match_id/fixture_id và ngày trận: không đủ khóa "
                "để ghi idempotent mà không gộp nhầm hai trận khác nhau")

        referee = _as_name(_first(sources, (
            "referee_name", "refereeName", "referee")))
        if not referee:
            referee = _as_name(_first(sources, (
                "refereeStats", "referee_stats")))

        # Thống kê theo phía: field phẳng, stats.home/away,
        # live.stats.home/away, home_stats/away_stats.
        stats = _first(sources, ("stats", "statistics")) or {}
        live = _get(match, "live") or {}
        live_stats = _get(live, "stats") or {}
        row: Dict[str, Any] = {
            "match_key": match_key, "match_id": match_id,
            "played_at": played_at, "league": league,
            "league_key": _norm_key(league) or None,
            "home": home, "away": away,
            "home_key": _norm_key(home), "away_key": _norm_key(away),
            "referee": referee,
            "referee_key": _norm_key(referee) or None,
            "home_goals": home_goals, "away_goals": away_goals,
            "season": season, "league_name": league_name,
        }
        row["pair_key"] = "|".join(sorted((row["home_key"],
                                           row["away_key"])))
        metric_aliases = {
            "yellow": (("home_yellow", "home_yellow_cards", "homeYellow",
                        "homeYellowCards", "yellow_home", "HY"),
                       ("away_yellow", "away_yellow_cards", "awayYellow",
                        "awayYellowCards", "yellow_away", "AY"),
                       ("yellow", "yellow_cards", "yellowCards")),
            "red": (("home_red", "home_red_cards", "homeRed",
                     "homeRedCards", "red_home", "HR"),
                    ("away_red", "away_red_cards", "awayRed",
                     "awayRedCards", "red_away", "AR"),
                    ("red", "red_cards", "redCards")),
            "card_points": (
                ("home_card_points", "homeCardPoints", "cardPointsHome",
                 "home_cards", "homeCards"),
                ("away_card_points", "awayCardPoints", "cardPointsAway",
                 "away_cards", "awayCards"),
                ("card_points", "cardPoints", "cards")),
            "fouls": (("home_fouls", "homeFouls", "fouls_home", "HF"),
                      ("away_fouls", "awayFouls", "fouls_away", "AF"),
                      ("fouls",)),
            "corners": (("home_corners", "homeCorners", "corners_home",
                         "HC"),
                        ("away_corners", "awayCorners", "corners_away",
                         "AC"),
                        ("corners",)),
        }
        for side in ("home", "away"):
            side_sources = [
                _get(match, side + "_stats"),
                _get(stats, side), _get(live_stats, side)]
            for metric, (home_keys, away_keys, nested) in \
                    metric_aliases.items():
                keys = home_keys if side == "home" else away_keys
                row["%s_%s" % (side, metric)] = self._side_stat(
                    sources, side_sources, side, keys, nested,
                    "%s_%s" % (side, metric))
            # Điểm thẻ suy từ vàng+đỏ chỉ khi có CẢ HAI; thiếu một phía
            # của cặp thì giữ None thay vì tự cho phía còn lại bằng 0.
            if row[side + "_card_points"] is None and \
                    row[side + "_yellow"] is not None and \
                    row[side + "_red"] is not None:
                row[side + "_card_points"] = \
                    row[side + "_yellow"] + 2 * row[side + "_red"]
        return row

    # ------------------------------------------------------------- Ghi
    def process_finished_match(self, match: Any) -> bool:
        """Ghi một trận đã kết thúc; True nếu mới, False nếu đã có.

        Idempotent theo khóa trận (xem docstring module): gọi lại cùng
        trận không nhân đôi thống kê trọng tài/H2H và không ghi đè bản
        ghi đầu tiên. Dữ kiện thiếu/sai (không tỉ số, trùng đội, số âm,
        status chưa kết thúc, không khóa) -> ValueError, không ghi gì.
        """
        row = self._normalize(match)
        columns = BOOSTER_COLUMNS
        values = [row.get(c) for c in columns[:-1]]
        values.append(datetime.now(timezone.utc).isoformat())
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO %s (%s) VALUES (%s)" % (
                        _TABLE, ", ".join(columns),
                        ", ".join("?" * len(columns))), values)
                conn.commit()
                inserted = cursor.rowcount == 1
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        # Mirror cả khi SQLite đã có (Supabase có thể thiếu do lần
        # ghi trước lỗi); upsert idempotent theo match_key.
        self._mirror_to_supabase(row)
        # Elo động: áp cả khi booster đã có trận (lần trước có thể
        # crash sau khi ghi booster mà chưa áp rating) — sổ applied
        # trong team_ratings đảm bảo delta chỉ cộng đúng một lần.
        # Lỗi DB rating nổi lên cho caller retry (502 ở api), không
        # nuốt thành đã cập nhật.
        self.last_elo_update = self.ratings.apply_finished(row)
        self.ratings.mirror_match(row["match_key"])
        self._mirror_referee_stats(row.get("referee"), row.get("league"))
        return inserted

    # ------------------------------------------------------------- Đọc
    def get_team_rating(self, league: Any, team: Any
                        ) -> Optional[Dict[str, Any]]:
        """Rating Elo động hiện hành của 1 đội; None khi chưa seed/
        chưa trận FINISHED nào (không bịa 1500)."""
        return self.ratings.get(league, team)

    def get_elo(self, home: Any, away: Any,
                league: Optional[str] = None
                ) -> Optional[Dict[str, Any]]:
        """{home, away, source, n_home, n_away} đúng shape ctx.elo
        goals engine đọc; thiếu một đội -> None (fail-closed)."""
        h = self.ratings.get_for_match(league, home)
        a = self.ratings.get_for_match(league, away)
        if not h or not a:
            return None
        return {"home": h["elo"], "away": a["elo"],
                "source": "elo-dong-team-ratings",
                "n_home": h["matches"], "n_away": a["matches"],
                "season_played_home": h.get("season_played"),
                "season_played_away": a.get("season_played")}

    def _rows(self, where: str, params) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM %s WHERE %s" % (_TABLE, where),
                    params).fetchall()
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        return [dict(r) for r in rows]

    def get_referee_stats(self, name: Any,
                          league: Optional[str] = None
                          ) -> Optional[Dict[str, Any]]:
        """Thống kê trọng tài từ các trận đã ghi; None nếu chưa có trận nào.

        ``avg_cards`` là điểm thẻ/trận (vàng + 2*đỏ) và ``avg_fouls`` là
        tổng phạm lỗi hai đội/trận — đúng contract cards engine. Mỗi
        trung bình chỉ tính trên trận thật có dữ kiện đó; mẫu riêng ở
        ``n_cards``/``n_fouls``/``n_yellow``/``n_red``, ``n`` là tổng số
        trận của trọng tài. Khớp tên không phân biệt dấu/hoa thường;
        ``league`` (nếu cấp) lọc đúng giải đó.
        """
        key = _norm_key(_as_name(name))
        if not key:
            return None
        where, params = "referee_key = ?", [key]
        if league:
            where += " AND league_key = ?"
            params.append(_norm_key(league))
        rows = self._rows(where, params)
        if not rows:
            return None

        def totals(field_home, field_away):
            return [r[field_home] + r[field_away] for r in rows
                    if r[field_home] is not None
                    and r[field_away] is not None]

        card_points = totals("home_card_points", "away_card_points")
        fouls = totals("home_fouls", "away_fouls")
        yellow = totals("home_yellow", "away_yellow")
        red = totals("home_red", "away_red")
        # Tên hiển thị: bản ghi gần nhất của trọng tài.
        rows.sort(key=lambda r: (r["played_at"] or "", r["created_at"]))
        return {
            "name": rows[-1]["referee"],
            "league": league,
            "n": len(rows),
            "matches": len(rows),
            "avg_cards": _avg(card_points),
            "avg_card_points": _avg(card_points),
            "n_cards": len(card_points),
            "total_card_points": sum(card_points) if card_points else None,
            "avg_yellow": _avg(yellow),
            "n_yellow": len(yellow),
            "avg_red": _avg(red),
            "n_red": len(red),
            "avg_fouls": _avg(fouls),
            "n_fouls": len(fouls),
            "total_fouls": sum(fouls) if fouls else None,
            "source": "data_booster finished matches",
        }

    # Alias ngắn cho chỗ gọi quen tên get_referee/referee_stats.
    get_referee = get_referee_stats
    referee_stats = get_referee_stats

    # ------------------------------------------------- referee seed/boost
    @staticmethod
    def _seed_referees() -> List[Dict[str, Any]]:
        global _referee_seed_cache
        if _referee_seed_cache is not None:
            return _referee_seed_cache
        path = Path(os.environ.get("MUSE_REFEREES_JSON")
                    or _REFEREES_JSON)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data.get("referees") if isinstance(data, dict) else data
            _referee_seed_cache = [r for r in rows or []
                                   if isinstance(r, dict)]
        except Exception:
            _referee_seed_cache = []
        return _referee_seed_cache

    @staticmethod
    def _referee_name_matches(name: Any, row: Dict[str, Any]) -> bool:
        key = _norm_key(_as_name(name))
        if not key:
            return False
        names = [row.get("name")] + list(row.get("aliases") or [])
        keys = {_norm_key(n) for n in names if n}
        if key in keys:
            return True
        # ESPN hay rút gọn "P. Tierney"/"L Smith": khớp duy nhất theo
        # chữ cái đầu + họ; mơ hồ (J Smith/J Brooks khác họ) không đoán.
        parts = key.split()
        if len(parts) == 2 and len(parts[0]) == 1:
            return any(k.split()[-1:] == parts[1:]
                       and k[:1] == parts[0] for k in keys if k)
        return False

    def _seed_referee_stats(self, name: Any,
                            league: Optional[str] = None
                            ) -> Optional[Dict[str, Any]]:
        league_key = _norm_key(league)
        # Seed hiện là EPL; giải khác không mượn stats EPL làm số thật.
        if league_key and league_key not in (
                "eng 1", "epl", "premier league",
                "english premier league"):
            return None
        matches = [r for r in self._seed_referees()
                   if self._referee_name_matches(name, r)]
        if len(matches) != 1:
            return None
        row = dict(matches[0])
        row["n_cards"] = row.get("n") or row.get("matches")
        row["n_fouls"] = row.get("n") if row.get("avg_fouls") is not None else 0
        return row

    def _supabase_referee_stats(self, name: Any,
                                league: Optional[str] = None
                                ) -> Optional[Dict[str, Any]]:
        if not self.supabase or not hasattr(
                self.supabase, "get_referee_stats"):
            return None
        # Tên rút gọn cần resolve qua seed trước để lấy referee_key đủ.
        seed = self._seed_referee_stats(name, league)
        canonical = (seed or {}).get("name") or _as_name(name)
        league_key = _norm_key(league) or "eng 1"
        try:
            row = self.supabase.get_referee_stats(
                _norm_key(canonical), league_key)
        except Exception:
            return None  # migration 019 chưa chạy: JSON/SQLite gánh
        if not row:
            return None
        out = dict(row)
        out["n"] = out.get("n") or out.get("matches")
        out["matches"] = out.get("matches") or out.get("n")
        out["n_cards"] = out.get("n_cards") or out.get("n")
        out["source"] = out.get("source") or "supabase referee_stats"
        return out

    def lookup_referee_stats(self, name: Any,
                             league: Optional[str] = None
                             ) -> Optional[Dict[str, Any]]:
        """Tra trọng tài ở finished ledger/SQLite, Supabase
        ``referee_stats`` và ``data/referees.json``; chọn mẫu thẻ lớn
        nhất (seed mùa hiện tại thắng ledger mới ghi 1-2 trận, ledger
        tích đủ lớn sẽ tự thắng seed). Không nguồn nào có -> None."""
        candidates = []
        for getter in (lambda: self.get_referee_stats(name, league),
                       lambda: self._supabase_referee_stats(name, league),
                       lambda: self._seed_referee_stats(name, league)):
            try:
                row = getter()
            except Exception:
                row = None
            if row and row.get("avg_cards") is not None:
                candidates.append(row)
        if not candidates:
            return None
        return max(candidates, key=lambda r: (
            r.get("n_cards") or r.get("n") or r.get("matches") or 0))

    def _mirror_referee_stats(self, name: Any,
                              league: Optional[str] = None) -> bool:
        if not name or not self.supabase or not hasattr(
                self.supabase, "upsert_referee_stats"):
            return False
        stats = self.get_referee_stats(name, league)
        if not stats or stats.get("avg_cards") is None:
            return False
        row = {
            "league_key": _norm_key(league) or "eng 1",
            "referee_key": _norm_key(stats.get("name") or name),
            "name": stats.get("name") or _as_name(name),
            "league": league, "season": stats.get("season"),
            "n": stats.get("n"), "matches": stats.get("matches"),
            "avg_cards": stats.get("avg_cards"),
            "avg_yellow": stats.get("avg_yellow"),
            "avg_red": stats.get("avg_red"),
            "avg_fouls": stats.get("avg_fouls"),
            "source": stats.get("source"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.supabase.upsert_referee_stats(row)
            return True
        except Exception:
            return False

    @staticmethod
    def extract_referee_name(*sources: Any) -> Optional[str]:
        """Bóc trọng tài chính từ ESPN officials[0].fullName,
        FotMob/365 general.referee, refereeStats.name, referee
        dict/str và các lớp supplement/info/fixture lồng nhau."""
        queue = list(sources)
        seen = 0
        while queue and seen < 80:
            src = queue.pop(0)
            seen += 1
            if src is None:
                continue
            if isinstance(src, (list, tuple)):
                # officials: ưu tiên role referee/main, không có role
                # thì phần tử đầu là trọng tài chính theo ESPN.
                chosen = None
                for item in src:
                    role = str(_get(item, "role") or
                               _get(item, "type") or
                               _get(item, "position") or "").lower()
                    if role in ("referee", "main referee", "main",
                                "head referee"):
                        chosen = item
                        break
                queue.insert(0, chosen if chosen is not None
                             else (src[0] if src else None))
                continue
            direct = _as_name(_first([src], (
                "referee_name", "refereeName", "fullName",
                "full_name", "displayName")))
            if direct:
                return direct
            for key in ("refereeStats", "referee_stats", "referee"):
                value = _get(src, key)
                name = _as_name(value)
                if name:
                    return name
            general = _get(src, "general")
            if general is not None:
                name = _as_name(_get(general, "referee"))
                if name:
                    return name
                queue.append(general)
            officials = _get(src, "officials")
            if officials:
                queue.insert(0, officials)
            for key in ("info", "fixture", "supplement", "raw_info",
                        "raw_fixture", "match_data", "match", "data"):
                value = _get(src, key)
                if value is not None and value is not src:
                    queue.append(value)
        return None

    def boost_context(self, ctx: Any) -> Any:
        """Bắt buộc gọi trước CardsEngine: gắn tên + stats trọng tài
        thật vào MatchContext hoặc ctx dict production.

        Nguồn tên: ctx.referee, raw_info/raw_fixture, officials ESPN,
        general.referee FotMob/365, refereeStats. Stats tra finished
        ledger + Supabase referee_stats + data/referees.json. Đã có
        avg_cards thật thì giữ nguyên, chỉ lấp tên/nguồn còn thiếu;
        không tra được thì giữ missing rõ ràng, không bịa trung bình.
        """
        if ctx is None:
            return ctx
        is_dict = isinstance(ctx, dict)
        referee = ctx.get("referee") if is_dict else getattr(
            ctx, "referee", None)
        if isinstance(referee, str):
            referee = {"name": referee}
        elif not isinstance(referee, dict):
            referee = {}
        else:
            referee = dict(referee)
        sources = [referee, ctx]
        if is_dict:
            sources += [ctx.get(k) for k in (
                "raw_info", "raw_fixture", "info", "fixture",
                "supplement", "general", "officials")]
            league = (ctx.get("league_slug") or ctx.get("league_id")
                      or ctx.get("league_name")
                      or (ctx.get("league") if isinstance(
                          ctx.get("league"), str) else None))
        else:
            sources += [getattr(ctx, k, None) for k in (
                "raw_info", "raw_fixture")]
            league = getattr(ctx, "league", None) or getattr(
                ctx, "league_name", None)
        name = referee.get("name") or self.extract_referee_name(*sources)
        if name:
            referee["name"] = name
        stats = referee.get("stats") if isinstance(
            referee.get("stats"), dict) else {}
        avg = referee.get("avg_cards")
        if avg is None:
            avg = stats.get("avg_cards") or stats.get("avgCardPoints") \
                or stats.get("cardsPerMatch") or stats.get("avgCards")
        if name and avg is None:
            found = self.lookup_referee_stats(name, league)
            if found:
                referee["name"] = found.get("name") or name
                referee["avg_cards"] = found.get("avg_cards")
                referee["avg_fouls"] = found.get("avg_fouls")
                referee["n"] = found.get("n") or found.get("matches")
                referee["matches"] = referee["n"]
                referee["source"] = found.get("source")
                referee["season"] = found.get("season")
                referee["stats"] = {
                    **stats,
                    "name": referee["name"],
                    "matches": referee["n"],
                    "seasonMatches": referee["n"],
                    "avg_cards": referee["avg_cards"],
                    "avgCardPoints": referee["avg_cards"],
                    "seasonAvgCardPoints": referee["avg_cards"],
                    "cardsPerMatch": referee["avg_cards"],
                    "avg_yellow": found.get("avg_yellow"),
                    "avgYellow": found.get("avg_yellow"),
                    "avg_red": found.get("avg_red"),
                    "avgRed": found.get("avg_red"),
                    "avg_fouls": referee["avg_fouls"],
                    "avgFouls": referee["avg_fouls"],
                    "source": referee["source"],
                    "season": referee["season"],
                }
        elif avg is not None:
            referee.setdefault("avg_cards", avg)
            if not stats:
                referee["stats"] = {
                    "name": referee.get("name"),
                    "matches": referee.get("n") or referee.get("matches"),
                    "avgCardPoints": avg,
                    "cardsPerMatch": avg,
                    "avgFouls": referee.get("avg_fouls"),
                    "source": referee.get("source"),
                }
        try:
            self._boost_corners(ctx, league)
        except Exception:
            pass  # góc ledger lỗi không chặn trọng tài/CardsEngine
        if is_dict:
            ctx["referee"] = referee
        else:
            ctx.referee = referee
            inventory = getattr(ctx, "inventory", None)
            if isinstance(inventory, dict):
                used = inventory.setdefault("used", [])
                missing = inventory.setdefault("missing", [])
                for field, ok in (
                        ("referee_name", bool(referee.get("name"))),
                        ("referee_stats", bool(
                            referee.get("avg_cards") is not None
                            or referee.get("stats")))):
                    if ok:
                        if field in missing:
                            missing.remove(field)
                        if field not in used:
                            used.append(field)
        return ctx


    def get_team_corner_stats(self, team: Any,
                              league: Optional[str] = None,
                              venue: Optional[str] = None
                              ) -> Dict[str, Any]:
        """Góc for/against 5/10/mùa/sân từ finished ledger.

        Ledger SQLite được hydrate từ Supabase muse_finished_ledger
        nên đây là đường Supabase khi match-info FotMob/365 thiếu
        layers. Chỉ trận FINISHED thật có cả hai số góc; lọc đúng
        league khi có đủ mẫu, không mượn cúp/giao hữu đè giải chính
        nếu league được cấp mà không có trận nào thì trả rỗng.
        """
        name = _as_name(team)
        if not name:
            return {}
        key = _norm_key(name)
        where, params = "(home_key = ? OR away_key = ?)", [key, key]
        if league:
            where += " AND league_key = ?"
            params.append(_norm_key(league))
        rows = [r for r in self._rows(where, params)
                if r.get("home_corners") is not None
                and r.get("away_corners") is not None]
        rows.sort(key=lambda r: (r.get("played_at") or "",
                                 r.get("created_at") or ""), reverse=True)
        if not rows:
            return {}

        def entry(subset):
            if not subset:
                return {}
            cf = [float(r["home_corners"] if r["home_key"] == key
                        else r["away_corners"]) for r in subset]
            ca = [float(r["away_corners"] if r["home_key"] == key
                        else r["home_corners"]) for r in subset]
            return {"n": len(subset), "cf": round(sum(cf) / len(cf), 3),
                    "ca": round(sum(ca) / len(ca), 3)}

        venue_rows = [r for r in rows if (
            r["home_key"] == key if venue == "home"
            else r["away_key"] == key)] if venue in ("home", "away") else []
        return {
            "season": entry(rows), "recent10": entry(rows[:10]),
            "recent5": entry(rows[:5]), "venue": entry(venue_rows),
            "source": "finished-ledger/supabase muse_finished_ledger",
        }

    def _boost_corners(self, ctx: Any, league: Any) -> None:
        """Lấp cf/ca còn thiếu từ finished ledger/Supabase.

        Số FotMob/365/teamStats đã có thì giữ nguyên, chỉ lấp ô trống
        season/venue/recent(=recent10) + gắn recent5/corner_layers để
        data_quality chứng minh nguồn và mẫu n.
        """
        if isinstance(ctx, dict):
            for side in ("home", "away"):
                team = ctx.get(side)
                if not isinstance(team, dict):
                    continue
                name = team.get("name") or ctx.get(side + "_name")
                stats = self.get_team_corner_stats(name, league, side)
                if not stats:
                    continue
                layers = dict(team.get("corner_layers") or {})
                for dst, src in (("season", "season"), ("venue", "venue"),
                                 ("recent", "recent10")):
                    entry = stats.get(src) or {}
                    if not entry:
                        continue
                    target = team.setdefault(dst, {})
                    for k in ("cf", "ca"):
                        if target.get(k) is None and entry.get(k) is not None:
                            target[k] = entry[k]
                    if entry.get("n"):
                        target.setdefault("corner_n", entry["n"])
                    layers.setdefault(dst, entry)
                if stats.get("recent5"):
                    team.setdefault("recent5", stats["recent5"])
                    layers.setdefault("recent5", stats["recent5"])
                if stats.get("recent10"):
                    layers.setdefault("recent10", stats["recent10"])
                if layers:
                    team["corner_layers"] = layers
                    team.setdefault("corner_source", stats.get("source"))
            return
        # MatchContext: teams[side].stats.flat/layers (dict hoặc dataclass)
        teams = getattr(ctx, "teams", None) or {}
        for side in ("home", "away"):
            team = teams.get(side) if isinstance(teams, dict) else None
            if team is None:
                continue
            name = _get(team, "name") or getattr(ctx, side, None)
            stats = self.get_team_corner_stats(name, league, side)
            if not stats:
                continue
            team_stats = _get(team, "stats")
            if team_stats is None:
                continue
            layers = _get(team_stats, "layers")
            if not isinstance(layers, dict):
                layers = {}
                if isinstance(team_stats, dict):
                    team_stats["layers"] = layers
                else:
                    try:
                        team_stats.layers = layers
                    except Exception:
                        continue
            venue_key = "seasonHome" if side == "home" else "seasonAway"
            for dst, src in (("season", "season"), (venue_key, "venue"),
                             ("recent10", "recent10"),
                             ("recent5", "recent5")):
                entry = stats.get(src) or {}
                if not entry:
                    continue
                layer = layers.setdefault(dst, {})
                if not isinstance(layer, dict):
                    continue
                layer.setdefault("n", entry.get("n"))
                for metric, k in (("cornersFor", "cf"),
                                  ("cornersAgainst", "ca")):
                    if layer.get(metric) is None and entry.get(k) is not None:
                        layer[metric] = {"avg": entry[k], "n": entry["n"],
                                         "source": stats.get("source")}

    def get_h2h(self, home: Any, away: Any,
                league: Optional[str] = None,
                limit: Optional[int] = None) -> Dict[str, Any]:
        """Đối đầu trực tiếp, định hướng theo (home, away) được hỏi.

        Trận đảo sân được quy về đúng phía: ``home_gf`` là bàn của đội
        ``home`` trong mọi lần gặp, ``home_wins`` là số lần đội đó thắng
        bất kể sân. ``home_cf``/``away_cf`` là điểm thẻ (shape h2h_cards
        của pipeline), góc/phạm lỗi ở ``home_corners``/``home_fouls``...
        kèm ``goals``/``cards``/``corners`` sẵn cho từng engine và
        ``matches`` (mới nhất trước, giữ nguyên sân/tỉ số gốc). Trung
        bình từng loại chỉ trên trận có dữ kiện đó (``n_cards``...).
        Chưa gặp nhau: ``n=0`` và các trung bình None, không bịa.
        """
        home_name, away_name = _as_name(home), _as_name(away)
        if not home_name or not away_name:
            raise ValueError("thiếu tên đội nhà/khách: %r / %r"
                             % (home, away))
        home_key, away_key = _norm_key(home_name), _norm_key(away_name)
        if home_key == away_key:
            raise ValueError("đội nhà và đội khách trùng nhau: %r"
                             % home_name)
        pair_key = "|".join(sorted((home_key, away_key)))
        where, params = "pair_key = ?", [pair_key]
        if league:
            where += " AND league_key = ?"
            params.append(_norm_key(league))
        rows = self._rows(where, params)
        rows.sort(key=lambda r: (r["played_at"] or "", r["created_at"]),
                  reverse=True)
        if limit is not None:
            rows = rows[:max(0, int(limit))]

        def oriented(row, field):
            """Giá trị của đội được hỏi là home/away trong 1 trận gốc."""
            same = row["home_key"] == home_key
            return (row["home_" + field] if same else row["away_" + field],
                    row["away_" + field] if same else row["home_" + field])

        def averages(field):
            pairs = [oriented(r, field) for r in rows]
            pairs = [(h, a) for h, a in pairs
                     if h is not None and a is not None]
            return (_avg([h for h, _ in pairs]),
                    _avg([a for _, a in pairs]), len(pairs))

        home_gf, away_gf, n_goals = averages("goals")
        home_cf, away_cf, n_cards = averages("card_points")
        home_corners, away_corners, n_corners = averages("corners")
        home_fouls, away_fouls, n_fouls = averages("fouls")
        home_wins = draws = away_wins = 0
        for row in rows:
            gf, ga = oriented(row, "goals")
            if gf > ga:
                home_wins += 1
            elif gf < ga:
                away_wins += 1
            else:
                draws += 1
        matches = [{
            "match_id": r["match_id"], "date": r["played_at"],
            "league": r["league"], "home": r["home"], "away": r["away"],
            "home_goals": r["home_goals"], "away_goals": r["away_goals"],
            "homeScore": r["home_goals"], "awayScore": r["away_goals"],
            "referee": r["referee"],
            "home_yellow": r["home_yellow"],
            "away_yellow": r["away_yellow"],
            "home_red": r["home_red"], "away_red": r["away_red"],
            "home_card_points": r["home_card_points"],
            "away_card_points": r["away_card_points"],
            "home_fouls": r["home_fouls"], "away_fouls": r["away_fouls"],
            "home_corners": r["home_corners"],
            "away_corners": r["away_corners"],
        } for r in rows]
        return {
            "home": home_name, "away": away_name, "league": league,
            "n": len(rows), "matches_count": len(rows),
            "home_wins": home_wins, "draws": draws,
            "away_wins": away_wins,
            "home_gf": home_gf, "away_gf": away_gf,
            "home_cf": home_cf, "away_cf": away_cf,
            "n_cards": n_cards,
            "home_corners": home_corners, "away_corners": away_corners,
            "n_corners": n_corners,
            "home_fouls": home_fouls, "away_fouls": away_fouls,
            "n_fouls": n_fouls,
            "goals": {"home_gf": home_gf, "away_gf": away_gf,
                      "n": n_goals},
            "cards": {"home_cf": home_cf, "away_cf": away_cf,
                      "n": n_cards},
            "corners": {"home_cf": home_corners,
                        "away_cf": away_corners, "n": n_corners},
            "matches": matches,
            "source": "data_booster finished matches",
        }

    # Alias quen tên cho chỗ gọi khác.
    get_head_to_head = get_h2h
    get_h2h_stats = get_h2h


__all__ = ["DataBooster", "ENV_DB_PATH"]
