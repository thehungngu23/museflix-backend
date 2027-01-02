"""Persistent storage for Muse predictions (SQLite + optional Redis cache).

Bản Sếp gửi 23:04 01/01/2027: SQLite tích hợp sẵn (sqlite3) lưu lịch sử
dự đoán & trạng thái trận bền vững qua các lần restart server, Redis tùy
chọn làm cache tốc độ cao phía trước SQLite.

Sửa khi nối hệ (ghi rõ, không đổi lõi Sếp):
- Smart quotes -> quotes Python chuẩn.
- Redis lỗi/thiếu thư viện/không ping được: rơi về SQLite, không crash
  pipeline; trạng thái ghi ở ``redis_status`` để báo rõ, không bịa cache.
- ``db_path=":memory:"`` giữ 1 connection dùng chung (bản gốc mở
  connection mới mỗi lần nên DB bộ nhớ trống trơn, mất hết bảng).
- WAL + busy_timeout + lock ghi: nhiều thread cùng lưu không vỡ
  "database is locked" ngay.
- updated_at rỗng -> giờ UTC hiện tại; minute/score/model_prob None
  không làm crash float()/int() như bản gốc.
- tier mặc định "THAM KHẢO" (đúng nhãn hệ thống, bản gốc ghi "LOW").
- Thêm get_pick_history() để audit/sổ chấm đọc lại lịch sử kèo đã lưu.
- Thêm cột kết quả ``result``/``settled_at``/``profit_units`` (migration
  cho DB cũ) + settle_pick()/get_winrate_stats(): pick_history gốc chỉ
  có kèo đã phát, chưa có thắng/thua nên không thể tính tỷ lệ ăn thật
  nếu không chấm kết quả sau trận. Kèo chưa chấm để win_rate=None,
  tuyệt đối không tính thành 0%.
- Lớp bền Supabase (02/01/2027, Sếp duyệt): SQLite trên Railway
  ephemeral nên khi có env SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY,
  khởi động hydrate từ muse_predictions/muse_finished_ledger xuống
  SQLite và mỗi lần ghi/chấm mirror ngược lên (src/supabase_store.py).
  Supabase lỗi/chưa chạy migration -> SQLite gánh tiếp, trạng thái +
  lỗi nguyên văn ở ``supabase_status``/``supabase_error`` cho /health.
- Elo động (02/01/2027, migration 018): bảng team_ratings +
  team_rating_applied tạo cùng DB, hydrate từ muse_team_ratings/
  muse_team_rating_applied sau phần 017 (lỗi 018 không che lỗi 017
  và ngược lại); seed/cập nhật/mirror do src/team_ratings.py +
  DataBooster giữ, storage chỉ bảo đảm bảng + hydrate lúc khởi động.
"""
import json
import os
import sqlite3
import threading
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import redis  # type: ignore
    _HAS_REDIS = True
except ImportError:
    redis = None
    _HAS_REDIS = False

try:
    from .supabase_store import SupabaseStore
    from .team_ratings import (TEAM_RATING_APPLIED_SQL,
                               TEAM_RATINGS_SQL, TeamRatingStore)
except ImportError:  # import thẳng module storage (không qua package src)
    from supabase_store import SupabaseStore  # type: ignore
    from team_ratings import (TEAM_RATING_APPLIED_SQL,  # type: ignore
                              TEAM_RATINGS_SQL, TeamRatingStore)

# Sentinel: supabase=_AUTO -> tự đọc env; supabase=False -> tắt hẳn
# (test/local không muốn chạm Supabase thật); object -> dùng object đó.
_AUTO = object()

# DDL dùng chung api.py (ledger) + data_booster.py (bảng chuẩn hóa):
# một định nghĩa duy nhất để hydrate/mirror không lệch schema.
FINISHED_LEDGER_SQL = """
    CREATE TABLE IF NOT EXISTS muse_finished_match_ledger (
        match_id TEXT PRIMARY KEY,
        web_match_id TEXT,
        payload_json TEXT NOT NULL,
        booster_status TEXT NOT NULL DEFAULT 'pending',
        booster_done INTEGER NOT NULL DEFAULT 0,
        booster_result_json TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
"""

BOOSTER_TABLE = "data_booster_finished_matches"
BOOSTER_COLUMNS = (
    "match_key", "match_id", "played_at", "league", "league_key",
    "home", "away", "home_key", "away_key", "pair_key",
    "referee", "referee_key", "home_goals", "away_goals",
    "home_yellow", "away_yellow", "home_red", "away_red",
    "home_card_points", "away_card_points", "home_fouls",
    "away_fouls", "home_corners", "away_corners", "created_at")

BOOSTER_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS data_booster_finished_matches (
        match_key TEXT PRIMARY KEY,
        match_id TEXT,
        played_at TEXT,
        league TEXT,
        league_key TEXT,
        home TEXT NOT NULL,
        away TEXT NOT NULL,
        home_key TEXT NOT NULL,
        away_key TEXT NOT NULL,
        pair_key TEXT NOT NULL,
        referee TEXT,
        referee_key TEXT,
        home_goals INTEGER NOT NULL,
        away_goals INTEGER NOT NULL,
        home_yellow INTEGER,
        away_yellow INTEGER,
        home_red INTEGER,
        away_red INTEGER,
        home_card_points INTEGER,
        away_card_points INTEGER,
        home_fouls INTEGER,
        away_fouls INTEGER,
        home_corners INTEGER,
        away_corners INTEGER,
        created_at TEXT NOT NULL
    )
"""


# Nhãn chuẩn của khung DỰ ĐOÁN CỦA MUSE. confidence_scorer lưu tier
# HIGH/MEDIUM/LOW + badge tiếng Việt, còn một số payload/test lưu thẳng
# nhãn tiếng Việt; thống kê phải gộp cả hai cách ghi về cùng một nhãn.
TIER_META: Tuple[Tuple[str, str, str], ...] = (
    ("HIGH", "TÍN CAO", "🟢 TÍN CAO"),
    ("MEDIUM", "CÂN NHẮC", "🟡 CÂN NHẮC"),
    ("LOW", "THAM KHẢO", "⚪ THAM KHẢO"),
)

_TIER_ALIASES = {
    "HIGH": "HIGH", "TIN CAO": "HIGH",
    "MEDIUM": "MEDIUM", "CAN NHAC": "MEDIUM",
    "LOW": "LOW", "THAM KHAO": "LOW",
}

# Kết quả chấm kèo. Kèo mốc 1/4 có ăn nửa/thua nửa; PUSH là hòa tiền,
# VOID là hủy kèo/hoàn tiền ngoài luật thắng-thua (không vào mẫu số).
RESULT_ALIASES = {
    "WIN": "WIN", "WON": "WIN", "THANG": "WIN",
    "HALF WIN": "HALF_WIN", "HALF WON": "HALF_WIN",
    "AN NUA": "HALF_WIN", "THANG NUA": "HALF_WIN",
    "PUSH": "PUSH", "HOA TIEN": "PUSH", "HOAN TIEN": "PUSH",
    "HALF LOSE": "HALF_LOSE", "HALF LOST": "HALF_LOSE",
    "THUA NUA": "HALF_LOSE",
    "LOSE": "LOSE", "LOST": "LOSE", "THUA": "LOSE",
    "VOID": "VOID", "CANCELLED": "VOID", "CANCELED": "VOID",
    "HUY": "VOID",
}

# Trọng số kết quả theo phần tiền thắng hiệu dụng W = p_win + 0.5*p_push:
# ăn nửa = nửa thắng + nửa hòa tiền -> 0.75; thua nửa -> 0.25.
_RESULT_WEIGHT = {
    "WIN": 1.0, "HALF_WIN": 0.75, "PUSH": 0.5,
    "HALF_LOSE": 0.25, "LOSE": 0.0,
}


def _fold(value: Any) -> str:
    """Bỏ dấu/emoji/ký tự trang trí để so alias tier/result ổn định."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.upper().replace("_", " ").replace("-", " ")
    return " ".join("".join(
        ch if ch.isalnum() or ch.isspace() else " " for ch in text
    ).split())


def normalize_tier(value: Any) -> str:
    """HIGH/MEDIUM/LOW/TÍN CAO/CÂN NHẮC/THAM KHẢO -> mã tier chuẩn."""
    return _TIER_ALIASES.get(_fold(value), "UNKNOWN")


def normalize_result(value: Any) -> Optional[str]:
    """Chuẩn hóa kết quả chấm kèo; None nếu rỗng, ValueError nếu lạ."""
    if value is None or not str(value).strip():
        return None
    result = RESULT_ALIASES.get(_fold(value))
    if result is None:
        raise ValueError(
            "result không hợp lệ: %r (dùng WIN/HALF_WIN/PUSH/"
            "HALF_LOSE/LOSE/VOID)" % (value,))
    return result


def profit_units_for(result: str, odds: float) -> float:
    """Lãi/lỗ theo 1 unit tiền cược cho một kết quả đã chấm."""
    odds = float(odds or 0.0)
    if result == "WIN":
        return odds - 1.0
    if result == "HALF_WIN":
        return 0.5 * (odds - 1.0)
    if result == "HALF_LOSE":
        return -0.5
    if result == "LOSE":
        return -1.0
    return 0.0  # PUSH / VOID hoàn tiền


# Thứ tự pha cho guard SWR ở lớp storage: payload pha sớm hơn không
# đè state pha muộn hơn (cron retry trễ), payload rỗng không đè kèo.
_PHASE_ORDER = {"EARLY": 0, "LINEUP_CONFIRMED": 1, "LINEUP": 1,
                "IN_PLAY": 2, "HALF_TIME": 3, "HT": 3}


def _phase_order(phase: Any) -> int:
    return _PHASE_ORDER.get(str(phase or "").strip().upper(), -1)


def _payload_picks(payload: Any) -> List[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    picks = payload.get("top_picks")
    return [p for p in picks if isinstance(p, dict)] \
        if isinstance(picks, list) else []


def _parse_dt(value: Any) -> Optional[datetime]:
    if value is None or not str(value).strip():
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class PredictionStorage:
    """SQLite bền vững + Redis cache tùy chọn cho trạng thái dự đoán."""

    def __init__(self, db_path: str = "data/muse_predictions.db",
                 redis_url: Optional[str] = None,
                 supabase: Any = _AUTO):
        self.db_path = db_path
        self.redis_client = None
        self.redis_status = "disabled"
        self._lock = threading.Lock()
        self._mem_conn: Optional[sqlite3.Connection] = None
        if supabase is _AUTO:
            self.supabase = SupabaseStore.from_env()
        elif supabase:
            self.supabase = supabase
        else:
            self.supabase = None
        self.supabase_hydrated = {"predictions": 0, "finished": 0,
                                  "team_ratings": 0,
                                  "team_rating_applied": 0}

        if db_path != ":memory:":
            os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

        if redis_url:
            if not _HAS_REDIS:
                self.redis_status = "redis library not installed; SQLite only"
            else:
                try:
                    client = redis.from_url(redis_url,
                                            decode_responses=True,
                                            socket_connect_timeout=2,
                                            socket_timeout=2)
                    client.ping()
                    self.redis_client = client
                    self.redis_status = "connected"
                except Exception as exc:  # Redis chết -> SQLite gánh
                    self.redis_client = None
                    self.redis_status = f"unreachable ({exc}); SQLite only"

        self._init_db()
        self._hydrate_from_supabase()
        self._hydrate_team_ratings()

    @property
    def supabase_status(self) -> str:
        if not self.supabase:
            return ("disabled (thiếu SUPABASE_URL/"
                    "SUPABASE_SERVICE_ROLE_KEY); SQLite only")
        return self.supabase.status

    @property
    def supabase_error(self) -> Optional[str]:
        return self.supabase.last_error if self.supabase else None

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
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS match_predictions (
                        match_id TEXT PRIMARY KEY,
                        phase TEXT NOT NULL,
                        minute INTEGER DEFAULT 0,
                        score TEXT DEFAULT '0-0',
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS pick_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_id TEXT NOT NULL,
                        phase TEXT NOT NULL,
                        captured_at TEXT NOT NULL,
                        rank INTEGER NOT NULL,
                        market_group TEXT NOT NULL,
                        period TEXT NOT NULL,
                        selection TEXT NOT NULL,
                        odds REAL NOT NULL,
                        model_prob REAL NOT NULL,
                        edge REAL NOT NULL,
                        confidence_score REAL NOT NULL,
                        tier TEXT NOT NULL,
                        result TEXT,
                        settled_at TEXT,
                        profit_units REAL
                    )
                """)
                # Migration DB cũ (tạo trước khi có chấm kết quả): thêm
                # cột còn thiếu, giữ nguyên mọi kèo đã ghi.
                columns = {row[1] for row in conn.execute(
                    "PRAGMA table_info(pick_history)").fetchall()}
                for name, decl in (("result", "TEXT"),
                                   ("settled_at", "TEXT"),
                                   ("profit_units", "REAL")):
                    if name not in columns:
                        conn.execute(
                            "ALTER TABLE pick_history ADD COLUMN %s %s"
                            % (name, decl))
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_pick_history_match
                    ON pick_history (match_id, captured_at)
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_pick_history_stats
                    ON pick_history (tier, result, captured_at)
                """)
                # Ledger finished + booster: tạo sẵn để hydrate từ
                # Supabase ngay lúc khởi động, không chờ POST finished
                # đầu tiên mới có bảng (api/data_booster dùng chung DDL).
                conn.execute(FINISHED_LEDGER_SQL)
                conn.execute(BOOSTER_TABLE_SQL)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_booster_referee "
                    "ON %s (referee_key, league_key)" % BOOSTER_TABLE)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_booster_pair "
                    "ON %s (pair_key, played_at)" % BOOSTER_TABLE)
                conn.execute(TEAM_RATINGS_SQL)
                conn.execute(TEAM_RATING_APPLIED_SQL)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_team_ratings_league "
                    "ON team_ratings (league_key, elo DESC)")
                conn.commit()
            finally:
                if conn is not self._mem_conn:
                    conn.close()

    # ------------------------------------------------ Supabase bền
    def _hydrate_from_supabase(self) -> None:
        """Nạp muse_predictions/muse_finished_ledger xuống SQLite.

        Chỉ bổ sung phần SQLite chưa có (hoặc payload Supabase mới
        hơn): dữ kiện local chưa mirror kịp lúc Supabase chết không
        bị bản cũ trên Supabase ghi đè. Lỗi -> ghi trạng thái ở
        client, SQLite chạy tiếp, không crash khởi động.
        """
        if not self.supabase:
            return
        try:
            predictions = self.supabase.list_predictions()
            finished = self.supabase.list_finished()
        except Exception:
            return  # status/last_error đã ghi ở SupabaseStore
        with self._lock:
            conn = self._connect()
            try:
                for row in predictions:
                    match_id = row.get("match_id")
                    if not match_id:
                        continue
                    payload = row.get("payload") or {}
                    updated_at = str(row.get("updated_at") or
                                     payload.get("updated_at") or "")
                    local = conn.execute(
                        "SELECT updated_at, payload_json "
                        "FROM match_predictions "
                        "WHERE match_id = ?", (match_id,)).fetchone()
                    remote_dt = _parse_dt(updated_at)
                    local_dt = _parse_dt(local["updated_at"]) \
                        if local else None
                    # Guard SWR: payload Supabase rỗng top_picks (dù
                    # updated_at mới hơn) không đè kèo tốt local.
                    local_picks = []
                    if local:
                        try:
                            local_picks = _payload_picks(json.loads(
                                local["payload_json"]))
                        except ValueError:
                            local_picks = []
                    remote_empty_over_local = bool(
                        local_picks and not _payload_picks(payload))
                    if not remote_empty_over_local and (
                            local is None or (remote_dt and (
                                local_dt is None
                                or remote_dt > local_dt))):
                        conn.execute(
                            "INSERT OR REPLACE INTO match_predictions "
                            "(match_id, phase, minute, score, updated_at,"
                            " payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                            (match_id,
                             row.get("phase") or
                             payload.get("phase") or "EARLY",
                             int(row.get("minute") or
                                 payload.get("minute") or 0),
                             row.get("score") or
                             payload.get("score") or "0-0",
                             updated_at or datetime.now(
                                 timezone.utc).isoformat(),
                             json.dumps(payload, ensure_ascii=False)))
                    for pick in row.get("pick_history") or []:
                        if not isinstance(pick, dict) \
                                or pick.get("id") is None:
                            continue
                        conn.execute(
                            "INSERT OR IGNORE INTO pick_history (id,"
                            " match_id, phase, captured_at, rank,"
                            " market_group, period, selection, odds,"
                            " model_prob, edge, confidence_score, tier,"
                            " result, settled_at, profit_units)"
                            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,"
                            " ?, ?, ?, ?, ?)",
                            (int(pick["id"]),
                             pick.get("match_id") or match_id,
                             pick.get("phase") or "EARLY",
                             pick.get("captured_at") or updated_at,
                             int(pick.get("rank") or 1),
                             pick.get("market_group") or "",
                             pick.get("period") or "FT",
                             pick.get("selection") or "",
                             float(pick.get("odds") or 1.0),
                             float(pick.get("model_prob") or 0.0),
                             float(pick.get("edge") or 0.0),
                             float(pick.get("confidence_score") or 0.0),
                             pick.get("tier") or "THAM KHẢO",
                             pick.get("result"),
                             pick.get("settled_at"),
                             pick.get("profit_units")))
                    self.supabase_hydrated["predictions"] += 1
                for row in finished:
                    created = str(row.get("created_at") or
                                  datetime.now(timezone.utc).isoformat())
                    if row.get("match_id"):
                        conn.execute(
                            "INSERT OR IGNORE INTO "
                            "muse_finished_match_ledger (match_id,"
                            " web_match_id, payload_json, booster_status,"
                            " booster_done, booster_result_json,"
                            " created_at, updated_at)"
                            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (row["match_id"], row.get("web_match_id"),
                             json.dumps(row.get("payload") or {},
                                        ensure_ascii=False),
                             row.get("booster_status") or "pending",
                             1 if row.get("booster_done") else 0,
                             json.dumps(row["booster_result"],
                                        ensure_ascii=False)
                             if row.get("booster_result") is not None
                             else None,
                             created,
                             str(row.get("updated_at") or created)))
                    if row.get("home") and row.get("away") \
                            and row.get("home_goals") is not None \
                            and row.get("away_goals") is not None \
                            and row.get("match_key"):
                        values = [row.get(c) for c in BOOSTER_COLUMNS]
                        values[-1] = created
                        conn.execute(
                            "INSERT OR IGNORE INTO %s (%s) VALUES (%s)"
                            % (BOOSTER_TABLE,
                               ", ".join(BOOSTER_COLUMNS),
                               ", ".join("?" * len(BOOSTER_COLUMNS))),
                            values)
                    self.supabase_hydrated["finished"] += 1
                conn.commit()
            finally:
                if conn is not self._mem_conn:
                    conn.close()

    def _hydrate_team_ratings(self) -> None:
        """Hydrate Elo động (018) riêng sau 017: bảng chưa có ->
        lỗi nguyên văn ở client, phần 017 đã nạp giữ nguyên."""
        if not self.supabase:
            return
        if self.db_path == ":memory:":
            store = TeamRatingStore(
                self.db_path, supabase=self.supabase, hydrate=False,
                conn=self._connect(), lock=self._lock)
        else:
            store = TeamRatingStore(
                self.db_path, supabase=self.supabase, hydrate=False)
        counts = store.hydrate_from_supabase()
        self.supabase_hydrated["team_ratings"] = \
            counts.get("team_ratings", 0)
        self.supabase_hydrated["team_rating_applied"] = \
            counts.get("team_rating_applied", 0)

    def mirror_prediction(self, match_id: str) -> bool:
        """Mirror payload SWR + toàn bộ pick_history của trận lên
        muse_predictions. False khi tắt/lỗi (SQLite vẫn là bản đúng
        tại chỗ, lần ghi sau mirror lại toàn bộ nên tự lành)."""
        if not self.supabase:
            return False
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM match_predictions WHERE match_id = ?",
                    (match_id,)).fetchone()
                if row is None:
                    return False
                picks = [dict(r) for r in conn.execute(
                    "SELECT * FROM pick_history WHERE match_id = ? "
                    "ORDER BY id ASC", (match_id,)).fetchall()]
                record = dict(row)
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        updated_at = record["updated_at"]
        if _parse_dt(updated_at) is None:
            updated_at = datetime.now(timezone.utc).isoformat()
        try:
            self.supabase.upsert_prediction({
                "match_id": match_id,
                "phase": record["phase"],
                "minute": record["minute"],
                "score": record["score"],
                "payload": json.loads(record["payload_json"]),
                "pick_history": picks,
                "updated_at": updated_at,
            })
            return True
        except Exception:
            return False

    def mirror_finished(self, match_id: str) -> bool:
        """Mirror dòng ledger finished (payload/status booster) lên
        muse_finished_ledger, khóa 'id:<match_id>' khớp DataBooster
        để cột chuẩn hóa trọng tài/H2H nằm cùng một dòng."""
        if not self.supabase:
            return False
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM muse_finished_match_ledger "
                    "WHERE match_id = ?", (match_id,)).fetchone()
                if row is None:
                    return False
                record = dict(row)
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        try:
            payload = json.loads(record["payload_json"])
        except ValueError:
            payload = {"raw": record["payload_json"]}
        try:
            result = json.loads(record["booster_result_json"]) \
                if record.get("booster_result_json") else None
        except ValueError:
            result = None
        try:
            self.supabase.upsert_finished({
                "match_key": "id:" + str(match_id),
                "match_id": str(match_id),
                "web_match_id": record.get("web_match_id"),
                "payload": payload,
                "booster_status": record.get("booster_status")
                or "pending",
                "booster_done": bool(record.get("booster_done")),
                "booster_result": result,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            return True
        except Exception:
            return False

    def _redis_get(self, match_id: str) -> Optional[str]:
        if not self.redis_client:
            return None
        try:
            return self.redis_client.get(f"muse:pred:{match_id}")
        except Exception as exc:
            self.redis_status = f"get failed ({exc}); SQLite fallback"
            return None

    def _redis_set(self, match_id: str, raw_json: str) -> None:
        if not self.redis_client:
            return
        try:
            self.redis_client.setex(f"muse:pred:{match_id}", 3600, raw_json)
        except Exception as exc:
            self.redis_status = f"set failed ({exc}); SQLite fallback"

    def get_latest_state(self, match_id: str) -> Optional[Dict[str, Any]]:
        cached = self._redis_get(match_id)
        if cached:
            try:
                return json.loads(cached)
            except (ValueError, TypeError):
                pass  # cache hỏng -> đọc SQLite, không trả rác

        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT payload_json FROM match_predictions "
                    "WHERE match_id = ?",
                    (match_id,),
                ).fetchone()
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        if not row:
            return self._fetch_state_from_supabase(match_id)
        data = json.loads(row["payload_json"])
        if not _payload_picks(data):
            # State local rỗng (legacy) không che kèo đã mirror ở
            # instance khác: thử Supabase trước khi trả rỗng.
            remote = self._fetch_state_from_supabase(match_id)
            if remote is not None:
                return remote
        self._redis_set(match_id, row["payload_json"])
        return data

    def _fetch_state_from_supabase(
            self, match_id: str) -> Optional[Dict[str, Any]]:
        """Đọc xuyên Supabase khi SQLite local miss/rỗng.

        Instance mới khởi động trước khi LINEUP được mirror (hydrate
        lúc start chưa thấy) mà evaluate IN_PLAY odds rỗng thì phải
        tìm thấy kèo cũ trên Supabase, không trả trống. Chỉ nhận
        payload có top_picks thật; nạp xuống SQLite để lần sau local.
        Lỗi Supabase -> None, status/last_error ghi ở client.
        """
        getter = getattr(self.supabase, "get_prediction", None) \
            if self.supabase else None
        if getter is None:
            return None
        try:
            row = getter(match_id)
        except Exception:
            return None
        if not isinstance(row, dict):
            return None
        payload = row.get("payload") or {}
        if not _payload_picks(payload):
            return None
        payload.setdefault("match_id", match_id)
        raw_json = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO match_predictions "
                    "(match_id, phase, minute, score, updated_at,"
                    " payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                    (match_id,
                     row.get("phase") or payload.get("phase") or "EARLY",
                     int(row.get("minute") or payload.get("minute")
                         or 0),
                     row.get("score") or payload.get("score") or "0-0",
                     str(row.get("updated_at")
                         or payload.get("updated_at")
                         or datetime.now(timezone.utc).isoformat()),
                     raw_json))
                conn.commit()
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        self._redis_set(match_id, raw_json)
        return payload

    def save_state(self, match_id: str, payload: Dict[str, Any],
                   log_history: bool = True) -> bool:
        """Lưu state SWR. Trả True khi đã ghi, False khi guard giữ cũ.

        Guard cứng ở lớp storage (mọi caller): payload top_picks
        rỗng không bao giờ ghi (không tạo state rỗng, không đè kèo
        LINEUP/IN_PLAY tốt khi odds khóa), payload lùi pha không đè
        state pha muộn hơn. Muốn báo đang cập nhật thì ghi payload
        pha mới kèm pick cũ (pipeline SWR), không ghi rỗng.
        """
        if not _payload_picks(payload):
            return False
        raw_json = json.dumps(payload, ensure_ascii=False)
        phase = payload.get("phase") or "EARLY"
        minute = int(payload.get("minute") or 0)
        score = payload.get("score") or "0-0"
        updated_at = payload.get("updated_at") or datetime.now(
            timezone.utc).isoformat()

        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT phase, payload_json FROM match_predictions "
                    "WHERE match_id = ?", (match_id,)).fetchone()
                if existing is not None:
                    try:
                        existing_picks = _payload_picks(json.loads(
                            existing["payload_json"]))
                    except ValueError:
                        existing_picks = []
                    if existing_picks and _phase_order(phase) < \
                            _phase_order(existing["phase"]):
                        return False
                conn.execute(
                    """
                    INSERT INTO match_predictions (match_id, phase, minute,
                        score, updated_at, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(match_id) DO UPDATE SET
                        phase = excluded.phase,
                        minute = excluded.minute,
                        score = excluded.score,
                        updated_at = excluded.updated_at,
                        payload_json = excluded.payload_json
                    """,
                    (match_id, phase, minute, score, updated_at, raw_json),
                )

                if log_history:
                    for pick in payload.get("top_picks", []) or []:
                        model_prob = pick.get("model_prob")
                        if model_prob is None:
                            model_prob = pick.get("p_calibrated", 0.0)
                        conn.execute(
                            """
                            INSERT INTO pick_history (
                                match_id, phase, captured_at, rank,
                                market_group, period, selection, odds,
                                model_prob, edge, confidence_score, tier
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                match_id,
                                phase,
                                updated_at,
                                int(pick.get("rank") or 1),
                                pick.get("market_group") or "",
                                pick.get("period") or "FT",
                                pick.get("selection") or "",
                                float(pick.get("odds") or 1.0),
                                float(model_prob or 0.0),
                                float(pick.get("edge") or 0.0),
                                float(pick.get("confidence_score") or 0.0),
                                pick.get("tier") or "THAM KHẢO",
                            ),
                        )
                conn.commit()
            finally:
                if conn is not self._mem_conn:
                    conn.close()

        self._redis_set(match_id, raw_json)
        self.mirror_prediction(match_id)
        return True

    def get_pick_history(self, match_id: str,
                         limit: int = 100) -> List[Dict[str, Any]]:
        """Lịch sử kèo đã ghi cho 1 trận, mới nhất trước (audit/sổ chấm)."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM pick_history WHERE match_id = ? "
                    "ORDER BY id DESC LIMIT ?",
                    (match_id, int(limit)),
                ).fetchall()
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        return [dict(row) for row in rows]

    def settle_pick(self, pick_id: int, result: Any,
                    settled_at: Optional[str] = None
                    ) -> Optional[Dict[str, Any]]:
        """Chấm kết quả thật cho 1 dòng pick_history.

        Trả dòng đã cập nhật, hoặc None nếu pick_id không tồn tại.
        result lạ -> ValueError. Chấm lại cùng pick_id ghi đè kết quả
        cũ (sửa chấm sai), profit_units tính lại từ odds đã lưu.
        """
        normalized = normalize_result(result)
        if normalized is None:
            raise ValueError("result không được rỗng")
        when = settled_at or datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM pick_history WHERE id = ?",
                    (int(pick_id),)).fetchone()
                if row is None:
                    return None
                profit = profit_units_for(normalized, row["odds"])
                conn.execute(
                    "UPDATE pick_history SET result = ?, settled_at = ?, "
                    "profit_units = ? WHERE id = ?",
                    (normalized, when, profit, int(pick_id)))
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM pick_history WHERE id = ?",
                    (int(pick_id),)).fetchone()
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        result_row = dict(updated)
        self.mirror_prediction(result_row["match_id"])
        return result_row

    def settle_picks(self, settlements: List[Dict[str, Any]]
                     ) -> List[Dict[str, Any]]:
        """Chấm cả lô trong 1 transaction: lỗi 1 dòng thì không chấm dòng nào.

        Mỗi phần tử: {pick_id, result, settled_at?}. result lạ ->
        ValueError, pick_id không tồn tại -> KeyError(pick_id).
        """
        prepared = []
        for item in settlements:
            normalized = normalize_result(item.get("result"))
            if normalized is None:
                raise ValueError("result không được rỗng")
            prepared.append((int(item["pick_id"]), normalized,
                             item.get("settled_at")))
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                rows = {}
                for pick_id, _, _ in prepared:
                    row = conn.execute(
                        "SELECT * FROM pick_history WHERE id = ?",
                        (pick_id,)).fetchone()
                    if row is None:
                        raise KeyError(pick_id)
                    rows[pick_id] = row
                for pick_id, result, settled_at in prepared:
                    conn.execute(
                        "UPDATE pick_history SET result = ?, "
                        "settled_at = ?, profit_units = ? WHERE id = ?",
                        (result, settled_at or now,
                         profit_units_for(result, rows[pick_id]["odds"]),
                         pick_id))
                conn.commit()
                updated = [dict(conn.execute(
                    "SELECT * FROM pick_history WHERE id = ?",
                    (pick_id,)).fetchone())
                    for pick_id, _, _ in prepared]
            finally:
                if conn is not self._mem_conn:
                    conn.close()
        for match_id in {row["match_id"] for row in updated}:
            self.mirror_prediction(match_id)
        return updated

    def get_winrate_stats(
            self, phase: Optional[str] = None,
            rank: Optional[int] = None,
            market_group: Optional[str] = None,
            period: Optional[str] = None,
            since: Optional[str] = None,
            until: Optional[str] = None,
            scope: str = "all") -> Dict[str, Any]:
        """Thống kê tỷ lệ ăn thực tế từ pick_history theo nhãn.

        Chỉ kèo đã chấm kết quả (result khác NULL, trừ VOID) mới vào
        mẫu số win_rate/ROI; kèo chưa chấm đếm riêng ở pending_picks
        và win_rate=None khi chưa có kèo nào chấm được. ``scope``:
        all = mọi dòng đã ghi; latest_per_match_phase_rank = dòng mới
        nhất mỗi trận/pha/hạng; latest_per_match_rank = dòng mới nhất
        mỗi trận/hạng (tránh một kèo lặp qua nhiều pha bị đếm nhiều lần).
        """
        if scope not in ("all", "latest_per_match_phase_rank",
                         "latest_per_match_rank"):
            raise ValueError("scope không hợp lệ: %r" % (scope,))
        since_dt = _parse_dt(since) if since else None
        until_dt = _parse_dt(until) if until else None
        if since and since_dt is None:
            raise ValueError("since không phải ISO datetime: %r" % (since,))
        if until and until_dt is None:
            raise ValueError("until không phải ISO datetime: %r" % (until,))

        clauses: List[str] = []
        params: List[Any] = []
        if phase:
            clauses.append("UPPER(phase) = ?")
            params.append(str(phase).upper())
        if rank is not None:
            clauses.append("rank = ?")
            params.append(int(rank))
        if market_group:
            clauses.append("UPPER(market_group) = ?")
            params.append(str(market_group).upper())
        if period:
            clauses.append("UPPER(period) = ?")
            params.append(str(period).upper())
        sql = "SELECT * FROM pick_history"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id ASC"

        with self._lock:
            conn = self._connect()
            try:
                rows = [dict(row) for row in
                        conn.execute(sql, params).fetchall()]
            finally:
                if conn is not self._mem_conn:
                    conn.close()

        if since_dt or until_dt:
            kept = []
            for row in rows:
                captured = _parse_dt(row.get("captured_at"))
                if captured is None:
                    continue
                if since_dt and captured < since_dt:
                    continue
                if until_dt and captured > until_dt:
                    continue
                kept.append(row)
            rows = kept

        if scope != "all":
            latest: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
            for row in rows:  # id tăng dần: dòng sau đè dòng trước
                if scope == "latest_per_match_phase_rank":
                    key = (row["match_id"], row["phase"], row["rank"])
                else:
                    key = (row["match_id"], row["rank"])
                latest[key] = row
            rows = sorted(latest.values(), key=lambda r: r["id"])

        def summarize(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
            counts = {"WIN": 0, "HALF_WIN": 0, "PUSH": 0,
                      "HALF_LOSE": 0, "LOSE": 0, "VOID": 0}
            pending = invalid = 0
            profit = weight_sum = 0.0
            odds_sum = prob_sum = score_sum = edge_sum = 0.0
            brier_sum = 0.0
            graded = 0
            for row in subset:
                try:
                    result = normalize_result(row.get("result"))
                except ValueError:
                    invalid += 1
                    continue
                if result is None:
                    pending += 1
                    continue
                counts[result] += 1
                if result == "VOID":
                    continue
                graded += 1
                stored_profit = row.get("profit_units")
                profit += (float(stored_profit)
                           if stored_profit is not None
                           else profit_units_for(result, row["odds"]))
                weight = _RESULT_WEIGHT[result]
                weight_sum += weight
                odds_sum += float(row["odds"] or 0.0)
                prob = float(row["model_prob"] or 0.0)
                prob_sum += prob
                score_sum += float(row["confidence_score"] or 0.0)
                edge_sum += float(row["edge"] or 0.0)
                brier_sum += (prob - weight) ** 2
            decisive = (counts["WIN"] + counts["HALF_WIN"]
                        + counts["HALF_LOSE"] + counts["LOSE"])
            win_rate = ((counts["WIN"] + 0.5 * counts["HALF_WIN"])
                        / decisive) if decisive else None
            effective = (weight_sum / graded) if graded else None
            avg_prob = (prob_sum / graded) if graded else None
            return {
                "total_picks": len(subset),
                "settled_picks": graded + counts["VOID"],
                "graded_picks": graded,
                "pending_picks": pending,
                "invalid_result_picks": invalid,
                "wins": counts["WIN"],
                "half_wins": counts["HALF_WIN"],
                "pushes": counts["PUSH"],
                "half_loses": counts["HALF_LOSE"],
                "losses": counts["LOSE"],
                "voids": counts["VOID"],
                "win_rate": (round(win_rate, 4)
                             if win_rate is not None else None),
                "win_rate_pct": (round(win_rate * 100, 2)
                                 if win_rate is not None else None),
                "effective_win_rate": (round(effective, 4)
                                       if effective is not None else None),
                "profit_units": round(profit, 4),
                "roi": (round(profit / graded, 4) if graded else None),
                "roi_pct": (round(profit / graded * 100, 2)
                            if graded else None),
                "avg_odds": (round(odds_sum / graded, 4)
                             if graded else None),
                "avg_model_prob": (round(avg_prob, 4)
                                   if avg_prob is not None else None),
                "calibration_gap": (
                    round(effective - avg_prob, 4)
                    if effective is not None and avg_prob is not None
                    else None),
                "brier_score": (round(brier_sum / graded, 4)
                                if graded else None),
                "avg_confidence_score": (
                    round(score_sum / graded, 2) if graded else None),
                "avg_edge": (round(edge_sum / graded, 4)
                             if graded else None),
                "sample_note": (
                    "Chưa có kèo nào được chấm kết quả; win_rate để "
                    "null, không tính 0%." if graded == 0 else
                    "Mẫu nhỏ (%d kèo đã chấm), tỷ lệ còn dao động mạnh."
                    % graded if graded < 30 else None),
            }

        by_tier: Dict[str, List[Dict[str, Any]]] = {
            code: [] for code, _, _ in TIER_META}
        for row in rows:
            by_tier.setdefault(normalize_tier(row.get("tier")), []).append(row)

        tiers = []
        for code, label, badge in TIER_META:
            tiers.append({"tier": code, "label": label, "badge": badge,
                          **summarize(by_tier[code])})
        if by_tier.get("UNKNOWN"):
            tiers.append({"tier": "UNKNOWN", "label": "KHÔNG RÕ NHÃN",
                          "badge": "KHÔNG RÕ NHÃN",
                          **summarize(by_tier["UNKNOWN"])})

        return {
            "source": "pick_history",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "filters": {
                "phase": phase, "rank": rank,
                "market_group": market_group, "period": period,
                "since": since, "until": until, "scope": scope,
            },
            "definitions": {
                "win_rate": "(wins + 0.5*half_wins) / (wins + half_wins "
                            "+ half_loses + losses); hòa tiền/hủy kèo "
                            "không vào mẫu số",
                "effective_win_rate": "trọng số WIN=1, HALF_WIN=0.75, "
                                      "PUSH=0.5, HALF_LOSE=0.25, LOSE=0 "
                                      "trên kèo đã chấm (trừ VOID), "
                                      "khớp W = p_win + 0.5*p_push",
                "roi": "profit_units / graded_picks, mỗi kèo 1 unit",
                "pending": "kèo chưa chấm kết quả không vào mẫu số; "
                           "chưa chấm kèo nào thì win_rate=null",
            },
            "overall": summarize(rows),
            "tiers": tiers,
        }
