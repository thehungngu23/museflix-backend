"""Elo động bền vững theo đội/giải — bảng ``team_ratings`` (02/01/2027).

Thay lớp Elo ephemeral cũ (derived.elo_from_last_ten: tính lại từ
last10 mỗi slate, prior 1500 cho mọi đối thủ, mất sau mỗi lượt) bằng
rating có trạng thái:

- Khởi tạo (seed) từ BXH thật (standings.full: điểm/trận + hiệu số/
  trận, co về 1500 theo số trận đã đá) trộn phong độ gần (form
  W/D/L hoặc lastTen) khi có. Thiếu cả BXH lẫn phong độ -> không tạo
  rating (fail-closed, không bịa 1500 giả danh dữ kiện); đội chỉ xuất
  hiện qua trận FINISHED thì seed 1500 ghi rõ
  ``seed_source='finished-default-1500'``.
- Cập nhật động mỗi trận FINISHED qua DataBooster: K=20, lợi thế sân
  nhà +60 chỉ trong kỳ vọng, hệ số chênh bàn như derived cũ, delta
  zero-sum hai đội. Idempotent bằng sổ ``team_rating_applied``
  (match_key): gọi lại cùng trận không cộng delta lần hai, kể cả khi
  lần đầu crash giữa ghi booster và cập nhật rating. Trận đá TRƯỚC
  thời điểm seed (đã nằm trong BXH/phong độ dùng để seed) bị bỏ qua
  delta=0 để không đếm trùng kết quả.
- Prior blending đầu mùa: mùa mới đội đá <5 trận thì seed trộn với
  prior tính từ tối đa 10 trận cuối mùa trước (derived cấp từ
  lastTen lọc trước mốc mùa; trọng số prior (5-played)/10, tối đa
  0.5 ở played=0, về 0 khi played>=5). Sang mùa mới (nhãn mùa đổi)
  rating cũ regress 25% về 1500 làm prior nếu không có last10 mùa
  trước, rồi blend lại theo played của mùa mới — chỉ blend một lần
  lúc seed/rollover, không reseed BXH mỗi slate (sẽ xóa cập nhật
  động và đếm trùng).
- Bền: SQLite là store làm việc, mirror Supabase
  ``muse_team_ratings`` + ``muse_team_rating_applied`` (migration
  018, RLS không policy như 017) khi có env; hydrate lúc khởi động.
  Mirror applied TRƯỚC ratings: applied giữ elo_after của hai đội nên
  crash giữa hai lần mirror vẫn khôi phục được rating từ applied lúc
  hydrate (không bao giờ đếm delta hai lần). Supabase lỗi/chưa chạy
  018 -> SQLite gánh, trạng thái ở client như 017.

Lọc đa giải (Sếp 19:27 02/01/2027, src/competitions.py): seed/prior/
cập nhật FINISHED CHỈ từ Domestic League + UCL/UEL/UECL. Trận cúp
quốc nội/giao hữu/ngoài nhóm ghi sổ applied delta=0 (idempotent,
audit được) nhưng không chạm rating; dự đoán trận cúp mượn rating
giải chính qua get_for_match. Giải không nhận diện được cũng không
áp (fail-closed).

Hệ số seed là heuristic khởi tạo, CHƯA backtest: chỉ để rating đầu
tiên có thứ tự đúng theo BXH/phong độ; cập nhật FINISHED mới là phần
động thật. Không khẳng định đây là Elo chính thức của nguồn nào.
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    from .competitions import classify_competition
    from .supabase_store import SupabaseStore
except ImportError:  # import thẳng module (không qua package src)
    from competitions import classify_competition  # type: ignore
    from supabase_store import SupabaseStore  # type: ignore

_AUTO = object()

ELO_PRIOR = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 60.0
ELO_MIN, ELO_MAX = 1150.0, 1900.0
PRIOR_MAX_PLAYED = 5        # mùa mới <5 trận mới blend prior
PRIOR_LAST_N = 10           # tối đa 10 trận cuối mùa trước
PRIOR_MIN_N = 3             # prior <3 trận thật thì không dùng

RATINGS_TABLE = "team_ratings"
APPLIED_TABLE = "team_rating_applied"

RATING_COLUMNS = (
    "league_key", "league", "team_key", "team", "elo", "matches",
    "season", "season_played", "prior_elo", "prior_n", "prior_season",
    "prior_weight", "seed_source", "seeded_as_of", "last_match_key",
    "last_played_at", "created_at", "updated_at")

APPLIED_COLUMNS = (
    "match_key", "league_key", "home_key", "away_key", "delta",
    "home_elo_after", "away_elo_after", "home_matches_after",
    "away_matches_after", "played_at", "note", "applied_at")

TEAM_RATINGS_SQL = """
    CREATE TABLE IF NOT EXISTS team_ratings (
        league_key TEXT NOT NULL,
        league TEXT,
        team_key TEXT NOT NULL,
        team TEXT NOT NULL,
        elo REAL NOT NULL,
        matches INTEGER NOT NULL DEFAULT 0,
        season TEXT,
        season_played INTEGER,
        prior_elo REAL,
        prior_n INTEGER,
        prior_season TEXT,
        prior_weight REAL,
        seed_source TEXT,
        seeded_as_of TEXT,
        last_match_key TEXT,
        last_played_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (league_key, team_key)
    )
"""

TEAM_RATING_APPLIED_SQL = """
    CREATE TABLE IF NOT EXISTS team_rating_applied (
        match_key TEXT PRIMARY KEY,
        league_key TEXT NOT NULL,
        home_key TEXT NOT NULL,
        away_key TEXT NOT NULL,
        delta REAL NOT NULL DEFAULT 0,
        home_elo_after REAL,
        away_elo_after REAL,
        home_matches_after INTEGER,
        away_matches_after INTEGER,
        played_at TEXT,
        note TEXT,
        applied_at TEXT NOT NULL
    )
"""


def norm_key(value: Any) -> str:
    """Khóa so khớp tên đội/giải: bỏ dấu, thường hóa (như DataBooster)."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def elo_delta(home_elo: float, away_elo: float,
              home_goals: float, away_goals: float) -> float:
    """Delta cho đội nhà (đội khách nhận -delta, zero-sum).

    Cùng công thức derived.elo_from_last_ten cũ: kỳ vọng có +60 sân
    nhà, K=20 nhân hệ số chênh bàn 1 + 0.25*min(3, |gd|-1).
    """
    exp_h = 1.0 / (1.0 + 10.0 ** (-((home_elo + ELO_HOME_ADV)
                                     - away_elo) / 400.0))
    score_h = 1.0 if home_goals > away_goals else \
        0.5 if home_goals == away_goals else 0.0
    margin = 1.0 + 0.25 * min(3.0, abs(home_goals - away_goals) - 1.0) \
        if home_goals != away_goals else 1.0
    return ELO_K * margin * (score_h - exp_h)


def parse_season_label(value: Any) -> Optional[str]:
    """'2026-27 English Premier League'/'2026/27'/2026 -> '2026-27'.

    Số nguyên/năm đơn (giải năm dương lịch) giữ '2026'. Không nhận
    diện được -> None (không đoán mùa, không rollover/blend bừa).
    """
    if value is None or value == "":
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return "%d-%02d" % (value, (value + 1) % 100) \
            if 1900 <= value <= 2100 else None
    text = str(value).strip()
    m = re.search(r"(20\d{2})\s*[-/](\d{2})\b", text)
    if m:
        return "%s-%s" % (m.group(1), m.group(2))
    m = re.fullmatch(r"(20\d{2})", text)
    return m.group(1) if m else None


def season_start_year(season: Optional[str]) -> Optional[int]:
    m = re.match(r"(20\d{2})", str(season or ""))
    return int(m.group(1)) if m else None


def _num(row: Any, *keys: str) -> Optional[float]:
    if not isinstance(row, dict):
        return None
    for key in keys:
        v = row.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        if isinstance(v, str):
            try:
                return float(v.replace("+", ""))
            except ValueError:
                continue
    return None


def seed_elo_from_standing(standing: Any,
                           league_avg_ppg: Optional[float] = None
                           ) -> Optional[Tuple[float, int]]:
    """(elo_seed, played) từ 1 dòng BXH; None khi thiếu played/points.

    elo = 1500 + [180*(ppg - avg_ppg) + 60*gd/trận] * played/(played+6)
    avg_ppg lấy từ toàn bảng khi cấp, mặc định 1.35 (mức giải có hòa).
    played=0 -> 1500 trung tính (BXH chưa nói gì), prior blend gánh.
    """
    played = _num(standing, "played", "matches", "games")
    points = _num(standing, "points", "pts")
    if played is None or points is None or played < 0:
        return None
    played_i = int(played)
    if played_i == 0:
        return ELO_PRIOR, 0
    gf = _num(standing, "goalsFor", "gf", "goals_for")
    ga = _num(standing, "goalsAgainst", "ga", "goals_against")
    gd = _num(standing, "gd", "goalDiff", "goal_diff")
    if gd is None and gf is not None and ga is not None:
        gd = gf - ga
    avg_ppg = league_avg_ppg if league_avg_ppg else 1.35
    raw = 180.0 * (points / played_i - avg_ppg)
    if gd is not None:
        raw += 60.0 * (gd / played_i)
    shrink = played_i / (played_i + 6.0)
    return _clamp(ELO_PRIOR + raw * shrink, ELO_MIN, ELO_MAX), played_i


def seed_elo_from_form(form: Any, last_ten: Any = None
                       ) -> Optional[Tuple[float, int]]:
    """(elo_seed, n) từ phong độ: form ['W','D',...] hoặc lastTen gf/ga.

    elo = 1500 + 160*(ppg_form - 1.35) * n/(n+4). Rỗng -> None.
    """
    results: List[float] = []
    for r in form or []:
        key = str(r or "").strip().upper()[:1]
        if key in ("W", "D", "L"):
            results.append(3.0 if key == "W" else 1.0 if key == "D"
                           else 0.0)
    if not results:
        for m in last_ten or []:
            if not isinstance(m, dict):
                continue
            gf, ga = _num(m, "gf"), _num(m, "ga")
            res = str(m.get("result") or "").strip().upper()[:1]
            if gf is not None and ga is not None:
                results.append(3.0 if gf > ga else 1.0 if gf == ga
                               else 0.0)
            elif res in ("W", "D", "L"):
                results.append(3.0 if res == "W" else 1.0
                               if res == "D" else 0.0)
    if not results:
        return None
    n = len(results)
    ppg = sum(results) / n
    shrink = n / (n + 4.0)
    return _clamp(ELO_PRIOR + 160.0 * (ppg - 1.35) * shrink,
                  ELO_MIN, ELO_MAX), n


def blend_prior(seed_elo: float, played: Optional[int],
                prior: Optional[Dict[str, Any]]
                ) -> Tuple[float, float]:
    """Trộn prior mùa trước khi mùa mới played<5.

    Trả (elo, prior_weight). prior_weight=(5-played)/10 (played=0 ->
    0.5, played=4 -> 0.1, played>=5 hoặc prior thiếu/n<3 -> 0).
    """
    if not prior or played is None or played >= PRIOR_MAX_PLAYED:
        return seed_elo, 0.0
    prior_elo = prior.get("elo")
    prior_n = prior.get("n")
    if prior_elo is None or (prior_n is not None
                             and prior_n < PRIOR_MIN_N):
        return seed_elo, 0.0
    weight = (PRIOR_MAX_PLAYED - max(0, played)) / 10.0
    return (1.0 - weight) * seed_elo + weight * float(prior_elo), weight


class TeamRatingStore:
    """Kho Elo động SQLite + mirror Supabase (muse_team_ratings)."""

    def __init__(self, db_path: str = "data/muse_predictions.db",
                 supabase: Any = _AUTO, hydrate: bool = True,
                 conn: Optional[sqlite3.Connection] = None,
                 lock: Optional[threading.Lock] = None):
        self.db_path = str(db_path)
        self._lock = lock or threading.Lock()
        self._shared_conn = conn
        self._mem_conn: Optional[sqlite3.Connection] = conn
        if supabase is _AUTO:
            self.supabase = SupabaseStore.from_env()
        elif supabase:
            self.supabase = supabase
        else:
            self.supabase = None
        self.hydrated = {"team_ratings": 0, "team_rating_applied": 0}
        if self.db_path != ":memory:" and conn is None:
            parent = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(parent, exist_ok=True)
        self._init_db()
        if hydrate:
            self.hydrate_from_supabase()

    @property
    def supabase_status(self) -> str:
        if not self.supabase:
            return ("disabled (thiếu SUPABASE_URL/"
                    "SUPABASE_SERVICE_ROLE_KEY); SQLite only")
        return self.supabase.status

    # ------------------------------------------------------------ DB core
    def _connect(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        if self.db_path == ":memory:":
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

    def _release(self, conn: sqlite3.Connection) -> None:
        if conn is not self._mem_conn:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(TEAM_RATINGS_SQL)
                conn.execute(TEAM_RATING_APPLIED_SQL)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_team_ratings_league "
                    "ON team_ratings (league_key, elo DESC)")
                conn.commit()
            finally:
                self._release(conn)

    initialize = _init_db

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None \
                    and self._shared_conn is None:
                self._mem_conn.close()
            self._mem_conn = self._shared_conn

    # ------------------------------------------------------- Supabase bền
    def hydrate_from_supabase(self) -> Dict[str, int]:
        """Nạp muse_team_ratings/applied xuống SQLite (chỉ bổ sung/
        bản mới hơn), rồi đối soát applied->rating. Lỗi (chưa chạy
        018) ghi ở client, SQLite chạy tiếp."""
        if not self.supabase:
            return dict(self.hydrated)
        try:
            ratings = self.supabase.list_team_ratings()
            applied = self.supabase.list_team_rating_applied()
        except Exception:
            return dict(self.hydrated)
        with self._lock:
            conn = self._connect()
            try:
                for row in ratings:
                    if not row.get("team_key") \
                            or row.get("elo") is None:
                        continue
                    values = [row.get(c) for c in RATING_COLUMNS]
                    values[RATING_COLUMNS.index("league_key")] = \
                        row.get("league_key") or ""
                    values[RATING_COLUMNS.index("team")] = \
                        row.get("team") or row["team_key"]
                    values[RATING_COLUMNS.index("matches")] = \
                        int(row.get("matches") or 0)
                    values[RATING_COLUMNS.index("created_at")] = \
                        str(row.get("created_at") or _now())
                    values[RATING_COLUMNS.index("updated_at")] = \
                        str(row.get("updated_at") or _now())
                    local = conn.execute(
                        "SELECT updated_at FROM team_ratings WHERE "
                        "league_key=? AND team_key=?",
                        (values[0], row["team_key"])).fetchone()
                    if local is None or str(values[-1]) > \
                            str(local["updated_at"]):
                        conn.execute(
                            "INSERT OR REPLACE INTO team_ratings (%s) "
                            "VALUES (%s)" % (
                                ", ".join(RATING_COLUMNS),
                                ", ".join("?" * len(RATING_COLUMNS))),
                            values)
                    self.hydrated["team_ratings"] += 1
                for row in applied:
                    if not row.get("match_key"):
                        continue
                    values = [row.get(c) for c in APPLIED_COLUMNS]
                    values[APPLIED_COLUMNS.index("league_key")] = \
                        row.get("league_key") or ""
                    values[APPLIED_COLUMNS.index("delta")] = \
                        float(row.get("delta") or 0.0)
                    values[APPLIED_COLUMNS.index("applied_at")] = \
                        str(row.get("applied_at") or _now())
                    conn.execute(
                        "INSERT OR IGNORE INTO team_rating_applied "
                        "(%s) VALUES (%s)" % (
                            ", ".join(APPLIED_COLUMNS),
                            ", ".join("?" * len(APPLIED_COLUMNS))),
                        values)
                    self.hydrated["team_rating_applied"] += 1
                self._reconcile_locked(conn)
                conn.commit()
            finally:
                self._release(conn)
        return dict(self.hydrated)

    def _reconcile_locked(self, conn: sqlite3.Connection) -> None:
        """Khôi phục rating từ applied mới nhất của đội khi mirror
        ratings hụt sau mirror applied (crash giữa hai lần mirror).

        Chỉ chạm đội mà applied mới nhất (theo applied_at) chưa phản
        ánh ở last_match_key và rating cũ hơn applied đó; rating đã
        seed/cập nhật sau applied thì giữ nguyên.
        """
        rows = conn.execute(
            "SELECT * FROM team_rating_applied ORDER BY applied_at ASC"
        ).fetchall()
        latest: Dict[Tuple[str, str], Tuple[sqlite3.Row, str]] = {}
        for row in rows:
            latest[(row["league_key"], row["home_key"])] = (row, "home")
            latest[(row["league_key"], row["away_key"])] = (row, "away")
        for (league_key, team_key), (row, side) in latest.items():
            elo_after = row[side + "_elo_after"]
            if elo_after is None:
                continue
            rating = conn.execute(
                "SELECT * FROM team_ratings WHERE league_key=? AND "
                "team_key=?", (league_key, team_key)).fetchone()
            if rating is None:
                continue
            if rating["last_match_key"] == row["match_key"]:
                continue
            if str(rating["updated_at"]) >= str(row["applied_at"]):
                continue
            if int(rating["matches"] or 0) >= int(
                    row[side + "_matches_after"] or 0):
                continue
            matches_after = row[side + "_matches_after"]
            conn.execute(
                "UPDATE team_ratings SET elo=?, matches=?, "
                "last_match_key=?, last_played_at=?, updated_at=? "
                "WHERE league_key=? AND team_key=?",
                (elo_after,
                 max(int(rating["matches"] or 0),
                     int(matches_after or 0)),
                 row["match_key"], row["played_at"],
                 row["applied_at"], league_key, team_key))

    def _mirror_rating(self, row: Dict[str, Any]) -> bool:
        if not self.supabase:
            return False
        try:
            self.supabase.upsert_team_rating(
                {c: row.get(c) for c in RATING_COLUMNS})
            return True
        except Exception:
            return False

    def _mirror_applied(self, row: Dict[str, Any]) -> bool:
        if not self.supabase:
            return False
        try:
            self.supabase.upsert_team_rating_applied(
                {c: row.get(c) for c in APPLIED_COLUMNS})
            return True
        except Exception:
            return False

    # ------------------------------------------------------------- Đọc
    def get(self, league: Any, team: Any) -> Optional[Dict[str, Any]]:
        league_key, team_key = norm_key(league), norm_key(team)
        if not team_key:
            return None
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM team_ratings WHERE league_key=? "
                    "AND team_key=?", (league_key, team_key)).fetchone()
            finally:
                self._release(conn)
        return dict(row) if row else None

    def get_for_match(self, league: Any, team: Any,
                      league_name: Any = None
                      ) -> Optional[Dict[str, Any]]:
        """Rating dùng để dự đoán 1 trận của ``league``.

        Giải đủ điều kiện Elo -> đúng bucket giải đó. Cúp/giao hữu/
        ngoài nhóm -> mượn rating Domestic League của đội (ưu tiên
        domestic hơn UEFA, rồi matches/updated mới nhất); không có
        rating giải chính -> None (fail-closed, không bịa bucket cúp).
        """
        comp = classify_competition(league, league_name)
        if comp["elo_xg_eligible"]:
            return self.get(league, team)
        team_key = norm_key(team)
        if not team_key:
            return None
        with self._lock:
            conn = self._connect()
            try:
                return self._get_for_match_locked(conn, team_key)
            finally:
                self._release(conn)

    def _get_for_match_locked(self, conn, team_key):
        rows = conn.execute(
            "SELECT * FROM team_ratings WHERE team_key=?",
            (team_key,)).fetchall()
        candidates = []
        for row in rows:
            row = dict(row)
            kind = classify_competition(
                row.get("league"))["kind"]
            if kind not in ("domestic_league", "uefa_club"):
                continue
            candidates.append(
                (0 if kind == "domestic_league" else 1,
                 -int(row.get("matches") or 0),
                 str(row.get("updated_at") or ""), row))
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]))
        # updated_at mới nhất trong nhóm ưu tiên cao nhất
        best = [c for c in candidates
                if c[0] == candidates[0][0] and c[1] == candidates[0][1]]
        return max(best, key=lambda x: x[2])[3]

    def list_ratings(self, league: Any = None
                     ) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if league:
                    rows = conn.execute(
                        "SELECT * FROM team_ratings WHERE league_key=? "
                        "ORDER BY elo DESC", (norm_key(league),)
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM team_ratings ORDER BY "
                        "league_key, elo DESC").fetchall()
            finally:
                self._release(conn)
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ Seed
    def ensure_team(self, league: Any, team: Any,
                    standing: Any = None, form: Any = None,
                    last_ten: Any = None,
                    league_avg_ppg: Optional[float] = None,
                    season: Any = None, as_of: Optional[str] = None,
                    prior: Optional[Dict[str, Any]] = None,
                    league_name: Any = None
                    ) -> Optional[Dict[str, Any]]:
        """Seed/rollover 1 đội từ BXH+phong độ; trả rating hiện hành.

        - Chưa có rating + đủ dữ kiện seed -> tạo (blend prior khi
          played<5). Thiếu dữ kiện -> None, không tạo hàng.
        - Đã có, cùng mùa -> giữ elo động, chỉ nâng season_played/
          tên hiển thị; prior bổ sung một lần nếu chưa có, played<5
          và chưa trận FINISHED nào cập nhật (matches=0).
        - Đã có, mùa mới hơn -> rollover: prior = last10 mùa trước
          nếu cấp, ngược lại elo cũ regress 25% về 1500; seed lại từ
          BXH/phong độ mùa mới + blend prior theo played mùa mới.
        """
        team_name = str(team or "").strip()
        team_key = norm_key(team_name)
        if not team_key:
            return None
        if not classify_competition(
                league, league_name)["elo_xg_eligible"]:
            # Cúp/giao hữu/ngoài nhóm: không seed rating riêng, trận
            # cúp mượn rating giải chính qua get_for_match.
            return None
        league_key = norm_key(league)
        season_label = parse_season_label(season) or parse_season_label(
            (standing or {}).get("group")
            if isinstance(standing, dict) else None)
        bxh = seed_elo_from_standing(standing, league_avg_ppg)
        phong_do = seed_elo_from_form(form, last_ten)
        if bxh and phong_do:
            seed, played = 0.7 * bxh[0] + 0.3 * phong_do[0], bxh[1]
            source = "standings+form"
        elif bxh:
            seed, played, source = bxh[0], bxh[1], "standings"
        elif phong_do:
            # Không BXH: played mùa chưa rõ; dùng n phong độ làm mẫu
            # gần đúng cho prior blending, ghi rõ nguồn.
            seed, played, source = phong_do[0], phong_do[1], "form"
        else:
            seed, played, source = None, None, None

        existing = self.get(league, team_name)
        now = _now()
        if existing is None:
            if seed is None:
                return None
            elo, weight = blend_prior(seed, played, prior)
            row = {
                "league_key": league_key,
                "league": str(league) if league else None,
                "team_key": team_key, "team": team_name,
                "elo": round(elo, 2), "matches": 0,
                "season": season_label, "season_played": played,
                "prior_elo": (round(float(prior["elo"]), 2)
                              if weight and prior else None),
                "prior_n": (prior.get("n") if weight and prior
                            else None),
                "prior_season": (prior.get("season")
                                 if weight and prior else None),
                "prior_weight": round(weight, 3) if weight else None,
                "seed_source": source + ("+prior-last10" if weight
                                         else ""),
                "seeded_as_of": as_of, "last_match_key": None,
                "last_played_at": None,
                "created_at": now, "updated_at": now,
            }
            self._upsert_local(row)
            self._mirror_rating(row)
            return row

        old_season = existing.get("season")
        rollover = bool(season_label and old_season
                        and season_label > old_season)
        if rollover and seed is not None:
            if not prior or prior.get("elo") is None:
                prior = {
                    "elo": ELO_PRIOR + 0.75 * (float(existing["elo"])
                                               - ELO_PRIOR),
                    "n": None, "season": old_season,
                    "source": "elo-cu-regress-25pct",
                }
            elo, weight = blend_prior(seed, played, prior)
            row = dict(existing)
            row.update({
                "team": team_name, "elo": round(elo, 2),
                "season": season_label, "season_played": played,
                "prior_elo": round(float(prior["elo"]), 2)
                if weight else None,
                "prior_n": prior.get("n") if weight else None,
                "prior_season": prior.get("season") if weight else None,
                "prior_weight": round(weight, 3) if weight else None,
                "seed_source": source + "+rollover-prior"
                if weight else source + "+rollover",
                "seeded_as_of": as_of or now, "updated_at": now,
            })
            self._upsert_local(row)
            self._mirror_rating(row)
            return row

        # Cùng mùa / chưa rõ mùa: không reseed. Bổ sung prior một lần
        # duy nhất khi rating mới seed thiếu prior mà slate sau có
        # last10 mùa trước, mùa vẫn <5 trận và chưa cập nhật động.
        row = dict(existing)
        changed = False
        if played is not None and (row.get("season_played") is None
                                   or played > row["season_played"]):
            row["season_played"] = played
            changed = True
        if season_label and not row.get("season"):
            row["season"] = season_label
            changed = True
        if prior and prior.get("elo") is not None \
                and row.get("prior_elo") is None \
                and int(row.get("matches") or 0) == 0 \
                and played is not None and played < PRIOR_MAX_PLAYED:
            elo, weight = blend_prior(float(row["elo"]), played, prior)
            if weight:
                row["elo"] = round(elo, 2)
                row["prior_elo"] = round(float(prior["elo"]), 2)
                row["prior_n"] = prior.get("n")
                row["prior_season"] = prior.get("season")
                row["prior_weight"] = round(weight, 3)
                row["seed_source"] = (row.get("seed_source") or "") \
                    + "+prior-last10"
                changed = True
        if row.get("team") != team_name:
            row["team"] = team_name
            changed = True
        if changed:
            row["updated_at"] = now
            self._upsert_local(row)
            self._mirror_rating(row)
        return row

    def seed_league(self, league: Any, standings_full: Any,
                    form_by_team: Optional[Dict[str, Any]] = None,
                    last_ten_by_team: Optional[Dict[str, Any]] = None,
                    season: Any = None, as_of: Optional[str] = None,
                    prior_by_team: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Dict[str, Any]]:
        """Seed toàn bộ BXH một giải (đối thủ tương lai có base sẵn).

        Phong độ/prior chỉ đội nào cấp mới trộn; đội còn lại seed BXH
        thuần. Trả {team_key: rating} các đội seed/đọc được.
        """
        if not classify_competition(league)["elo_xg_eligible"]:
            return {}
        rows = [r for r in standings_full or []
                if isinstance(r, dict)
                and (r.get("name") or r.get("team"))]
        total_points = total_played = 0.0
        for r in rows:
            played = _num(r, "played", "matches")
            points = _num(r, "points", "pts")
            if played and points is not None:
                total_played += played
                total_points += points
        avg_ppg = total_points / total_played if total_played else None
        form_by_team = form_by_team or {}
        last_ten_by_team = last_ten_by_team or {}
        prior_by_team = prior_by_team or {}
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            name = r.get("name") or r.get("team")
            key = norm_key(name)
            rating = self.ensure_team(
                league, name, standing=r,
                form=form_by_team.get(name) or form_by_team.get(key),
                last_ten=last_ten_by_team.get(name)
                or last_ten_by_team.get(key),
                league_avg_ppg=avg_ppg, season=season, as_of=as_of,
                prior=prior_by_team.get(name)
                or prior_by_team.get(key))
            if rating:
                out[key] = rating
        return out

    def _upsert_local(self, row: Dict[str, Any]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO team_ratings (%s) VALUES "
                    "(%s)" % (", ".join(RATING_COLUMNS),
                              ", ".join("?" * len(RATING_COLUMNS))),
                    [row.get(c) for c in RATING_COLUMNS])
                conn.commit()
            finally:
                self._release(conn)

    # ------------------------------------------------- Cập nhật FINISHED
    def apply_finished(self, match: Dict[str, Any]) -> Dict[str, Any]:
        """Cập nhật Elo từ 1 trận đã kết thúc, idempotent theo match_key.

        ``match`` là dòng chuẩn hóa của DataBooster (match_key, league,
        home, away, home_goals, away_goals, played_at, season?).
        Trả {applied, delta, home_elo, away_elo, note}: applied=False
        khi trận đã áp trước đó hoặc đá trước mốc seed (đã trong BXH).
        Đội chưa có rating seed 1500 ghi rõ nguồn. Rollover mùa theo
        nhãn mùa của trận nếu mới hơn mùa rating đang giữ.
        """
        match_key = str(match.get("match_key") or "")
        home, away = match.get("home"), match.get("away")
        if not match_key or not home or not away:
            raise ValueError("apply_finished thiếu match_key/đội: %r"
                             % (match,))
        league = match.get("league")
        league_key = norm_key(league)
        home_key, away_key = norm_key(home), norm_key(away)
        played_at = match.get("played_at")
        season_label = parse_season_label(match.get("season"))
        now = _now()

        with self._lock:
            conn = self._connect()
            try:
                done = conn.execute(
                    "SELECT * FROM team_rating_applied WHERE "
                    "match_key=?", (match_key,)).fetchone()
                if done is not None:
                    self._reconcile_locked(conn)
                    conn.commit()
                    return {"applied": False,
                            "delta": float(done["delta"] or 0.0),
                            "home_elo": done["home_elo_after"],
                            "away_elo": done["away_elo_after"],
                            "note": "da-ap-truoc-do (idempotent)"}
                comp = classify_competition(
                    league, match.get("league_name"))
                if not comp["elo_xg_eligible"]:
                    # Cúp/giao hữu/ngoài nhóm/không nhận diện: ghi sổ
                    # applied delta=0 để idempotent + audit, rating
                    # giải chính không bị đè. elo_after = rating giải
                    # chính hiện hành nếu có (chỉ để trace).
                    h_row = self._get_for_match_locked(conn, home_key)
                    a_row = self._get_for_match_locked(conn, away_key)
                    applied_row = {
                        "match_key": match_key,
                        "league_key": league_key,
                        "home_key": home_key, "away_key": away_key,
                        "delta": 0.0,
                        "home_elo_after": h_row["elo"] if h_row else None,
                        "away_elo_after": a_row["elo"] if a_row else None,
                        "home_matches_after": h_row["matches"]
                        if h_row else None,
                        "away_matches_after": a_row["matches"]
                        if a_row else None,
                        "played_at": played_at,
                        "note": "loc-da-giai: %s (%s) khong cap nhat Elo"
                                % (comp["kind"], comp["label"]),
                        "applied_at": now,
                    }
                    conn.execute(
                        "INSERT INTO team_rating_applied (%s) VALUES "
                        "(%s)" % (", ".join(APPLIED_COLUMNS),
                                  ", ".join("?" * len(APPLIED_COLUMNS))),
                        [applied_row.get(c) for c in APPLIED_COLUMNS])
                    conn.commit()
                    self._mirror_applied(applied_row)
                    return {"applied": False, "delta": 0.0,
                            "home_elo": applied_row["home_elo_after"],
                            "away_elo": applied_row["away_elo_after"],
                            "note": applied_row["note"],
                            "competition": comp}
                ratings = {}
                for side, name, key in (("home", home, home_key),
                                        ("away", away, away_key)):
                    row = conn.execute(
                        "SELECT * FROM team_ratings WHERE "
                        "league_key=? AND team_key=?",
                        (league_key, key)).fetchone()
                    if row is None:
                        row = {
                            "league_key": league_key,
                            "league": str(league) if league else None,
                            "team_key": key, "team": str(name),
                            "elo": ELO_PRIOR, "matches": 0,
                            "season": season_label, "season_played": 0,
                            "prior_elo": None, "prior_n": None,
                            "prior_season": None, "prior_weight": None,
                            "seed_source": "finished-default-1500",
                            "seeded_as_of": None,
                            "last_match_key": None,
                            "last_played_at": None,
                            "created_at": now, "updated_at": now,
                        }
                    else:
                        row = dict(row)
                    # Rollover ngay tại trận đầu mùa mới khi chưa có
                    # slate seed lại: prior = elo cũ regress, blend
                    # với 1500 theo season_played=0 (trọng số 0.5).
                    if season_label and row.get("season") \
                            and season_label > row["season"]:
                        prior = {
                            "elo": ELO_PRIOR + 0.75
                            * (float(row["elo"]) - ELO_PRIOR),
                            "n": None, "season": row["season"]}
                        elo, weight = blend_prior(ELO_PRIOR, 0, prior)
                        row.update({
                            "elo": round(elo, 2), "season": season_label,
                            "season_played": 0,
                            "prior_elo": round(prior["elo"], 2),
                            "prior_n": None,
                            "prior_season": prior["season"],
                            "prior_weight": round(weight, 3),
                            "seed_source": (row.get("seed_source")
                                            or "") + "+rollover-prior",
                            "seeded_as_of": None,
                        })
                    elif season_label and not row.get("season"):
                        row["season"] = season_label
                    ratings[side] = row

                # seeded_as_of = kickoff trận sắp đá lúc seed: trận
                # đá TRƯỚC mốc đó đã trong BXH; trận đúng mốc là
                # chính trận đó, áp delta bình thường.
                pre_seed = bool(played_at) and any(
                    ratings[s].get("seeded_as_of")
                    and str(played_at) < str(
                        ratings[s]["seeded_as_of"])
                    for s in ("home", "away"))
                if pre_seed:
                    delta, note = 0.0, \
                        "da-truoc-moc-seed (da trong BXH/phong do seed)"
                else:
                    delta = elo_delta(
                        float(ratings["home"]["elo"]),
                        float(ratings["away"]["elo"]),
                        float(match["home_goals"]),
                        float(match["away_goals"]))
                    note = "finished"
                    ratings["home"]["elo"] = round(
                        _clamp(float(ratings["home"]["elo"]) + delta,
                               ELO_MIN, ELO_MAX), 2)
                    ratings["away"]["elo"] = round(
                        _clamp(float(ratings["away"]["elo"]) - delta,
                               ELO_MIN, ELO_MAX), 2)
                    for side in ("home", "away"):
                        ratings[side]["matches"] = \
                            int(ratings[side].get("matches") or 0) + 1
                        if ratings[side].get("season_played") \
                                is not None:
                            ratings[side]["season_played"] = \
                                int(ratings[side]["season_played"]) + 1
                        ratings[side]["last_match_key"] = match_key
                        ratings[side]["last_played_at"] = played_at
                for side in ("home", "away"):
                    ratings[side]["updated_at"] = now
                    conn.execute(
                        "INSERT OR REPLACE INTO team_ratings (%s) "
                        "VALUES (%s)" % (
                            ", ".join(RATING_COLUMNS),
                            ", ".join("?" * len(RATING_COLUMNS))),
                        [ratings[side].get(c) for c in RATING_COLUMNS])
                applied_row = {
                    "match_key": match_key, "league_key": league_key,
                    "home_key": home_key, "away_key": away_key,
                    "delta": round(delta, 3),
                    "home_elo_after": ratings["home"]["elo"],
                    "away_elo_after": ratings["away"]["elo"],
                    "home_matches_after": ratings["home"]["matches"],
                    "away_matches_after": ratings["away"]["matches"],
                    "played_at": played_at, "note": note,
                    "applied_at": now,
                }
                conn.execute(
                    "INSERT INTO team_rating_applied (%s) VALUES (%s)"
                    % (", ".join(APPLIED_COLUMNS),
                       ", ".join("?" * len(APPLIED_COLUMNS))),
                    [applied_row.get(c) for c in APPLIED_COLUMNS])
                conn.commit()
            finally:
                self._release(conn)

        # Mirror applied trước ratings (khôi phục được nếu crash giữa
        # chừng, xem _reconcile_locked); lỗi mirror không chặn local,
        # lần process lại cùng trận sẽ mirror tiếp qua nhánh duplicate
        # của DataBooster -> apply_finished ở trên... lưu ý nhánh
        # duplicate không mirror lại ở đây nên mirror bổ sung dưới:
        self._mirror_applied(applied_row)
        self._mirror_rating(ratings["home"])
        self._mirror_rating(ratings["away"])
        return {"applied": not pre_seed, "delta": round(delta, 3),
                "home_elo": ratings["home"]["elo"],
                "away_elo": ratings["away"]["elo"], "note": note}

    def mirror_match(self, match_key: str) -> bool:
        """Mirror lại applied + 2 rating của 1 trận (lần ghi trước hụt
        mirror). False khi trận chưa áp/chưa cấu hình Supabase."""
        if not self.supabase:
            return False
        with self._lock:
            conn = self._connect()
            try:
                done = conn.execute(
                    "SELECT * FROM team_rating_applied WHERE "
                    "match_key=?", (match_key,)).fetchone()
                if done is None:
                    return False
                done = dict(done)
                rows = []
                for key in (done["home_key"], done["away_key"]):
                    row = conn.execute(
                        "SELECT * FROM team_ratings WHERE "
                        "league_key=? AND team_key=?",
                        (done["league_key"], key)).fetchone()
                    if row is not None:
                        rows.append(dict(row))
            finally:
                self._release(conn)
        ok = self._mirror_applied(done)
        for row in rows:
            ok = self._mirror_rating(row) and ok
        return ok


__all__ = [
    "TeamRatingStore", "elo_delta", "parse_season_label",
    "season_start_year", "seed_elo_from_standing",
    "seed_elo_from_form", "blend_prior", "norm_key",
    "TEAM_RATINGS_SQL", "TEAM_RATING_APPLIED_SQL",
    "RATING_COLUMNS", "APPLIED_COLUMNS",
    "ELO_PRIOR", "ELO_K", "ELO_HOME_ADV",
]
