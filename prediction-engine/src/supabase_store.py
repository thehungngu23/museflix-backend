"""Supabase (PostgREST) durable store cho prediction-engine — server-side only.

Bối cảnh 02/01/2027: SQLite trên Railway ephemeral, redeploy là mất
SWR picks/pick_history/finished ledger/DataBooster. Sếp duyệt dùng
Supabase sẵn có (cùng project Museflix, env SUPABASE_URL +
SUPABASE_SERVICE_ROLE_KEY đã có ở root museflix-backend) làm lớp bền:

- ``muse_predictions``: 1 dòng/trận — payload SWR (Top picks) +
  ``pick_history`` jsonb (mọi kèo đã ghi kèm id/chấm kết quả).
- ``muse_finished_ledger``: 1 dòng/trận đã kết thúc — payload finished
  + trạng thái booster + cột chuẩn hóa trọng tài/H2H của DataBooster.
- ``muse_team_ratings`` + ``muse_team_rating_applied`` (migration
  018): Elo động theo (giải, đội) + sổ trận đã áp delta (idempotent,
  giữ elo_after để khôi phục khi mirror hụt).
- ``muse_team_corner_stats`` (migration 020): layers góc cf/ca
  season/home/away/recent10/recent5 theo (giải, đội), persist mỗi lần
  evaluate thấy teamStats.layers enriched/FotMob/365 để live
  teamStats=null vẫn tra được lịch sử góc.

SQLite vẫn là store làm việc (nhanh, test cũ nguyên vẹn): khởi động
hydrate từ Supabase xuống SQLite, ghi SQLite xong mirror lên Supabase.
Supabase lỗi/chưa chạy migration/thiếu env -> rơi về SQLite, trạng
thái + lỗi nguyên văn ở ``status``/``last_error`` (health phơi ra),
tuyệt đối không crash pipeline và không bịa đã lưu bền.

Chỉ dùng stdlib urllib (engine không thêm dependency supabase-py);
service_role key chỉ đọc từ env phía server, không log, không trả ra
API. RLS bật + không policy trong migration: anon/authenticated
không chạm được, chỉ service_role (bỏ qua RLS) đọc/ghi.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

PREDICTIONS_TABLE = "muse_predictions"
FINISHED_TABLE = "muse_finished_ledger"
TEAM_RATINGS_TABLE = "muse_team_ratings"
TEAM_RATING_APPLIED_TABLE = "muse_team_rating_applied"
REFEREE_STATS_TABLE = "referee_stats"
TEAM_CORNERS_TABLE = "muse_team_corner_stats"

# (method, url, headers, body_bytes|None) -> (status, body_bytes)
Transport = Callable[[str, str, Dict[str, str], Optional[bytes]],
                     Tuple[int, bytes]]


class SupabaseError(RuntimeError):
    """Lỗi PostgREST/HTTP, giữ nguyên văn body để health báo đúng."""


def _urllib_transport(timeout: float) -> Transport:
    def call(method, url, headers, body):
        req = urllib.request.Request(url, data=body, method=method,
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
    return call


class SupabaseStore:
    """Client PostgREST tối thiểu cho 2 bảng prediction."""

    def __init__(self, url: str, service_role_key: str,
                 timeout: float = 5.0,
                 transport: Optional[Transport] = None):
        self.url = str(url or "").rstrip("/")
        self._key = str(service_role_key or "")
        self.timeout = timeout
        self._transport = transport or _urllib_transport(timeout)
        self.status = "configured"
        self.last_error: Optional[str] = None

    @classmethod
    def from_env(cls) -> Optional["SupabaseStore"]:
        """SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY (env root sẵn có).

        Thiếu một trong hai -> None (SQLite gánh, health ghi disabled).
        Không nhận anon/publishable key: RLS không policy nên key đó
        không đọc/ghi được, dùng nhầm chỉ tạo cảm giác đã lưu bền.
        """
        url = os.environ.get("SUPABASE_URL", "").strip()
        key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        if not url or not key:
            return None
        return cls(url, key)

    @property
    def configured(self) -> bool:
        return bool(self.url and self._key)

    def _request(self, method: str, table: str,
                 params: Optional[Dict[str, str]] = None,
                 body: Any = None,
                 prefer: Optional[str] = None) -> Any:
        query = urllib.parse.urlencode(params or {})
        url = "%s/rest/v1/%s%s" % (self.url, table,
                                   ("?" + query) if query else "")
        headers = {
            "apikey": self._key,
            "Authorization": "Bearer " + self._key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        raw = (json.dumps(body, ensure_ascii=False).encode("utf-8")
               if body is not None else None)
        try:
            status, payload = self._transport(method, url, headers, raw)
        except Exception as exc:  # DNS/timeout/edge đóng kết nối
            self.status = "error"
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            raise SupabaseError(self.last_error)
        text = payload.decode("utf-8", "replace") if payload else ""
        if status >= 400:
            self.status = "error"
            self.last_error = "HTTP %d %s %s: %s" % (
                status, method, table, text[:500])
            raise SupabaseError(self.last_error)
        self.status = "connected"
        self.last_error = None
        if not text.strip():
            return None
        try:
            return json.loads(text)
        except ValueError:
            return text

    def upsert(self, table: str, row: Dict[str, Any],
               on_conflict: str) -> Any:
        """Upsert 1 dòng; cột không cấp giữ nguyên khi conflict.

        PostgREST ON CONFLICT DO UPDATE chỉ SET cột có mặt trong body,
        nên ledger (payload/status) và booster (cột chuẩn hóa) ghi
        cùng một dòng muse_finished_ledger không xóa phần của nhau.
        """
        return self._request(
            "POST", table, {"on_conflict": on_conflict}, [row],
            prefer="resolution=merge-duplicates,return=minimal")

    def select(self, table: str,
               params: Optional[Dict[str, str]] = None
               ) -> List[Dict[str, Any]]:
        rows = self._request("GET", table, params or {"select": "*"})
        return rows if isinstance(rows, list) else []

    # ---------------------------------------------------- predictions
    def upsert_prediction(self, row: Dict[str, Any]) -> None:
        self.upsert(PREDICTIONS_TABLE, row, "match_id")

    def list_predictions(self, limit: int = 1000
                         ) -> List[Dict[str, Any]]:
        return self.select(PREDICTIONS_TABLE, {
            "select": "*",
            "order": "updated_at.desc",
            "limit": str(int(limit)),
        })

    def get_prediction(self, match_id: str) -> Optional[Dict[str, Any]]:
        """1 dòng muse_predictions theo match_id (SWR đọc xuyên
        instance khi SQLite local miss); không có -> None."""
        rows = self.select(PREDICTIONS_TABLE, {
            "select": "*",
            "match_id": "eq." + str(match_id),
            "limit": "1",
        })
        return rows[0] if rows else None

    # ------------------------------------------------------- finished
    def upsert_finished(self, row: Dict[str, Any]) -> None:
        self.upsert(FINISHED_TABLE, row, "match_key")

    def list_finished(self, limit: int = 5000) -> List[Dict[str, Any]]:
        return self.select(FINISHED_TABLE, {
            "select": "*",
            "order": "created_at.desc",
            "limit": str(int(limit)),
        })

    # ---------------------------------------------------- team ratings
    def upsert_team_rating(self, row: Dict[str, Any]) -> None:
        self.upsert(TEAM_RATINGS_TABLE, row, "league_key,team_key")

    def list_team_ratings(self, limit: int = 5000
                          ) -> List[Dict[str, Any]]:
        return self.select(TEAM_RATINGS_TABLE, {
            "select": "*",
            "order": "updated_at.desc",
            "limit": str(int(limit)),
        })

    def upsert_team_rating_applied(self, row: Dict[str, Any]) -> None:
        self.upsert(TEAM_RATING_APPLIED_TABLE, row, "match_key")

    def list_team_rating_applied(self, limit: int = 10000
                                 ) -> List[Dict[str, Any]]:
        return self.select(TEAM_RATING_APPLIED_TABLE, {
            "select": "*",
            "order": "applied_at.asc",
            "limit": str(int(limit)),
        })

    # ---------------------------------------------------- referee stats
    def get_referee_stats(self, referee_key: str,
                          league_key: Optional[str] = None
                          ) -> Optional[Dict[str, Any]]:
        """1 dòng referee_stats (migration 019) theo khóa tên đã
        chuẩn hóa; bảng chưa chạy migration -> caller bắt lỗi và
        rơi về referees.json/SQLite, không crash evaluate."""
        params = {"select": "*", "referee_key": "eq." + str(referee_key),
                  "limit": "1"}
        if league_key:
            params["league_key"] = "eq." + str(league_key)
        rows = self.select(REFEREE_STATS_TABLE, params)
        return rows[0] if rows else None

    def upsert_referee_stats(self, row: Dict[str, Any]) -> None:
        self.upsert(REFEREE_STATS_TABLE, row, "league_key,referee_key")


    # ---------------------------------------------------- team corners
    def get_team_corners(self, team_key: str,
                         league_key: Optional[str] = None
                         ) -> Optional[Dict[str, Any]]:
        """1 dòng muse_team_corner_stats (migration 020) theo khóa đội
        đã chuẩn hóa; bảng chưa chạy migration -> caller bắt lỗi và
        rơi về seed team_corners.json/SQLite/ledger, không crash."""
        params = {"select": "*", "team_key": "eq." + str(team_key),
                  "limit": "1"}
        if league_key:
            params["league_key"] = "eq." + str(league_key)
        rows = self.select(TEAM_CORNERS_TABLE, params)
        return rows[0] if rows else None

    def upsert_team_corners(self, row: Dict[str, Any]) -> None:
        self.upsert(TEAM_CORNERS_TABLE, row, "league_key,team_key")

    def list_team_corners(self, limit: int = 5000
                          ) -> List[Dict[str, Any]]:
        return self.select(TEAM_CORNERS_TABLE, {
            "select": "*",
            "order": "updated_at.desc",
            "limit": str(int(limit)),
        })
