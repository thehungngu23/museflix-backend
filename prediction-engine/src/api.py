"""FastAPI endpoints for Muse prediction box.

Bản Sếp gửi 23:04 01/01/2027: nối MusePredictionPipeline với
PredictionStorage (SQLite/Redis), 2 API chính:
- POST /api/predictions/evaluate: Worker gọi mỗi khi có dữ liệu mới
  (T-6h, T-40m, Live, HT) để tính toán & lưu DB.
- GET /api/predictions/{match_id}: Frontend Museflix render khung
  "DỰ ĐOÁN CỦA MUSE" từ DB/Redis, không bao giờ trả rỗng khi đã có kèo.

Sửa khi nối hệ (ghi rõ, không đổi lõi Sếp):
- Smart quotes -> quotes Python chuẩn.
- Pipeline được gắn thẳng ``storage=storage``: pipeline tự nạp state cũ
  từ SQLite/Redis khi SWR (không chọc ``pipeline._state_store`` như bản
  gốc) và tự lưu bền vững, pick_history chỉ ghi khi bộ kèo/pha thật sự
  đổi. Bản gốc api tự save_state thêm một lần nữa — với pipeline đã nối
  storage thì như vậy nhân đôi pick_history, nên bỏ save trùng ở đây.
- ``create_app(db_path, redis_url)`` factory để test/deploy tách DB;
  module-level ``app``/``storage``/``pipeline`` giữ như bản Sếp, DB lấy
  từ env MUSE_PREDICTIONS_DB (mặc định data/muse_predictions.db),
  Redis từ env REDIS_URL (mặc định tắt, SQLite gánh).
- GET trận chưa từng evaluate -> 404 rõ ràng, không bịa kèo; đã có kèo
  thì luôn trả Top 1-2 gần nhất kể cả lúc odds khóa (SWR).
- Thêm GET /health để deploy kiểm sống (không đổi 2 API chính).
- GET /api/stats/winrate (Sếp yêu cầu 23:06 01/01/2027): tỷ lệ ăn
  thực tế từ pick_history theo nhãn 🟢 TÍN CAO / 🟡 CÂN NHẮC /
  ⚪ THAM KHẢO. pick_history gốc chưa có cột thắng/thua nên storage
  thêm result/settled_at/profit_units; POST /api/stats/settle là đường
  worker/sổ chấm ghi kết quả thật sau trận, thiếu nó winrate mãi null.

Routing duy nhất (gộp bản thừa 23:12 01/01/2027): package src/api/
(routes.py + stdlib handler) đã xóa, file này là module src.api duy
nhất — ``uvicorn src.api:app`` không còn nạp lười/ưu tiên package.
Logic khung slate/sổ/advance nằm ở src/service.py (PredictionService)
và được expose tại đây: GET /api/predictions (frame),
POST /api/matches, POST /api/predictions/{id}/rank,
POST /api/predictions/{id}/advance, POST /api/slate/rank,
GET /api/predictions/{id}/display.

POST /api/predictions/finished: web/worker báo trận đã kết thúc.
Nhận match_id hoặc web_match_id + field trận (phẳng hoặc lồng trong
match/match_data/fixture), ghi sổ finished đúng một lần (ledger
muse_finished_match_ledger trong cùng SQLite), gọi DataBooster
(src.collectors.data_booster, import lười/defensive: chưa có module
thì vẫn ghi sổ + chấm kèo, booster_status="unavailable" và lần POST
lại sau sẽ thử booster tiếp), và chấm pick_history nếu payload kèm
settlements=[{pick_id, result}] (validate hết trước mọi side-effect,
chấm cả lô nguyên tử qua storage.settle_picks). Không tự chấm mò từ
tỷ số khi thiếu settlements: selection trong pick_history là nhãn
chữ, không có line/market đủ tin để suy thắng-thua.
"""
import importlib
import inspect
import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from src.adapter import build_engine_inputs
from src.pipeline import MusePredictionPipeline
from src.service import PredictionService
from src.storage import (FINISHED_LEDGER_SQL, PredictionStorage,
                         normalize_result)
from src.team_ratings import TeamRatingStore


class EvaluateMatchRequest(BaseModel):
    match_id: str = Field(..., min_length=1, max_length=200,
                          description="ID duy nhất của trận đấu")
    web_match_id: Optional[str] = Field(
        default=None, max_length=200,
        description="ID web Museflix đọc dự đoán; có mặt thì là ID "
                    "chuẩn lưu trữ (thắng match_id nội bộ)")
    match_data: Dict[str, Any] = Field(
        ..., description="Dữ liệu trận đấu, thống kê, thời tiết, live")
    odds_data: Optional[List[Dict[str, Any]]] = Field(
        default=None, max_length=5000,  # odds-lane: ladder moi nha cai/moi moc, tran an toan 48 entry/market o backend
        description="Danh sách kèo hiện tại")


class SettlePickRequest(BaseModel):
    pick_id: int = Field(..., ge=1, le=10**12,
                         description="id dòng pick_history cần chấm")
    result: str = Field(
        ..., min_length=1, max_length=32,
        description="WIN/HALF_WIN/PUSH/HALF_LOSE/LOSE/VOID")
    settled_at: Optional[str] = Field(
        default=None, max_length=64,
        description="ISO datetime lúc chấm; trống = giờ UTC")


class SettleBatchRequest(BaseModel):
    settlements: List[SettlePickRequest] = Field(
        ..., min_length=1, max_length=200,
        description="Danh sách kết quả thật sau trận")


# ---------------------------------------------------------------------
# Health LightGBM + hardening 422
# ---------------------------------------------------------------------
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "models")
_LGB_MODEL_FILES = tuple(
    "%s_lgb_%s.txt" % (engine, side)
    for engine in ("goals", "corners", "cards")
    for side in ("home", "away"))


def lightgbm_status(loader=None) -> Dict[str, Any]:
    """Trạng thái LightGBM thật cho /health.

    Import lỗi (thiếu gói, thiếu libgomp1 -> OSError libgomp.so.1...)
    trả nguyên văn ``import_error`` để phân biệt chưa cài gói với
    thiếu thư viện hệ thống, không nuốt thành 'not installed' chung
    chung. Engine vẫn chạy statistical khi thiếu, health ghi rõ
    degraded thay vì báo ok trơn.
    """
    models = {name: os.path.isfile(os.path.join(_MODELS_DIR, name))
              for name in _LGB_MODEL_FILES}
    try:
        module = loader() if loader else importlib.import_module(
            "lightgbm")
    except Exception as exc:
        return {
            "installed": False,
            "version": None,
            "import_error": "%s: %s" % (type(exc).__name__, exc),
            "models": models,
            "models_present": sum(models.values()),
            "mode": "statistical (LightGBM chưa nạp được)",
        }
    return {
        "installed": True,
        "version": getattr(module, "__version__", None),
        "import_error": None,
        "models": models,
        "models_present": sum(models.values()),
        "mode": "hybrid khi đủ mẫu (season_n>=5), statistical khi thiếu",
    }


def _validation_detail(exc: RequestValidationError) -> List[Dict[str, Any]]:
    detail = []
    for err in exc.errors():
        item = {k: err.get(k) for k in ("type", "loc", "msg", "input")
                if k in err}
        if "ctx" in err:
            item["ctx"] = {k: str(v) for k, v in err["ctx"].items()}
        detail.append(item)
    return detail


async def validation_error_handler(request: Request,
                                   exc: RequestValidationError):
    """422 có cấu trúc dùng chung app engine + root museflix-backend.

    Root main.py include_router không mang theo exception handler của
    app con (kiểm thật 02/01/2027: qua mount vẫn trả detail mặc định
    của FastAPI), nên root phải đăng ký handler này tường minh.
    """
    return JSONResponse(status_code=422, content={
        "ok": False,
        "error": "validation_error",
        "detail": _validation_detail(exc),
    })


def _bad_payload(exc: Exception) -> HTTPException:
    """Payload sai shape/type -> 422 rõ nguyên nhân, không 500 trơn."""
    return HTTPException(status_code=422, detail={
        "error": "invalid_payload",
        "error_type": type(exc).__name__,
        "message": str(exc),
    })


# ---------------------------------------------------------------------
# POST /api/predictions/finished helpers
# ---------------------------------------------------------------------
# DDL ledger dùng chung với storage (hydrate Supabase tạo sẵn bảng).
_FINISHED_LEDGER_SQL = FINISHED_LEDGER_SQL


def _storage_conn(storage: PredictionStorage
                  ) -> Tuple[sqlite3.Connection, bool]:
    """(conn, phải đóng?) — :memory: dùng chung conn của storage."""
    if storage.db_path == ":memory:":
        return storage._connect(), False
    conn = sqlite3.connect(storage.db_path, check_same_thread=False,
                           timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn, True


def _ledger_op(storage: PredictionStorage, fn):
    """Chạy fn(conn) trên ledger; :memory: khóa theo lock của storage
    (chỉ giữ trong lúc thao tác ledger, không lồng settle_picks)."""
    if storage.db_path == ":memory:":
        with storage._lock:
            conn, _ = _storage_conn(storage)
            conn.execute(_FINISHED_LEDGER_SQL)
            result = fn(conn)
            conn.commit()
            return result
    conn, _ = _storage_conn(storage)
    try:
        conn.execute(_FINISHED_LEDGER_SQL)
        result = fn(conn)
        conn.commit()
        return result
    finally:
        conn.close()


def _ledger_insert(storage: PredictionStorage, match_id: str,
                   web_match_id: Optional[str],
                   match: Dict[str, Any]) -> bool:
    """Ghi finished lần đầu; True nếu dòng mới, False nếu đã có."""
    now = datetime.now(timezone.utc).isoformat()

    def op(conn):
        cur = conn.execute(
            "INSERT OR IGNORE INTO muse_finished_match_ledger "
            "(match_id, web_match_id, payload_json, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?)",
            (match_id, web_match_id,
             json.dumps(match, ensure_ascii=False, default=str),
             now, now))
        return cur.rowcount == 1

    inserted = _ledger_op(storage, op)
    storage.mirror_finished(match_id)
    return inserted


def _ledger_get(storage: PredictionStorage,
                match_id: str) -> Optional[Dict[str, Any]]:
    def op(conn):
        row = conn.execute(
            "SELECT * FROM muse_finished_match_ledger "
            "WHERE match_id = ?", (match_id,)).fetchone()
        return dict(row) if row else None

    return _ledger_op(storage, op)


def _ledger_set_booster(storage: PredictionStorage, match_id: str,
                        status: str, done: bool, result: Any) -> None:
    def op(conn):
        conn.execute(
            "UPDATE muse_finished_match_ledger SET booster_status = ?, "
            "booster_done = ?, booster_result_json = ?, "
            "updated_at = ? WHERE match_id = ?",
            (status, 1 if done else 0,
             json.dumps(result, ensure_ascii=False, default=str)
             if result is not None else None,
             datetime.now(timezone.utc).isoformat(), match_id))

    _ledger_op(storage, op)
    storage.mirror_finished(match_id)


def _clean_id(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _normalize_finished(body: Dict[str, Any]):
    """Chuẩn hóa payload finished -> (match_id, web_match_id, match,
    settlements thô, match_id có được cấp tường minh không).

    Field trận nhận phẳng ở top-level hoặc lồng match/match_data/
    fixture (top-level thắng). Alias home/home_team, score "2-1" ->
    home_score/away_score... được bổ sung hai chiều để DataBooster
    đọc kiểu nào cũng có, không ghi đè số đã cấp.
    """
    if not isinstance(body, dict):
        raise ValueError("body phải là object JSON")
    nested: Dict[str, Any] = {}
    for key in ("match_data", "fixture", "match"):
        if isinstance(body.get(key), dict):
            nested.update(body[key])
    match: Dict[str, Any] = dict(nested)
    for key, value in body.items():
        if key not in ("match", "match_data", "fixture", "settlements"):
            match[key] = value

    explicit_match_id = _clean_id(body.get("match_id")) or \
        _clean_id(nested.get("match_id"))
    web_match_id = _clean_id(body.get("web_match_id")) or \
        _clean_id(nested.get("web_match_id"))
    match_id = explicit_match_id or web_match_id or \
        _clean_id(match.get("fixture_id")) or _clean_id(match.get("id"))
    if not match_id:
        raise ValueError(
            "thiếu match_id/web_match_id của trận đã kết thúc")
    match["match_id"] = match_id
    if web_match_id:
        match["web_match_id"] = web_match_id
    if not match.get("status"):
        match["status"] = "FINISHED"

    for a, b in (("home", "home_team"), ("away", "away_team"),
                 ("league", "league_name"),
                 ("home_score", "score_home"),
                 ("away_score", "score_away"),
                 ("ht_home_score", "half_time_home_score"),
                 ("ht_away_score", "half_time_away_score")):
        if match.get(a) is None and match.get(b) is not None:
            match[a] = match[b]
        elif match.get(b) is None and match.get(a) is not None:
            match[b] = match[a]

    def fill_score(score_key, home_key, away_key):
        score = match.get(score_key)
        if match.get(home_key) is None or match.get(away_key) is None:
            if isinstance(score, dict):
                if match.get(home_key) is None:
                    match[home_key] = score.get("home")
                if match.get(away_key) is None:
                    match[away_key] = score.get("away")
            elif isinstance(score, str):
                found = re.match(r"\s*(\d+)\s*[-:]\s*(\d+)\s*$", score)
                if found:
                    if match.get(home_key) is None:
                        match[home_key] = int(found.group(1))
                    if match.get(away_key) is None:
                        match[away_key] = int(found.group(2))
        if not match.get(score_key) and \
                match.get(home_key) is not None and \
                match.get(away_key) is not None:
            match[score_key] = "%s-%s" % (match[home_key],
                                          match[away_key])

    fill_score("score", "home_score", "away_score")
    fill_score("ht_score", "ht_home_score", "ht_away_score")
    return (match_id, web_match_id, match, body.get("settlements"),
            explicit_match_id is not None)


def _prepare_settlements(storage: PredictionStorage, raw: Any,
                         match_id: str, web_match_id: Optional[str],
                         explicit_match_id: bool
                         ) -> List[Dict[str, Any]]:
    """Validate settlements TRƯỚC mọi side-effect (ledger/booster/chấm).

    pick_id lạ -> KeyError, result lạ/không thuộc trận -> ValueError.
    Chỉ kiểm thuộc trận khi match_id được cấp tường minh: caller chỉ
    có web_match_id thì pick_history có thể khóa theo engine match_id
    khác mà caller không biết, nhưng pick_id họ cấp là tường minh.
    Trùng pick_id: dòng cuối thắng.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("settlements phải là danh sách")
    if len(raw) > 200:
        raise ValueError("settlements tối đa 200 dòng/lần")
    by_pick: Dict[int, Dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("mỗi settlement phải là object "
                             "{pick_id, result}")
        try:
            parsed = SettlePickRequest(**item)
        except ValidationError as exc:
            raise ValueError("settlement không hợp lệ: %s" % exc)
        if normalize_result(parsed.result) is None:
            raise ValueError("result không được rỗng")
        by_pick[parsed.pick_id] = parsed.model_dump()
    if not by_pick:
        return []

    def op(conn):
        rows = {}
        for pick_id in by_pick:
            row = conn.execute(
                "SELECT id, match_id FROM pick_history WHERE id = ?",
                (pick_id,)).fetchone()
            if row is None:
                raise KeyError(pick_id)
            rows[pick_id] = dict(row)
        return rows

    # pick_history do PredictionStorage tạo; đọc qua cùng đường ledger
    # để :memory: dùng chung conn/lock.
    rows = _ledger_op(storage, op)
    if explicit_match_id:
        allowed = {match_id, web_match_id} - {None}
        for pick_id, row in rows.items():
            if row["match_id"] not in allowed:
                raise ValueError(
                    "pick_id %s thuộc trận %s, không phải %s"
                    % (pick_id, row["match_id"], match_id))
    return list(by_pick.values())


def _booster_outcome(result: Any) -> Tuple[str, bool]:
    """(booster_status, đã xong chưa) từ dict/bool/None của booster.

    bool False / dict duplicate/already = đã xử lý trước đó (booster
    idempotent), coi như xong; dict ok=False/status=error hoặc
    processed=False kèm error/reason = lỗi, lần POST lại thử tiếp.
    """
    if isinstance(result, bool):
        return ("processed", True) if result else \
            ("already_processed", True)
    if result is None:
        return "processed", True
    if isinstance(result, dict):
        status = str(result.get("status") or "").strip().lower()
        if result.get("ok") is False or status in (
                "error", "failed", "failure"):
            return "error", False
        if result.get("duplicate") or result.get("already_processed") \
                or status in ("duplicate", "already_processed",
                              "already_recorded"):
            return "already_processed", True
        if result.get("processed") is False:
            if result.get("error") or result.get("reason"):
                return "error", False
            return "already_processed", True
        return "processed", True
    return ("processed", True) if result else ("already_processed", True)


def _attempt_booster(storage: PredictionStorage,
                     match: Dict[str, Any]
                     ) -> Tuple[str, bool, Any]:
    """Gọi DataBooster nếu có. Trả (status, done, result).

    Module/class/method chưa có (lane song song chưa xong) ->
    ("unavailable", False, {...}) để endpoint vẫn ghi sổ/chấm kèo và
    lần POST lại thử tiếp. Booster có mặt mà ném lỗi thì để lỗi nổi
    lên cho endpoint trả 502 retryable, không nuốt thành công giả.
    """
    try:
        module = importlib.import_module("src.collectors.data_booster")
    except ImportError as exc:
        if exc.name and "data_booster" not in str(exc.name) \
                and "data_booster" not in str(exc):
            raise
        return "unavailable", False, {
            "available": False, "error": str(exc)}
    booster_cls = getattr(module, "DataBooster", None)
    if booster_cls is None:
        return "unavailable", False, {
            "available": False,
            "error": "src.collectors.data_booster chưa có DataBooster"}
    try:
        params = inspect.signature(booster_cls).parameters
    except (TypeError, ValueError):
        params = {}
    kwargs: Dict[str, Any] = {}
    if "db_path" in params:
        kwargs["db_path"] = storage.db_path
    if "supabase" in params:
        # Cùng client/trạng thái với storage; False = tắt hẳn khi
        # storage không có Supabase, booster không tự đọc env lệch.
        kwargs["supabase"] = storage.supabase or False
    booster = booster_cls(**kwargs)
    process = getattr(booster, "process_finished_match", None)
    if not callable(process):
        return "unavailable", False, {
            "available": False,
            "error": "DataBooster chưa có process_finished_match"}
    result = process(match)
    status, done = _booster_outcome(result)
    try:
        json.dumps(result)
        jsonable = result
    except (TypeError, ValueError):
        jsonable = str(result)
    return status, done, jsonable


def create_app(db_path: Optional[str] = None,
               redis_url: Optional[str] = None,
               supabase: Any = None) -> FastAPI:
    """Dựng FastAPI app + storage + pipeline riêng (test/deploy tách DB).

    ``supabase``: None = tự đọc env SUPABASE_URL +
    SUPABASE_SERVICE_ROLE_KEY; False = tắt lớp bền Supabase;
    object SupabaseStore = dùng object đó (test).
    """
    app = FastAPI(title="Muse Sports Prediction API", version="1.0.0")
    storage_kwargs: Dict[str, Any] = {}
    if supabase is not None:
        storage_kwargs["supabase"] = supabase
    storage = PredictionStorage(
        db_path=db_path or os.environ.get(
            "MUSE_PREDICTIONS_DB", "data/muse_predictions.db"),
        redis_url=redis_url if redis_url is not None
        else os.environ.get("REDIS_URL"),
        **storage_kwargs)

    app.add_exception_handler(RequestValidationError,
                              validation_error_handler)
    # Elo động production: rating_store dùng chung DB + client
    # Supabase với storage (hydrate 018 đã chạy trong storage;
    # store này hydrate=False tránh nạp hai lần, seed/mirror ghi
    # tiếp qua cùng client). :memory: phải chung connection.
    if storage.db_path == ":memory:":
        rating_store = TeamRatingStore(
            storage.db_path, supabase=storage.supabase or False,
            hydrate=False, conn=storage._connect(),
            lock=storage._lock)
    else:
        rating_store = TeamRatingStore(
            storage.db_path, supabase=storage.supabase or False,
            hydrate=False)
    pipeline = MusePredictionPipeline(
        max_picks=2, min_switch_delta=4.5, storage=storage,
        rating_store=rating_store)
    # Gắn lên app.state để test/vận hành soi được đúng instance đang chạy.
    app.state.storage = storage
    app.state.pipeline = pipeline
    app.state.rating_store = rating_store
    service = PredictionService()
    app.state.service = service
    # Tuần tự hóa /finished trong 1 process: hai POST trùng đồng thời
    # không cùng gọi booster/chấm hai lượt (booster vẫn idempotent
    # cho trường hợp nhiều process).
    finished_lock = threading.Lock()
    app.state.finished_lock = finished_lock

    @app.get("/health")
    def health() -> Dict[str, Any]:
        lgb = lightgbm_status()
        degraded = []
        if not lgb["installed"]:
            degraded.append("lightgbm_import_failed")
        if lgb["models_present"] < len(_LGB_MODEL_FILES):
            degraded.append("lightgbm_models_missing")
        if not storage.supabase:
            degraded.append("supabase_disabled_sqlite_ephemeral")
        elif storage.supabase_status != "connected":
            degraded.append("supabase_" + storage.supabase_status)
        return {
            "ok": True,
            "title": "DỰ ĐOÁN CỦA MUSE",
            "degraded": degraded,
            "lightgbm": lgb,
            "storage": {
                "backend": "supabase+sqlite" if storage.supabase
                else "sqlite",
                "supabase_status": storage.supabase_status,
                "supabase_error": storage.supabase_error,
                "supabase_hydrated": storage.supabase_hydrated,
                "redis_status": storage.redis_status,
            },
            "redis_status": storage.redis_status,
            "team_ratings": {
                "supabase_status": rating_store.supabase_status,
                "hydrated": storage.supabase_hydrated.get(
                    "team_ratings"),
                "applied_hydrated": storage.supabase_hydrated.get(
                    "team_rating_applied"),
            },
        }


    # --- Khung slate/sổ (PredictionService, gộp từ routes.py cũ) ---
    @app.get("/api/predictions")
    def predictions_frame(now: Optional[float] = Query(default=None)):
        """Khung DỰ ĐOÁN CỦA MUSE toàn slate (trận trong sổ)."""
        return service.frame(now=now)

    @app.post("/api/matches")
    def register_match(body: Dict[str, Any]):
        try:
            status, payload = service.register(body)
        except (ValueError, TypeError, KeyError, AttributeError,
                IndexError) as exc:
            raise _bad_payload(exc)
        return JSONResponse(status_code=status, content=payload)

    @app.post("/api/predictions/{match_id}/rank")
    def rank_match(match_id: str, body: Dict[str, Any]):
        try:
            status, payload = service.rank_match(match_id, body)
        except (ValueError, TypeError, KeyError, AttributeError,
                IndexError) as exc:
            raise _bad_payload(exc)
        return JSONResponse(status_code=status, content=payload)

    @app.post("/api/predictions/{match_id}/advance")
    def advance_match(match_id: str, body: Dict[str, Any]):
        try:
            status, payload = service.advance_match(match_id, body)
        except (ValueError, TypeError, KeyError, AttributeError,
                IndexError) as exc:
            raise _bad_payload(exc)
        return JSONResponse(status_code=status, content=payload)

    @app.get("/api/predictions/{match_id}/display")
    def match_display(match_id: str,
                      now: Optional[float] = Query(default=None)):
        status, payload = service.match_display(match_id, now=now)
        return JSONResponse(status_code=status, content=payload)

    @app.post("/api/slate/rank")
    def rank_slate(body: Dict[str, Any]):
        try:
            status, payload = service.rank_slate(body)
        except (ValueError, TypeError, KeyError, AttributeError,
                IndexError) as exc:
            raise _bad_payload(exc)
        return JSONResponse(status_code=status, content=payload)

    @app.post("/api/predictions/finished")
    def finished_match(body: Dict[str, Any]):
        """Báo trận kết thúc: ghi sổ 1 lần + DataBooster + chấm kèo.

        Body: {match_id|web_match_id, ...field trận} hoặc lồng
        {match|match_data|fixture: {...}}, kèm tùy chọn
        settlements=[{pick_id, result, settled_at?}]. POST lại cùng
        trận trả status="already_recorded", không gọi lại booster đã
        xong; booster chưa có/lỗi lần trước thì lần POST lại thử tiếp
        (settlements cấp lại chấm đè cùng kết quả, idempotent).
        Settlements sai -> 404/422 và không ghi sổ/không gọi booster.
        Booster có mặt mà lỗi -> 502 retryable, sổ + kèo đã chấm giữ
        nguyên để caller POST lại hoàn tất phần booster.
        """
        with finished_lock:
            try:
                (match_id, web_match_id, match, raw_settlements,
                 explicit_match_id) = _normalize_finished(body)
                settlements = _prepare_settlements(
                    storage, raw_settlements, match_id, web_match_id,
                    explicit_match_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404,
                    detail="Không có pick_history id=%s."
                           % (exc.args[0],))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc))

            inserted = _ledger_insert(storage, match_id, web_match_id,
                                      match)
            existing = None if inserted else _ledger_get(
                storage, match_id)

            settled: List[Dict[str, Any]] = []
            if settlements:
                try:
                    settled = storage.settle_picks(settlements)
                except KeyError as exc:
                    raise HTTPException(
                        status_code=404,
                        detail="Không có pick_history id=%s."
                               % (exc.args[0],))
                except ValueError as exc:
                    raise HTTPException(status_code=422,
                                        detail=str(exc))

            booster_called = False
            if existing and existing.get("booster_done"):
                booster_status = existing.get("booster_status") \
                    or "processed"
                booster_done = True
                try:
                    booster_result = json.loads(
                        existing.get("booster_result_json") or "null")
                except ValueError:
                    booster_result = None
            else:
                booster_called = True
                try:
                    booster_status, booster_done, booster_result = \
                        _attempt_booster(storage, match)
                except Exception as exc:
                    _ledger_set_booster(storage, match_id, "error",
                                        False, {"error": str(exc)})
                    return JSONResponse(status_code=502, content={
                        "ok": False, "retryable": True,
                        "status": "recorded" if inserted
                        else "already_recorded",
                        "recorded": inserted,
                        "duplicate": not inserted,
                        "match_id": match_id,
                        "web_match_id": web_match_id,
                        "booster_status": "error",
                        "booster_called": True,
                        "booster_result": {"error": str(exc)},
                        "settled": settled,
                        "settled_count": len(settled),
                    })
                _ledger_set_booster(storage, match_id, booster_status,
                                    booster_done, booster_result)

            pending_ids = set()
            for key in {match_id, web_match_id} - {None}:
                for row in storage.get_pick_history(key, limit=10000):
                    if row.get("result") is None:
                        pending_ids.add(row["id"])

            payload = {
                "ok": booster_status != "error",
                "retryable": not booster_done,
                "status": "recorded" if inserted
                else "already_recorded",
                "recorded": inserted,
                "duplicate": not inserted,
                "match_id": match_id,
                "web_match_id": web_match_id,
                "booster_status": booster_status,
                "booster_called": booster_called,
                "booster_result": booster_result,
                "settled": settled,
                "settled_count": len(settled),
                "settlements_supplied": bool(settlements),
                "auto_settlement": "supplied_settlements" if settlements
                else "not_attempted_no_settlements_supplied",
                "pending_picks": len(pending_ids),
            }
            if booster_status == "error":
                return JSONResponse(status_code=502, content=payload)
            return payload

    @app.post("/api/predictions/evaluate")
    def evaluate_match(req: EvaluateMatchRequest) -> Dict[str, Any]:
        """Worker gọi ở các mốc: Sớm -> Có đội hình -> Live -> HT.

        Pipeline tự nạp cache cũ từ SQLite/Redis trước khi chạy để đảm
        bảo Stale-While-Revalidate và tự lưu DB khi có kèo hợp lệ
        (history chỉ ghi khi kèo đổi, odds khóa không spam DB).
        """
        if not req.match_id.strip():
            raise HTTPException(status_code=422, detail={
                "error": "validation_error",
                "message": "match_id không được toàn khoảng trắng"})
        # ID chuẩn = web_match_id khi nguồn cấp (cấp request hoặc
        # trong match_data): frontend GET theo web_match_id, lưu theo
        # match_id nội bộ là GET trống kèo dù LINEUP đã tính. Khớp
        # luật worker._match_id (web thắng nội bộ).
        web_match_id = _clean_id(req.web_match_id) or _clean_id(
            (req.match_data or {}).get("web_match_id"))
        canonical_id = web_match_id or req.match_id.strip()
        try:
            ctx, normalized_odds, is_suspended = build_engine_inputs(
                req.match_data, req.odds_data,
                rating_store=rating_store)
            result = pipeline.run_match(
                match_id=canonical_id,
                ctx=ctx,
                odds_feed=normalized_odds,
                is_odds_suspended=is_suspended,
                rating_store=rating_store,
            )
            if web_match_id:
                result["web_match_id"] = web_match_id
            return result
        except HTTPException:
            raise
        except (ValueError, TypeError, KeyError, AttributeError,
                IndexError, ZeroDivisionError) as exc:
            # Smoke Railway 02/01 payload sai shape từng trả 500 trơn;
            # dữ kiện vào sai kiểu/shape là lỗi caller -> 422 kèm
            # nguyên nhân nguyên văn để sửa payload, không nuốt lỗi.
            raise _bad_payload(exc)

    @app.get("/api/predictions/{match_id}")
    def get_match_prediction(match_id: str) -> Dict[str, Any]:
        """Frontend hiển thị khung 'DỰ ĐOÁN CỦA MUSE'.

        Luôn trả Top 1-2 kèo gần nhất ngay cả khi nhà cái đang khóa
        bảng kèo live; trận chưa từng evaluate thì 404, không bịa.
        """
        state = storage.get_latest_state(match_id)
        if not state:
            raise HTTPException(
                status_code=404,
                detail="Chưa có dữ liệu dự đoán cho trận đấu này.")
        return state

    @app.get("/api/stats/winrate")
    def winrate_stats(
            phase: Optional[str] = Query(
                default=None,
                description="EARLY/LINEUP_CONFIRMED/IN_PLAY/HALF_TIME"),
            rank: Optional[int] = Query(
                default=None, ge=1,
                description="Chỉ tính hạng kèo này, VD rank=1 kèo chính"),
            market_group: Optional[str] = Query(default=None),
            period: Optional[str] = Query(
                default=None, description="H1 hoặc FT"),
            since: Optional[str] = Query(
                default=None, description="ISO datetime, captured_at từ"),
            until: Optional[str] = Query(
                default=None, description="ISO datetime, captured_at tới"),
            scope: str = Query(
                default="all",
                description="all | latest_per_match_phase_rank | "
                            "latest_per_match_rank"),
    ) -> Dict[str, Any]:
        """Tỷ lệ ăn thực tế theo nhãn từ pick_history đã chấm kết quả.

        Luôn trả đủ 3 nhãn kể cả chưa có kèo; kèo chưa chấm không vào
        mẫu số và win_rate=null thay vì 0% giả.
        """
        try:
            return storage.get_winrate_stats(
                phase=phase, rank=rank, market_group=market_group,
                period=period, since=since, until=until, scope=scope)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.post("/api/stats/settle")
    def settle_picks(req: SettleBatchRequest) -> Dict[str, Any]:
        """Worker/sổ chấm ghi kết quả thật sau trận vào pick_history.

        Chấm lại cùng pick_id ghi đè (sửa chấm sai). pick_id không tồn
        tại -> 404 và không chấm dòng nào trong lô, tránh chấm nửa vời.
        """
        try:
            settled = storage.settle_picks(
                [item.model_dump() for item in req.settlements])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail="Không có pick_history id=%s." % (exc.args[0],))
        return {"settled": settled, "count": len(settled)}

    return app


app = create_app()
storage = app.state.storage
pipeline = app.state.pipeline
