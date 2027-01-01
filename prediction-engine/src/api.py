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

Lưu ý import: thư mục ``src/api/`` (routes framework-free lane C) đã tồn
tại nên Python ưu tiên package đó hơn file này; ``src/api/__init__.py``
nạp lười file này khi ai đó ``from src.api import app``. Chạy server từ
gốc muse-prediction-engine: ``uvicorn src.api:app``.
"""
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.adapter import build_engine_inputs
from src.pipeline import MusePredictionPipeline
from src.storage import PredictionStorage


class EvaluateMatchRequest(BaseModel):
    match_id: str = Field(..., min_length=1,
                          description="ID duy nhất của trận đấu")
    match_data: Dict[str, Any] = Field(
        ..., description="Dữ liệu trận đấu, thống kê, thời tiết, live")
    odds_data: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Danh sách kèo hiện tại")


class SettlePickRequest(BaseModel):
    pick_id: int = Field(..., ge=1,
                         description="id dòng pick_history cần chấm")
    result: str = Field(
        ..., min_length=1,
        description="WIN/HALF_WIN/PUSH/HALF_LOSE/LOSE/VOID")
    settled_at: Optional[str] = Field(
        default=None, description="ISO datetime lúc chấm; trống = giờ UTC")


class SettleBatchRequest(BaseModel):
    settlements: List[SettlePickRequest] = Field(
        ..., min_length=1, description="Danh sách kết quả thật sau trận")


def create_app(db_path: Optional[str] = None,
               redis_url: Optional[str] = None) -> FastAPI:
    """Dựng FastAPI app + storage + pipeline riêng (test/deploy tách DB)."""
    app = FastAPI(title="Muse Sports Prediction API", version="1.0.0")
    storage = PredictionStorage(
        db_path=db_path or os.environ.get(
            "MUSE_PREDICTIONS_DB", "data/muse_predictions.db"),
        redis_url=redis_url if redis_url is not None
        else os.environ.get("REDIS_URL"))
    pipeline = MusePredictionPipeline(
        max_picks=2, min_switch_delta=4.5, storage=storage)
    # Gắn lên app.state để test/vận hành soi được đúng instance đang chạy.
    app.state.storage = storage
    app.state.pipeline = pipeline

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "title": "DỰ ĐOÁN CỦA MUSE",
                "redis_status": storage.redis_status}

    @app.post("/api/predictions/evaluate")
    def evaluate_match(req: EvaluateMatchRequest) -> Dict[str, Any]:
        """Worker gọi ở các mốc: Sớm -> Có đội hình -> Live -> HT.

        Pipeline tự nạp cache cũ từ SQLite/Redis trước khi chạy để đảm
        bảo Stale-While-Revalidate và tự lưu DB khi có kèo hợp lệ
        (history chỉ ghi khi kèo đổi, odds khóa không spam DB).
        """
        ctx, normalized_odds, is_suspended = build_engine_inputs(
            req.match_data, req.odds_data)
        return pipeline.run_match(
            match_id=req.match_id,
            ctx=ctx,
            odds_feed=normalized_odds,
            is_odds_suspended=is_suspended,
        )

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
