# muse-prediction-engine (Backend Python)

Kiến trúc Sếp chốt 22:40–22:45 01/01/2027.

```
config/settings.yaml   trọng số Confidence Score, min_score, kích hoạt
config/markets.yaml    7 nhóm 1X2/HDC/OU/BTTS/Corner/Card/DC x H1/FT/H2
src/collectors/        pre_match (lịch/Elo/xG/trọng tài/thời tiết),
                       lineup (XI/chấn thương), live_odds (live/H1/kèo),
                       derived (Elo động team_ratings khi cấp store,
                       fallback Elo tự tính last10, H2H decay, Lineup
                       Shock featured vắng, xi risk/boost, league avg
                       standings, odds-history opening/previous,
                       merge referee/weather mất giữa lượt)
src/engines/           goals Dixon-Coles, corners Bivariate Poisson
                       (bản Sếp 22:58 01/01/2027, LightGBM hook tùy chọn),
                       cards Poisson + LightGBM hybrid — 3 Engine độc lập
models/                {goals,corners,cards}_lgb_{home,away}.txt (6 file)
                       + {goals,corners,cards}_lgb_schema.json (3 file),
                       đã train thật; schema features khớp 100% (cả thứ
                       tự) với *_LGB_FEATURES trong từng engine và
                       feature_name trong file model (kiểm 23:12
                       01/01/2027, test_lgb_models xanh, hybrid chạy
                       thật khi season_n>=5); thiếu model/thư viện/mẫu
                       thì engine chạy statistical và ghi rõ trong notes
tools/train_cards_lgb.py
                       train LightGBM thẻ (Poisson nhà/khách) trên JSONL
                       lịch sử thật, validation theo thời gian, chỉ lưu
                       khi hybrid thắng baseline statistical
requirements.txt       lightgbm>=4.5,<5
src/core/devig.py      khử biên + Calibration alpha theo pha + shadow/Brier/ECE
src/core/confidence_scorer.py
                       CHỈ chấm điểm: BetCandidate, devig_odds,
                       calculate_confidence_score (không chọn kèo)
src/core/ranker.py     CHỌN kèo duy nhất: rank_candidates Top 1-2
                       (odd>=1.8 điểm cộng ưu tiên, không chặn cứng),
                       xếp hạng ~50 kèo, Conflict Filter, đa dạng
                       thị trường/logic/Engine; select_top_picks chỉ là
                       wrapper tương thích, pipeline không gọi
src/core/state_manager.py  EARLY -> LINEUP_CONFIRMED -> IN_PLAY -> HALF_TIME,
                       Stale-While-Revalidate giữ kèo khi khóa odds
src/service.py         PredictionService khung slate/sổ/advance/rank
                       (logic, không routing; gộp từ api/routes.py cũ)
src/adapter.py         MARKET_MAP + normalize_selection/alias đội
                       (Man Utd/Wolves/Nottm Forest/PSG...), đọc ctx
                       dataclass/dict/lồng nhau; chuẩn hóa raw payload
src/pipeline.py        collectors -> engines -> calibration -> ranker;
                       MusePredictionPipeline (bản Sếp 23:01 01/01/2027):
                       3 engine -> calibration alpha -> Top 1-2, SWR giữ
                       kèo khi odds khóa, min_switch_delta=4.5 chống nhảy
                       kèo, tự dọn kèo H1 phút 43+/HT
src/storage.py         PredictionStorage (bản Sếp 23:04 01/01/2027):
                       SQLite bền vững qua restart (match_predictions +
                       pick_history) + Redis cache tùy chọn phía trước;
                       Redis lỗi/thiếu thư viện rơi về SQLite. Pipeline
                       bật bằng storage_path="data/muse_predictions.db"
                       (+ redis_url) hoặc env MUSE_PREDICTIONS_DB/REDIS_URL;
                       không bật thì chỉ RAM, không ghi file lậu
src/api.py             FastAPI routing DUY NHẤT (package src/api/
                       routes.py + stdlib handler đã xóa 23:12
                       01/01/2027; uvicorn src.api:app):
                       POST /api/predictions/evaluate,
                       GET /api/predictions/{match_id},
                       GET /api/stats/winrate (tỷ lệ ăn thực tế từ
                       pick_history theo 🟢 TÍN CAO/🟡 CÂN NHẮC/
                       ⚪ THAM KHẢO; kèo chưa chấm win_rate=null),
                       POST /api/stats/settle (worker/sổ chấm ghi
                       WIN/HALF_WIN/PUSH/HALF_LOSE/LOSE/VOID sau trận)
src/worker.py          Worker DUY NHẤT (worker.py gốc đã gộp + xóa
                       23:12 01/01/2027): fixtures mode quét lịch
                       (--fixtures file / --fixtures-url JSON của crawler)
                       mỗi 60s, gọi POST /api/predictions/evaluate đúng
                       T-6h EARLY / T-40m LINEUP_CONFIRMED (chờ XI thật
                       tới T-10m) / HT (status HT, thiếu status ước lượng
                       kickoff+50m ghi estimated); bắn bù trước bóng lăn,
                       không hồi tố sau kickoff; state file chống bắn
                       trùng qua restart, POST lỗi thử lại vòng sau;
                       --once/--dry-run để kiểm; snapshot mode
                       --snapshot snapshot.json rank candidate có sẵn
                       qua PredictionService + shadow log. Chạy:
                       python3 -m src.worker --fixtures data/fixtures.json
```

Confidence Score 0–100:
`Score = clamp(S_prob + S_edge + S_market + S_context - P_risk, 0, 100)`
S_prob≤45, S_edge≤25, S_market≤15, S_context≤15, P_risk≤25.
S_market = phần biến động tối đa 12 + điểm cộng ưu tiên 3 khi odd≥1.8
(cap 15); odd<1.8 chỉ không nhận điểm cộng này, không bị loại.
Nhãn: 75–100 TÍN CAO (P_cal≥65%, Edge≥4%, đã có XI/HT rõ nét),
60–74 CÂN NHẮC (P_cal≥58%, không phạt rủi ro nặng), <60 THAM KHẢO.
Score ≠ xác suất thắng; tỷ lệ ăn W ghi riêng.

Luật: nội suy mọi thông số, không max-edge. UI hiện Top 1–2 kèo không
xung đột; mỗi trận mỗi pha chỉ pick chính rank 1 vào sổ/mẫu số, pick
phụ rank 2 không tính mẫu số. Odd≥1.8 là điểm cộng ưu tiên trong
S_market, không chặn cứng. Utility đạt ngưỡng nhận +0.003; dưới
ngưỡng trừ mềm bậc hai 1.2×(khoảng thiếu)² (1.75 trừ 0.003, 1.65
trừ 0.027, 1.45 trừ 0.147, cap 0.45) để cửa ngon 1.65–1.75 vẫn
thắng khi xác suất hơn rõ, nhưng odd 1.02–1.30 không nuốt bảng chỉ
vì W cao. Chỉ lọc
`min_odd` khi người dùng chủ động bật filter riêng
(`min_odd_filter_enabled=true` hoặc truyền `min_odd`). Mỗi pick ghi vì
sao + tỷ lệ ăn + phản biện; thiếu dữ kiện ghi rõ, không bịa.

LightGBM 3 engine (lane A 01/01/2027): dataset thật 12.212 trận
(football-data.co.uk, 6 giải E0/E1/D1/I1/SP1/F1 × 6 mùa 2020/21–2025/26,
chỉ dùng riêng phi thương mại — xem data/README.md) tại
`data/match_history.jsonl`, dựng bằng `tools/build_dataset_football_data.py`.
Train bằng `PYTHONPATH=.deps python3 tools/train_lgb.py --engine all`
(validation theo thời gian: train ≤2023/24, valid 2024/25 chọn blend,
test holdout 2025/26; chỉ lưu khi hybrid thắng valid và không thua rõ
test). Cả 3 engine đạt và đã lưu model `models/{goals,corners,cards}_lgb_
{home,away}.txt` + schema kèm metrics; inference tự chạy hybrid khi
season_n≥5 hai đội, thiếu model/thư viện/mẫu thì statistical và ghi rõ
model_mode. `tools/train_cards_lgb.py` cũ vẫn dùng được cho JSONL thẻ
riêng nhưng train_lgb.py là đường chuẩn.

Lane D sửa P0 audit (01/01/2027): calibration một định nghĩa duy nhất
logit(p_cal)=alpha*logit(p_raw)+(1-alpha)*logit(p_market), alpha
EARLY 0.40/LINEUP 0.45/IN_PLAY 0.50/HT 0.55 (bằng chứng mu valid+test
lane A; chưa có ROI backtest vì dataset không có odds — shadow
Brier/ECE phải xác nhận trước khi tăng alpha). Chọn kèo theo utility
có selection shrinkage 0.75 chống winner's curse, không max-edge/
max-score; Top 1-2 không mâu thuẫn. W=p_win+0.5*p_push tách rõ
p_win/p_push/p_lose, Score khác W khác tỷ lệ thắng thuần; thang
S_prob=45*clamp((p_cal-0.40)/0.35), S_edge=25*clamp(edge/0.10).
HT/IN_PLAY thiếu live thật thì fail-closed (không bịa HT 0-0, lọc H1
khi HT/phút>=43, giữ kèo cũ SWR). Candidate universe hụt so với
target 50 thì cảnh báo trong output (snapshot hiện 28/trận, HT H2
17-19/trận), không bịa alt-line.

Chạy test: `python3 -m unittest discover -s tests`

Supabase bền + LightGBM runtime (02/01/2027): SQLite trên Railway
ephemeral nên khi có env `SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY`
(env root museflix-backend sẵn có), storage hydrate từ
`muse_predictions` (SWR payload + pick_history) và
`muse_finished_ledger` (ledger finished + cột chuẩn hóa trọng
tài/H2H của DataBooster) lúc khởi động, mirror mỗi lần ghi/chấm/
finished; Supabase lỗi/chưa chạy migration
`supabase-migrations/017_muse_predictions_finished_ledger.sql` thì
SQLite gánh tiếp và `/health` báo `storage.supabase_status/error`
nguyên văn. `/health` cũng trả `lightgbm.installed/version/
import_error` nguyên văn (thiếu libgomp1 -> OSError libgomp.so.1)
+ `degraded[]`; root repo có `nixpacks.toml` aptPkgs libgomp1 để
LightGBM nạp được trên Railway. Payload sai shape/type -> 422
`validation_error`/`invalid_payload` kèm nguyên nhân, không 500 trơn.

Elo động team_ratings (02/01/2027, migration 018): `src/team_ratings.py`
giữ rating bền theo (giải, đội) trong SQLite `team_ratings` + sổ
`team_rating_applied`, mirror Supabase `muse_team_ratings` +
`muse_team_rating_applied` (`supabase-migrations/018_muse_team_ratings.sql`,
Sếp chạy SQL Editor như 017; chưa chạy thì SQLite gánh + /health báo
lỗi nguyên văn). Seed từ BXH thật (điểm/trận + hiệu số/trận, co về
1500 theo played) trộn phong độ form/lastTen; mùa mới đá <5 trận
blend prior từ tối đa 10 trận cuối mùa trước (trọng số (5-played)/10);
sang mùa mới rating cũ regress 25% về 1500 làm prior nếu thiếu last10
mùa trước. Mỗi trận FINISHED qua DataBooster cộng delta đúng một lần
(K=20, sân nhà +60 trong kỳ vọng, hệ số chênh bàn; sổ applied theo
match_key, trận đá trước mốc seed BXH bỏ qua chống đếm trùng).
Dùng: `enrich_slate(ctxs, rating_store=TeamRatingStore(db_path))` /
`predict_snapshot(..., rating_store=...)` / `predict_context(...,
rating_store=...)`; không cấp store thì giữ nguyên Elo last10 cũ,
nhãn nguồn phân biệt `elo-dong-team-ratings` vs `elo-tu-tinh-last10`.
Hệ số seed là heuristic khởi tạo, chưa backtest — không phải Elo
chính thức.

Lọc đa giải (Sếp 19:27 02/01/2027, `src/competitions.py`): Elo/xG
(seed/prior/mẫu lastTen-venue-recent/cập nhật FINISHED) chỉ từ
Domestic League + UCL/UEL/UECL; Carabao/FA/Copa/giao hữu không cập
nhật Elo (ghi sổ applied delta=0), không vào mẫu xG (xG teamStats
cần seasonCoverage xác nhận scope giải đủ điều kiện khi trận cúp),
trận cúp dự đoán bằng Elo giải chính. rest_days đếm mọi giải, nghỉ
<=3 ngày fatigue x0.98/0.965/0.95 (3/2/<=1 ngày) vào mu goals.
FA/Carabao/Copa Lượt 1 luôn THAM KHẢO (confidence score cap 59,
tier LOW), chỉ Lượt 2 sau XI chính thức mới nâng tin cậy.
