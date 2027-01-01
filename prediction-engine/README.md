# muse-prediction-engine (Backend Python)

Kiến trúc Sếp chốt 22:40–22:45 01/01/2027.

```
config/settings.yaml   trọng số Confidence Score, min_score, kích hoạt
config/markets.yaml    7 nhóm 1X2/HDC/OU/BTTS/Corner/Card/DC x H1/FT/H2
src/collectors/        pre_match (lịch/Elo/xG/trọng tài/thời tiết),
                       lineup (XI/chấn thương), live_odds (live/H1/kèo),
                       derived (Elo tự tính last10, H2H decay, Lineup
                       Shock featured vắng, xi risk/boost, league avg
                       standings, odds-history opening/previous,
                       merge referee/weather mất giữa lượt)
src/engines/           goals Dixon-Coles, corners Bivariate Poisson
                       (bản Sếp 22:58 01/01/2027, LightGBM hook tùy chọn),
                       cards Poisson + LightGBM hybrid — 3 Engine độc lập
models/                cards_lgb_schema.json (+ cards_lgb_home/away.txt
                       sau khi train); thiếu model thì cards chạy
                       statistical Poisson và ghi rõ trong notes
tools/train_cards_lgb.py
                       train LightGBM thẻ (Poisson nhà/khách) trên JSONL
                       lịch sử thật, validation theo thời gian, chỉ lưu
                       khi hybrid thắng baseline statistical
requirements.txt       lightgbm>=4.5,<5
src/core/devig.py      khử biên + Calibration alpha theo pha + shadow/Brier/ECE
src/core/confidence_scorer.py
                       BetCandidate, devig, Confidence Score, Top 1-2
src/core/ranker.py     xếp hạng ~50 kèo, Conflict Filter, đa dạng
                       thị trường/logic/Engine
src/core/state_manager.py  EARLY -> LINEUP_CONFIRMED -> IN_PLAY -> HALF_TIME,
                       Stale-While-Revalidate giữ kèo khi khóa odds
src/api/routes.py      endpoint khung DỰ ĐOÁN CỦA MUSE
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
src/api.py             FastAPI: POST /api/predictions/evaluate,
                       GET /api/predictions/{match_id},
                       GET /api/stats/winrate (tỷ lệ ăn thực tế từ
                       pick_history theo 🟢 TÍN CAO/🟡 CÂN NHẮC/
                       ⚪ THAM KHẢO; kèo chưa chấm win_rate=null),
                       POST /api/stats/settle (worker/sổ chấm ghi
                       WIN/HALF_WIN/PUSH/HALF_LOSE/LOSE/VOID sau trận)
worker.py              T-6h EARLY, T-40m LINEUP_CONFIRMED, kickoff, HT
                       (lane C, snapshot candidate)
src/worker.py          Worker Sếp yêu cầu 23:06 01/01/2027: quét lịch
                       (--fixtures file / --fixtures-url JSON của crawler)
                       mỗi 60s, gọi POST /api/predictions/evaluate đúng
                       T-6h EARLY / T-40m LINEUP_CONFIRMED (chờ XI thật
                       tới T-10m) / HT (status HT, thiếu status ước lượng
                       kickoff+50m ghi estimated); bắn bù trước bóng lăn,
                       không hồi tố sau kickoff; state file chống bắn
                       trùng qua restart, POST lỗi thử lại vòng sau;
                       --once/--dry-run để kiểm. Chạy:
                       python3 -m src.worker --fixtures data/fixtures.json
```

Confidence Score 0–100:
`Score = clamp(S_prob + S_edge + S_market + S_context - P_risk, 0, 100)`
S_prob≤45, S_edge≤25, S_market≤15, S_context≤15, P_risk≤25.
Nhãn: 75–100 TÍN CAO (P_cal≥65%, Edge≥4%, đã có XI/HT rõ nét),
60–74 CÂN NHẮC (P_cal≥58%, không phạt rủi ro nặng), <60 THAM KHẢO.
Score ≠ xác suất thắng; tỷ lệ ăn W ghi riêng.

Luật: nội suy mọi thông số, không max-edge, mỗi trận mỗi pha đúng 1 kèo
odd≥1.8, vì sao + tỷ lệ ăn + phản biện, thiếu dữ kiện ghi rõ không bịa.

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

Chạy test: `python3 -m unittest discover -s tests`
