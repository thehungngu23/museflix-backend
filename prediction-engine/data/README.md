# Dataset lịch sử thật — muse-prediction-engine

- Nguồn: football-data.co.uk free CSV (`mmz4281`), tải nhẹ một lần 36 file
  (6 giải × 6 mùa), cache tại `raw/football-data/`, manifest + sha256 tại
  `manifest.json`. Không tải lại thường xuyên, không phát tán raw CSV.
- Licence (kiểm 01/01/2027, football-data.co.uk/contact.php — Fair data
  usage policy): chỉ cá nhân dùng riêng cho cá cược cá nhân / nghiên cứu
  học thuật, tải tay hoặc tự động nhẹ tối đa 2 lần/tuần, gồm xây công cụ
  riêng phi thương mại. **Không dùng thương mại, không scrape nặng để
  train AI.** Model train từ dữ liệu này không được đưa vào Museflix
  thương mại hoá nếu chưa thay nguồn dữ liệu có licence.
- Giải: E0 Premier League, E1 Championship, D1 Bundesliga, I1 Serie A,
  SP1 La Liga, F1 Ligue 1. Mùa 2020/21–2025/26.
- `match_history.jsonl`: 12.212 trận (từ 14.045 trận đủ chỉ số trong
  nguồn; bỏ trận đầu mùa khi một đội có <5 trận mùa đó). Mỗi dòng:
  ctx trước trận cho goals/corners/cards (rolling season/venue/recent-10
  chỉ từ trận trước, trung bình giải mở rộng, trọng tài mở rộng, H2H
  trước đó) + target thật goals FTHG/FTAG, corners HC/AC, cards điểm
  thẻ HY+2·HR / AY+2·AR (khớp thang cardPoints production).
- Không dùng cột odds làm feature. Nguồn không có xG/possession/PPDA/
  crosses/shots_blocked/Elo cho các giải này và trọng tài chỉ có ở
  E0/E1 (4.854/12.212 dòng có referee ctx) — các feature đó trung tính
  lúc train, model không split trên feature hằng số.
- Dựng lại: `python3 tools/build_dataset_football_data.py --no-download`
  (dùng cache) hoặc bỏ `--no-download` để tải file còn thiếu.
- Train: `PYTHONPATH=.deps python3 tools/train_lgb.py --engine all`
  (validation theo thời gian, xem `train_results.json` + schema trong
  `../models/`).
