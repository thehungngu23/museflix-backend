"""Train LightGBM cho cards engine trên dữ liệu trận lịch sử thật.

Dữ liệu vào: JSONL, mỗi dòng một trận TRƯỚC khi đá (feature không được
chứa kết quả trận đó) + nhãn thẻ thật:

    {"date": "2026-08-15", "ctx": {...ctx của cards_engine...},
     "home_cards": 2, "away_cards": 3}

ctx dùng đúng contract cards_engine (league/home/away layers season/
venue/recent cf/ca/ff/n, ppda, possession, xi_card_risk, referee,
derby, importance, h2h). Feature lấy từ cards_lgb_features() — cùng
một nguồn với inference, không lệch schema.

Train hai model Poisson riêng nhà/khách, chia validation theo thời
gian (20% trận cuối), so Poisson deviance của hybrid
(1-w)*statistical + w*LightGBM với baseline statistical thuần.
Chỉ lưu model khi hybrid thắng baseline trên validation, trừ khi
--force. Không train trên dữ liệu bịa/synthetic cho production.

Chạy:
    pip install -r requirements.txt
    python3 tools/train_cards_lgb.py --data data/cards_history.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from engines.cards_engine import (  # noqa: E402
    CARDS_LGB_FEATURES, _compute_card_mu, cards_lgb_features)

try:
    import lightgbm as lgb
    import numpy as np
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        f"Chua cai lightgbm ({exc}). Chay: pip install -r requirements.txt")

PARAMS = {
    "objective": "poisson",
    "metric": "poisson",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "verbose": -1,
    "seed": 42,
}


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ctx = rec.get("ctx") or {}
            home_cards = rec.get("home_cards")
            away_cards = rec.get("away_cards")
            if home_cards is None or away_cards is None:
                raise ValueError(
                    f"Dong {i}: thieu home_cards/away_cards (nhan the that)")
            mu_info = _compute_card_mu(ctx)
            feats = cards_lgb_features(ctx, mu_info)
            rows.append({
                "date": str(rec.get("date") or ""),
                "x": [feats[k] for k in CARDS_LGB_FEATURES],
                "y_home": float(home_cards),
                "y_away": float(away_cards),
                "stat_home": mu_info["mu_h_ft"],
                "stat_away": mu_info["mu_a_ft"],
            })
    rows.sort(key=lambda r: r["date"])
    return rows


def poisson_deviance(y, mu):
    mu = max(mu, 1e-9)
    if y == 0:
        return 2.0 * mu
    return 2.0 * (y * math.log(y / mu) - (y - mu))


def mean_deviance(rows, pred_home, pred_away):
    vals = [poisson_deviance(r["y_home"], ph)
            + poisson_deviance(r["y_away"], pa)
            for r, ph, pa in zip(rows, pred_home, pred_away)]
    return sum(vals) / max(1, len(vals))


def train_one(train_rows, valid_rows, label_key, stat_key, weight):
    dtrain = lgb.Dataset(np.asarray([r["x"] for r in train_rows], dtype=float),
                         label=[r[label_key] for r in train_rows],
                         feature_name=CARDS_LGB_FEATURES)
    dvalid = lgb.Dataset(np.asarray([r["x"] for r in valid_rows], dtype=float),
                         label=[r[label_key] for r in valid_rows],
                         reference=dtrain)
    booster = lgb.train(PARAMS, dtrain, num_boost_round=600,
                        valid_sets=[dvalid],
                        callbacks=[lgb.early_stopping(60, verbose=False)])
    lgb_pred = [max(0.05, float(p)) for p in booster.predict(
        np.asarray([r["x"] for r in valid_rows], dtype=float),
        num_iteration=booster.best_iteration)]
    hybrid = [(1.0 - weight) * r[stat_key] + weight * p
              for r, p in zip(valid_rows, lgb_pred)]
    return booster, lgb_pred, hybrid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="JSONL lich su tran that")
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(__file__), "..", "models"))
    ap.add_argument("--blend-weight", type=float, default=0.35)
    ap.add_argument("--min-rows", type=int, default=300)
    ap.add_argument("--force", action="store_true",
                    help="Luu model ke ca khi validation khong thang baseline")
    args = ap.parse_args()

    rows = load_rows(args.data)
    if len(rows) < args.min_rows:
        raise SystemExit(
            f"Chi co {len(rows)} tran, can toi thieu {args.min_rows} "
            "de train LightGBM the dang tin. Khong train tren mau nho.")
    split = int(len(rows) * 0.8)
    train_rows, valid_rows = rows[:split], rows[split:]
    weight = max(0.0, min(0.6, args.blend_weight))

    home_booster, _, hybrid_home = train_one(
        train_rows, valid_rows, "y_home", "stat_home", weight)
    away_booster, _, hybrid_away = train_one(
        train_rows, valid_rows, "y_away", "stat_away", weight)

    base_dev = mean_deviance(valid_rows,
                             [r["stat_home"] for r in valid_rows],
                             [r["stat_away"] for r in valid_rows])
    hybrid_dev = mean_deviance(valid_rows, hybrid_home, hybrid_away)
    print(f"Train {len(train_rows)} / validation {len(valid_rows)} tran")
    print(f"Poisson deviance validation: statistical={base_dev:.4f} "
          f"hybrid(w={weight})={hybrid_dev:.4f}")
    if hybrid_dev >= base_dev and not args.force:
        raise SystemExit(
            "Hybrid khong thang baseline statistical tren validation; "
            "khong luu model. Them du lieu hoac --force neu Sếp chot.")

    os.makedirs(args.out_dir, exist_ok=True)
    home_path = os.path.join(args.out_dir, "cards_lgb_home.txt")
    away_path = os.path.join(args.out_dir, "cards_lgb_away.txt")
    home_booster.save_model(home_path,
                            num_iteration=home_booster.best_iteration)
    away_booster.save_model(away_path,
                            num_iteration=away_booster.best_iteration)
    schema = {
        "engine": "cards",
        "target": "cards_home_away_poisson_mu",
        "features": CARDS_LGB_FEATURES,
        "model_files": {"home": "cards_lgb_home.txt",
                        "away": "cards_lgb_away.txt"},
        "blend_weight": weight,
        "objective": "poisson",
        "trained": True,
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "valid_deviance_statistical": round(base_dev, 4),
        "valid_deviance_hybrid": round(hybrid_dev, 4),
        "data_file": os.path.basename(args.data),
    }
    schema_path = os.path.join(args.out_dir, "cards_lgb_schema.json")
    with open(schema_path, "w", encoding="utf-8") as fh:
        json.dump(schema, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"Da luu {home_path}, {away_path}, {schema_path}")


if __name__ == "__main__":
    main()
