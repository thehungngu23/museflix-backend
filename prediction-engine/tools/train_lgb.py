"""Train LightGBM (Poisson, home/away) cho goals/corners/cards.

Du lieu: data/match_history.jsonl tu tools/build_dataset_football_data.py
(tran lich su that, feature TRUOC tran, target that). Feature lay tu
*_lgb_features() cua tung engine — cung mot nguon voi inference.

Validation theo thoi gian, khong random split:
  train  = mua <= 2023/24 (codes 2021..2324)
  valid  = mua 2024/25 (2425): early stopping + chon blend_weight
  test   = mua 2025/26 (2526): holdout chua dung de chon gi ca
Chi luu model khi hybrid (1-w)*statistical + w*LightGBM thang baseline
statistical tren valid VA khong thua ro tren test (Poisson deviance
test <= statistical * 1.005). Khong dat thi ghi schema trained=false
kem so that, xoa model file cu cua engine do, engine chay statistical.
Dat thi train lai tren toan bo du lieu (<=2025/26) voi so vong bang
best_iteration cua ban valid, luu model + schema kem metrics.

Chay (lightgbm o .deps local neu chua cai system):
    PYTHONPATH=.deps python3 tools/train_lgb.py --engine goals
    PYTHONPATH=.deps python3 tools/train_lgb.py --engine all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, ".deps"))

from engines import cards_engine, corners_engine, goals_engine  # noqa: E402

try:
    import lightgbm as lgb
    import numpy as np
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        f"Chua cai lightgbm ({exc}). Chay: pip install -r requirements.txt "
        "hoac PYTHONPATH=.deps")

ENGINES = {
    "goals": {
        "module": goals_engine, "ctx_key": "goals_ctx",
        "features": goals_engine.GOALS_LGB_FEATURES,
        "feat_fn": goals_engine.goals_lgb_features,
        "mu_fn": goals_engine._compute_goal_mu,
        "y_home": "home_goals", "y_away": "away_goals",
        "target": "goals_home_away_poisson_mu",
    },
    "corners": {
        "module": corners_engine, "ctx_key": "corners_ctx",
        "features": corners_engine.CORNERS_LGB_FEATURES,
        "feat_fn": corners_engine.corners_lgb_features,
        "mu_fn": corners_engine._compute_corner_mu,
        "y_home": "home_corners", "y_away": "away_corners",
        "target": "corners_home_away_poisson_mu",
    },
    "cards": {
        "module": cards_engine, "ctx_key": "ctx",
        "features": cards_engine.CARDS_LGB_FEATURES,
        "feat_fn": cards_engine.cards_lgb_features,
        "mu_fn": cards_engine._compute_card_mu,
        "y_home": "home_cards", "y_away": "away_cards",
        "target": "cards_home_away_poisson_mu_card_points",
    },
}

PARAMS = {
    "objective": "poisson",
    "metric": "poisson",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 60,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "verbose": -1,
    "seed": 42,
    "deterministic": True,
    "force_col_wise": True,
}
TRAIN_SEASONS = {"2021", "2122", "2223", "2324"}
VALID_SEASON = "2425"
TEST_SEASON = "2526"
BLEND_GRID = [round(0.05 * i, 2) for i in range(0, 13)]  # 0..0.60


def load_rows(engine: str, path: str):
    cfg = ENGINES[engine]
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ctx = rec[cfg["ctx_key"]]
            mu_info = cfg["mu_fn"](ctx)
            feats = cfg["feat_fn"](ctx, mu_info)
            rows.append({
                "date": rec["date"], "season": rec["season"],
                "x": [feats[k] for k in cfg["features"]],
                "y_home": float(rec[cfg["y_home"]]),
                "y_away": float(rec[cfg["y_away"]]),
                "stat_home": mu_info["mu_h_ft"],
                "stat_away": mu_info["mu_a_ft"],
            })
    rows.sort(key=lambda r: r["date"])
    return rows


def poisson_deviance(y: float, mu: float) -> float:
    mu = max(mu, 1e-9)
    if y == 0:
        return 2.0 * mu
    return 2.0 * (y * math.log(y / mu) - (y - mu))


def metrics(rows, pred_home, pred_away) -> dict:
    n = len(rows)
    dev = sum(poisson_deviance(r["y_home"], ph)
              + poisson_deviance(r["y_away"], pa)
              for r, ph, pa in zip(rows, pred_home, pred_away)) / n
    mae_side = sum(abs(r["y_home"] - ph) + abs(r["y_away"] - pa)
                   for r, ph, pa in zip(rows, pred_home, pred_away)) / (2 * n)
    mae_total = sum(abs((r["y_home"] + r["y_away"]) - (ph + pa))
                    for r, ph, pa in zip(rows, pred_home, pred_away)) / n
    rmse_total = math.sqrt(
        sum(((r["y_home"] + r["y_away"]) - (ph + pa)) ** 2
            for r, ph, pa in zip(rows, pred_home, pred_away)) / n)
    return {
        "n": n,
        "poisson_deviance": round(dev, 4),
        "mae_per_side": round(mae_side, 4),
        "mae_total": round(mae_total, 4),
        "rmse_total": round(rmse_total, 4),
        "mean_pred_total": round(
            sum(ph + pa for ph, pa in zip(pred_home, pred_away)) / n, 4),
        "mean_actual_total": round(
            sum(r["y_home"] + r["y_away"] for r in rows) / n, 4),
    }


def _xy(rows, label_key, features):
    return (np.asarray([r["x"] for r in rows], dtype=float),
            np.asarray([r[label_key] for r in rows], dtype=float))


def train_side(train_rows, valid_rows, label_key, features):
    x_tr, y_tr = _xy(train_rows, label_key, features)
    x_va, y_va = _xy(valid_rows, label_key, features)
    dtrain = lgb.Dataset(x_tr, label=y_tr, feature_name=features)
    dvalid = lgb.Dataset(x_va, label=y_va, reference=dtrain)
    booster = lgb.train(PARAMS, dtrain, num_boost_round=800,
                        valid_sets=[dvalid],
                        callbacks=[lgb.early_stopping(80, verbose=False)])
    return booster


def predict(booster, rows, features):
    x, _ = _xy(rows, "y_home", features)
    return [max(0.05, float(p)) for p in booster.predict(
        x, num_iteration=booster.best_iteration)]


def blend(rows, lgb_home, lgb_away, w):
    return ([(1 - w) * r["stat_home"] + w * p
             for r, p in zip(rows, lgb_home)],
            [(1 - w) * r["stat_away"] + w * p
             for r, p in zip(rows, lgb_away)])


def train_engine(engine: str, data_path: str, out_dir: str) -> dict:
    cfg = ENGINES[engine]
    features = cfg["features"]
    rows = load_rows(engine, data_path)
    train_rows = [r for r in rows if r["season"] in TRAIN_SEASONS]
    valid_rows = [r for r in rows if r["season"] == VALID_SEASON]
    test_rows = [r for r in rows if r["season"] == TEST_SEASON]
    if len(train_rows) < 1000 or len(valid_rows) < 300 \
            or len(test_rows) < 300:
        raise SystemExit(
            f"{engine}: thieu du lieu train/valid/test "
            f"{len(train_rows)}/{len(valid_rows)}/{len(test_rows)}")

    home_booster = train_side(train_rows, valid_rows, "y_home", features)
    away_booster = train_side(train_rows, valid_rows, "y_away", features)

    stat_valid = metrics(valid_rows, [r["stat_home"] for r in valid_rows],
                         [r["stat_away"] for r in valid_rows])
    stat_test = metrics(test_rows, [r["stat_home"] for r in test_rows],
                        [r["stat_away"] for r in test_rows])

    va_lgb_h = predict(home_booster, valid_rows, features)
    va_lgb_a = predict(away_booster, valid_rows, features)
    best_w, best_valid = 0.0, None
    for w in BLEND_GRID:
        ph, pa = blend(valid_rows, va_lgb_h, va_lgb_a, w)
        m = metrics(valid_rows, ph, pa)
        if best_valid is None or m["poisson_deviance"] \
                < best_valid["poisson_deviance"]:
            best_w, best_valid = w, m

    te_lgb_h = predict(home_booster, test_rows, features)
    te_lgb_a = predict(away_booster, test_rows, features)
    ph, pa = blend(test_rows, te_lgb_h, te_lgb_a, best_w)
    hybrid_test = metrics(test_rows, ph, pa)
    pure_lgb_valid = metrics(valid_rows, va_lgb_h, va_lgb_a)
    pure_lgb_test = metrics(test_rows, te_lgb_h, te_lgb_a)

    valid_wins = best_w > 0 and best_valid["poisson_deviance"] \
        < stat_valid["poisson_deviance"]
    test_ok = hybrid_test["poisson_deviance"] \
        <= stat_test["poisson_deviance"] * 1.005
    save_model = bool(valid_wins and test_ok)

    result = {
        "engine": engine,
        "rows_total": len(rows),
        "train_rows": len(train_rows), "valid_rows": len(valid_rows),
        "test_rows": len(test_rows),
        "train_seasons": sorted(TRAIN_SEASONS),
        "valid_season": VALID_SEASON, "test_season": TEST_SEASON,
        "best_iteration_home": int(home_booster.best_iteration),
        "best_iteration_away": int(away_booster.best_iteration),
        "blend_weight_chosen_on_valid": best_w,
        "valid_statistical": stat_valid, "valid_hybrid": best_valid,
        "valid_pure_lgb": pure_lgb_valid,
        "test_statistical": stat_test, "test_hybrid": hybrid_test,
        "test_pure_lgb": pure_lgb_test,
        "valid_wins": valid_wins, "test_not_clearly_worse": test_ok,
        "saved": save_model,
    }
    print(f"[{engine}] train {len(train_rows)} valid {len(valid_rows)} "
          f"test {len(test_rows)} | best_iter "
          f"{home_booster.best_iteration}/{away_booster.best_iteration} "
          f"| blend w={best_w}")
    print(f"[{engine}] valid deviance stat={stat_valid['poisson_deviance']} "
          f"hybrid={best_valid['poisson_deviance']} "
          f"pure_lgb={pure_lgb_valid['poisson_deviance']}")
    print(f"[{engine}] test  deviance stat={stat_test['poisson_deviance']} "
          f"hybrid={hybrid_test['poisson_deviance']} "
          f"pure_lgb={pure_lgb_test['poisson_deviance']}")
    print(f"[{engine}] valid MAE total stat={stat_valid['mae_total']} "
          f"hybrid={best_valid['mae_total']} | test MAE total "
          f"stat={stat_test['mae_total']} hybrid={hybrid_test['mae_total']}")

    os.makedirs(out_dir, exist_ok=True)
    home_name = f"{engine}_lgb_home.txt"
    away_name = f"{engine}_lgb_away.txt"
    schema = {
        "engine": engine,
        "target": cfg["target"],
        "features": features,
        "model_files": {"home": home_name, "away": away_name},
        "blend_weight": best_w,
        "objective": "poisson",
        "trained": save_model,
        "data_file": os.path.basename(data_path),
        "data_source": ("football-data.co.uk free CSVs, 6 leagues "
                        "(E0,E1,D1,I1,SP1,F1) x 6 seasons 2020/21-2025/26; "
                        "see data/manifest.json"),
        "licence_note": ("Private non-commercial use only per "
                         "football-data.co.uk fair data usage policy; "
                         "not for commercial use without licensed source."),
        "validation": result,
    }
    if save_model:
        # Train lai tren toan bo du lieu, so vong = best_iteration valid.
        all_rows = rows
        for label_key, booster, name in (
                ("y_home", home_booster, home_name),
                ("y_away", away_booster, away_name)):
            x_all, y_all = _xy(all_rows, label_key, features)
            final = lgb.train(
                PARAMS,
                lgb.Dataset(x_all, label=y_all, feature_name=features),
                num_boost_round=max(10, int(booster.best_iteration)))
            final.save_model(os.path.join(out_dir, name))
        schema["trained_on_rows"] = len(all_rows)
        schema["trained_through_season"] = TEST_SEASON
        schema["note"] = (
            "Hybrid thang baseline tren valid 2024/25 va khong thua ro "
            "tren test holdout 2025/26 (model valid train <=2023/24); "
            "model luu da train lai tren toan bo du lieu <=2025/26 voi "
            "so vong = best_iteration. Chi dung khi season_n_min>=5.")
        print(f"[{engine}] SAVED {home_name} + {away_name} "
              f"(retrained on {len(all_rows)} rows)")
    else:
        for name in (home_name, away_name):
            p = os.path.join(out_dir, name)
            if os.path.isfile(p):
                os.remove(p)
        schema["note"] = (
            "Hybrid KHONG dat tieu chi (thang valid + khong thua ro "
            "test) -> khong luu model, engine chay statistical. "
            "Xem validation metrics trong schema nay.")
        print(f"[{engine}] NOT SAVED (valid_wins={valid_wins}, "
              f"test_ok={test_ok}); statistical engine remains")

    schema_path = os.path.join(out_dir, f"{engine}_lgb_schema.json")
    with open(schema_path, "w", encoding="utf-8") as fh:
        json.dump(schema, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    result["schema_path"] = schema_path
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True,
                    choices=["goals", "corners", "cards", "all"])
    ap.add_argument("--data", default=os.path.join(
        ROOT, "data", "match_history.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "models"))
    args = ap.parse_args()
    engines = ["goals", "corners", "cards"] if args.engine == "all" \
        else [args.engine]
    results = [train_engine(e, args.data, args.out_dir) for e in engines]
    out = os.path.join(ROOT, "data", "train_results.json")
    existing = {}
    if os.path.isfile(out):
        with open(out, encoding="utf-8") as fh:
            existing = json.load(fh)
    for r in results:
        existing[r["engine"]] = r
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
