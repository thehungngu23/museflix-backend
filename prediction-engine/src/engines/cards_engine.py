"""Cards engine: Poisson -> card totals / handicap / most-cards (H1 & FT).

Bản Sếp gửi 22:55 01/01/2027, đã sửa smart quotes và nối LightGBM thật
22:56 01/01/2027. Engine độc lập: chỉ đọc dữ liệu thẻ, phạm lỗi, PPDA,
trọng tài, xi_card_risk và tỷ số/thẻ live trong ctx; không đọc output
của goals/corners engine.

LightGBM: inference chạy khi có thư viện lightgbm + file model + schema
khớp feature (mặc định models/cards_lgb_home.txt, cards_lgb_away.txt,
cards_lgb_schema.json cạnh thư mục engine, hoặc env
MUSE_CARDS_LGB_MODEL / MUSE_CARDS_LGB_SCHEMA, hoặc ctx
lgbm_model_path/lgbm_schema_path). Thiếu bất kỳ phần nào thì chạy
statistical Poisson và ghi rõ trong notes/model_mode — không bịa đã train.
Train bằng tools/train_cards_lgb.py trên dữ liệu trận lịch sử thật.

Interface dùng chung với goals/corners (pipeline/ranker):
    ENGINE = "cards"
    forecast(ctx) -> CardsForecast (mu_*, prob_* -> (win, push, lose),
                                    candidates(), script_tag, notes)
Interface code Sếp gửi:
    run_cards_engine(ctx, odds_feed=None, ...) -> dict
        {engine, model_mode, notes, mu, probabilities, candidates}
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, is_dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

try:
    import lightgbm as lgb  # type: ignore

    _HAS_LGB = True
except Exception:  # ImportError hoặc lỗi binary khi load
    lgb = None
    _HAS_LGB = False

ENGINE = "cards"
ProbTriple = Tuple[float, float, float]

_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(_ENGINE_DIR)), "models")
DEFAULT_LGB_SCHEMA = os.path.join(_MODELS_DIR, "cards_lgb_schema.json")

# Feature LightGBM dùng chung cho train (tools/train_cards_lgb.py) và
# inference: một nguồn duy nhất, schema file phải khớp danh sách này.
CARDS_LGB_FEATURES = [
    "mu_h_stat", "mu_a_stat", "mu_h_base", "mu_a_base",
    "h_cf", "h_ca", "h_ff", "a_cf", "a_ca", "a_ff",
    "h_foul_ratio", "a_foul_ratio", "h_ppda", "a_ppda",
    "h_possession", "a_possession",
    "ref_avg_cards", "ref_avg_fouls", "ref_n", "ref_mult",
    "derby", "importance", "home_xi_card_risk", "away_xi_card_risk",
    "h2h_n", "sample_n", "season_n_min",
]


# ==============================================================================
# CÁC HÀM TOÁN HỌC & XỬ LÝ KÈO CHÂU Á (STDLIB ONLY)
# ==============================================================================

def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(val, hi))


def _num(d: Dict[str, Any], *keys: str) -> Optional[float]:
    """Số thật đầu tiên trong keys; None nếu thiếu/không phải số.

    Không dùng `or default` vì 0.0 là giá trị thật (importance=0,
    xi_card_risk=0) và không được biến thành mặc định.
    """
    for key in keys:
        v = d.get(key)
        if v is None or isinstance(v, bool):
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            return v
    return None


def _to_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    return {k: v for k, v in vars(obj).items() if not k.startswith("_")}


def _phase(raw: Any) -> str:
    phase = str(raw or "EARLY").upper()
    return {"LINEUP": "LINEUP_CONFIRMED", "HT": "HALF_TIME"}.get(phase, phase)


def _poisson_pmf(k: int, mu: float) -> float:
    if mu <= 0.0:
        return 1.0 if k == 0 else 0.0
    if k < 0:
        return 0.0
    # Dùng log-space để tránh tràn số khi k hoặc mu lớn
    return math.exp(k * math.log(mu) - mu - math.lgamma(k + 1))


def poisson_pmf(mu: float, kmax: int = 16) -> List[float]:
    """Tương thích interface cũ: danh sách P(X=k), k=0..kmax, chuẩn hoá."""
    pmf = [_poisson_pmf(k, max(mu, 1e-9)) for k in range(kmax + 1)]
    s = sum(pmf) or 1.0
    return [p / s for p in pmf]


def _build_bivariate_card_grid(mu_h: float, mu_a: float,
                               max_cards: int = 12) -> List[List[float]]:
    """Ma trận P(H=i, A=j) với hiệu chỉnh tương quan thẻ (rho > 0):
    trận căng thẳng thường kéo thẻ cho cả hai đội thay vì độc lập hẳn."""
    rho = 0.06
    grid = [[0.0] * (max_cards + 1) for _ in range(max_cards + 1)]
    total_p = 0.0
    for i in range(max_cards + 1):
        ph = _poisson_pmf(i, mu_h)
        for j in range(max_cards + 1):
            p = ph * _poisson_pmf(j, mu_a)
            if i == 0 and j == 0:
                p *= max(0.05, 1.0 - mu_h * mu_a * rho)
            elif i == 1 and j == 0:
                p *= max(0.05, 1.0 + mu_a * rho)
            elif i == 0 and j == 1:
                p *= max(0.05, 1.0 + mu_h * rho)
            elif i == 1 and j == 1:
                p *= max(0.05, 1.0 - rho)
            grid[i][j] = max(0.0, p)
            total_p += grid[i][j]
    if total_p <= 0.0:
        grid[0][0] = 1.0
        return grid
    return [[cell / total_p for cell in row] for row in grid]


def _settle_dist(dist: Dict[int, float], line: float) -> ProbTriple:
    """(win, push, lose) cho biến nguyên `dist` với mốc cộng `line`:
    thắng khi value + line > 0. Mốc 1/4 tách hai nửa tiền."""
    quarters = round(line * 4)
    if abs(line * 4 - quarters) < 1e-9 and quarters % 2 != 0:
        lo = _settle_dist(dist, line - 0.25)
        hi = _settle_dist(dist, line + 0.25)
        return (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]))
    pw = pp = pl = 0.0
    for value, p in dist.items():
        margin = value + line
        if margin > 1e-9:
            pw += p
        elif margin < -1e-9:
            pl += p
        else:
            pp += p
    return (pw, pp, pl)


def _total_dist(grid, base_total: int = 0) -> Dict[int, float]:
    dist: Dict[int, float] = {}
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            dist[base_total + i + j] = dist.get(base_total + i + j, 0.0) + p
    return dist


def _diff_dist(grid, base_h: int = 0, base_a: int = 0) -> Dict[int, float]:
    dist: Dict[int, float] = {}
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            d = (base_h + i) - (base_a + j)
            dist[d] = dist.get(d, 0.0) + p
    return dist


def _eval_over_under(grid, line: float, is_over: bool,
                     base_total: int = 0) -> float:
    """Xác suất thắng hiệu dụng Tài/Xỉu thẻ (hòa tiền tính nửa)."""
    win, push, lose = _settle_dist(_total_dist(grid, base_total), -line)
    if not is_over:
        win, lose = lose, win
    return win + 0.5 * push


def _eval_handicap(grid, line: float, is_home: bool,
                   base_h: int = 0, base_a: int = 0) -> float:
    """Xác suất thắng hiệu dụng chấp thẻ (hòa tiền tính nửa)."""
    dist = _diff_dist(grid, base_h, base_a)
    if not is_home:
        dist = {-d: p for d, p in dist.items()}
    win, push, _ = _settle_dist(dist, line)
    return win + 0.5 * push


def _eval_most_cards_1x2(grid, side: str,
                         base_h: int = 0, base_a: int = 0) -> float:
    """Xác suất đội nhiều thẻ hơn (HOME / DRAW / AWAY)."""
    dist = _diff_dist(grid, base_h, base_a)
    if side == "HOME":
        return sum(p for d, p in dist.items() if d > 0)
    if side == "AWAY":
        return sum(p for d, p in dist.items() if d < 0)
    return dist.get(0, 0.0)


# ==============================================================================
# TỔNG HỢP LAYER THỐNG KÊ & TÍNH MU ĐỘC LẬP
# ==============================================================================

def _blend_team_layers(team_data: Dict[str, Any], default_cf: float,
                       default_ca: float, default_ff: float
                       ) -> Tuple[float, float, float, int, int]:
    """Trộn 3 lớp (season/venue/recent), làm mượt Bayesian theo n.

    Mỗi chỉ số trộn riêng trên các lớp thật có chỉ số đó; lớp thiếu
    cf/ca/ff không bị lấp bằng trung bình giải rồi tính như dữ kiện thật.
    Trả về (cf, ca, ff, effective_sample_size, so_lop_co_cf).
    """
    layer_weights = [("season", 0.35, 12.0), ("venue", 0.35, 6.0),
                     ("recent", 0.30, 5.0)]
    sums = {"cf": [0.0, 0.0], "ca": [0.0, 0.0], "ff": [0.0, 0.0]}
    defaults = {"cf": default_cf, "ca": default_ca, "ff": default_ff}
    total_n = 0
    layers_with_cf = 0
    for name, base_w, prior_k in layer_weights:
        layer = _to_dict(team_data.get(name))
        n = _num(layer, "n", "matches", "sample")
        if n is None or n <= 0:
            continue
        shrink = n / (n + prior_k)
        w = base_w * (0.4 + 0.6 * shrink)
        seen = False
        for key in ("cf", "ca", "ff"):
            val = _num(layer, key)
            if val is None:
                continue
            seen = True
            if key == "cf":
                layers_with_cf += 1
            blended = shrink * val + (1.0 - shrink) * defaults[key]
            sums[key][0] += w * blended
            sums[key][1] += w
        if seen:
            total_n += int(n)
    out = []
    for key in ("cf", "ca", "ff"):
        num, den = sums[key]
        out.append(num / den if den > 0 else defaults[key])
    return out[0], out[1], out[2], total_n, layers_with_cf


def _compute_card_mu(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Số thẻ kỳ vọng (mu_home_ft, mu_away_ft) độc lập từ thẻ/lỗi/trọng tài."""
    league = _to_dict(ctx.get("league"))
    lg_home_c = _num(league, "home_cards") or 1.85
    lg_away_c = _num(league, "away_cards") or 2.05
    lg_fouls_team = _num(league, "fouls") or 11.0
    lg_total_c = max(1.0, lg_home_c + lg_away_c)

    home = _to_dict(ctx.get("home"))
    away = _to_dict(ctx.get("away"))

    h_cf, h_ca, h_ff, h_n, h_layers = _blend_team_layers(
        home, lg_home_c, lg_away_c, lg_fouls_team)
    a_cf, a_ca, a_ff, a_n, a_layers = _blend_team_layers(
        away, lg_away_c, lg_home_c, lg_fouls_team)

    # 1. Nền tảng đối đầu: thẻ nhận của đội vs thẻ đối thủ phải nhận
    raw_h = 0.55 * h_cf + 0.45 * a_ca
    raw_a = 0.55 * a_cf + 0.45 * h_ca

    # 2. Phạm lỗi & pressing (PPDA thấp -> pressing gắt -> dễ thẻ)
    h_foul_ratio = _clamp(h_ff / max(5.0, lg_fouls_team), 0.75, 1.35)
    a_foul_ratio = _clamp(a_ff / max(5.0, lg_fouls_team), 0.75, 1.35)
    raw_h *= (0.75 + 0.25 * h_foul_ratio)
    raw_a *= (0.75 + 0.25 * a_foul_ratio)

    h_ppda = _num(home, "ppda")
    a_ppda = _num(away, "ppda")
    if h_ppda is not None and h_ppda < 9.0:
        raw_h *= 1.05
    if a_ppda is not None and a_ppda < 9.0:
        raw_a *= 1.05

    # 3. Hệ số trọng tài (shrinkage theo số trận cầm còi n)
    ref = _to_dict(ctx.get("referee"))
    ref_n = int(_num(ref, "n", "matches") or 0)
    ref_avg = _num(ref, "avg_cards", "cards_per_match")
    ref_shrink = ref_n / (ref_n + 10.0) if ref_n > 0 and ref_avg else 0.0
    effective_ref_cards = (ref_shrink * ref_avg
                           + (1.0 - ref_shrink) * lg_total_c) \
        if ref_avg else lg_total_c
    ref_mult = _clamp(effective_ref_cards / lg_total_c, 0.72, 1.38)

    # 4. Ngữ cảnh: derby, tính chất trận, XI card risk, H2H
    derby_mult = 1.12 if bool(ctx.get("derby", False)) else 1.0
    importance = _clamp(_num(ctx, "importance")
                        if _num(ctx, "importance") is not None else 0.5,
                        0.0, 1.0)
    imp_mult = 0.96 + 0.14 * importance

    h_xi_risk = _num(home, "xi_card_risk")
    a_xi_risk = _num(away, "xi_card_risk")
    phase = _phase(ctx.get("phase"))
    xi_weight = 0.16 if phase in ("LINEUP_CONFIRMED", "IN_PLAY",
                                  "HALF_TIME") else 0.06
    h_xi_mult = 1.0 + xi_weight * ((h_xi_risk if h_xi_risk is not None
                                    else 0.5) - 0.5) * 2.0
    a_xi_mult = 1.0 + xi_weight * ((a_xi_risk if a_xi_risk is not None
                                    else 0.5) - 0.5) * 2.0

    h2h = _to_dict(ctx.get("h2h"))
    h2h_n = int(_num(h2h, "n", "matches") or 0)
    if h2h_n >= 3:
        h2h_w = min(0.15, h2h_n * 0.025)
        h_h2h = _num(h2h, "home_cf")
        a_h2h = _num(h2h, "away_cf")
        if h_h2h is not None:
            raw_h = (1.0 - h2h_w) * raw_h + h2h_w * h_h2h
        if a_h2h is not None:
            raw_a = (1.0 - h2h_w) * raw_a + h2h_w * a_h2h

    mu_h_ft = _clamp(raw_h * ref_mult * derby_mult * imp_mult * h_xi_mult,
                     0.25, 5.5)
    mu_a_ft = _clamp(raw_a * ref_mult * derby_mult * imp_mult * a_xi_mult,
                     0.25, 5.5)
    # Model đối chiếu: baseline không ref/derby/importance/XI boost,
    # để ranker kiểm tra độ đồng thuận hai model con.
    mu_h_base = _clamp(raw_h, 0.25, 5.5)
    mu_a_base = _clamp(raw_a, 0.25, 5.5)

    season_n_min = min(
        _num(_to_dict(home.get("season")), "n", "matches", "sample") or 0.0,
        _num(_to_dict(away.get("season")), "n", "matches", "sample") or 0.0)
    notes: List[str] = []
    if h_layers == 0:
        notes.append("thieu du lieu the doi nha: dung trung binh giai")
    if a_layers == 0:
        notes.append("thieu du lieu the doi khach: dung trung binh giai")
    if not ref_avg:
        notes.append("thieu trong tai (referee avg cards): "
                     "gia dinh trung binh giai, ghi ro")
    if h2h_n < 3:
        notes.append("thieu H2H the (n<3)")

    return {
        "mu_h_ft": mu_h_ft,
        "mu_a_ft": mu_a_ft,
        "mu_h_base": mu_h_base,
        "mu_a_base": mu_a_base,
        "ref_mult": round(ref_mult, 3),
        "ref_n": ref_n,
        "ref_avg_cards": ref_avg if ref_avg is not None else lg_total_c,
        "ref_avg_fouls": _num(ref, "avg_fouls") or 22.0,
        "sample_n": min(h_n, a_n),
        "season_n_min": season_n_min,
        "layers_present": h_layers + a_layers,
        "h_cf": h_cf, "h_ca": h_ca, "h_ff": h_ff,
        "a_cf": a_cf, "a_ca": a_ca, "a_ff": a_ff,
        "h_foul_ratio": h_foul_ratio, "a_foul_ratio": a_foul_ratio,
        "h_ppda": h_ppda if h_ppda is not None else 11.0,
        "a_ppda": a_ppda if a_ppda is not None else 11.0,
        "h_possession": _num(home, "possession")
        if _num(home, "possession") is not None else 50.0,
        "a_possession": _num(away, "possession")
        if _num(away, "possession") is not None else 50.0,
        "importance": importance,
        "h_xi_risk": h_xi_risk if h_xi_risk is not None else 0.5,
        "a_xi_risk": a_xi_risk if a_xi_risk is not None else 0.5,
        "h2h_n": h2h_n,
        "notes": notes,
        "context_hot": (
            bool(ctx.get("derby", False))
            or importance >= 0.75
            or effective_ref_cards >= 4.4
            or ((h_xi_risk or 0.5) + (a_xi_risk or 0.5)) >= 1.35
        ),
    }


# ==============================================================================
# LIGHTGBM: FEATURE BUILDER + INFERENCE (CHỈ CHẠY KHI CÓ MODEL + SCHEMA HỢP LỆ)
# ==============================================================================

def cards_lgb_features(ctx: Dict[str, Any],
                       mu_info: Dict[str, Any]) -> Dict[str, float]:
    """Vector feature LightGBM từ ctx + mu statistical.

    Dùng chung cho train và inference; thiếu dữ kiện thì giá trị trung
    tính đã ghi trong mu_info (không bịa tín hiệu)."""
    return {
        "mu_h_stat": mu_info["mu_h_ft"],
        "mu_a_stat": mu_info["mu_a_ft"],
        "mu_h_base": mu_info["mu_h_base"],
        "mu_a_base": mu_info["mu_a_base"],
        "h_cf": mu_info["h_cf"], "h_ca": mu_info["h_ca"],
        "h_ff": mu_info["h_ff"],
        "a_cf": mu_info["a_cf"], "a_ca": mu_info["a_ca"],
        "a_ff": mu_info["a_ff"],
        "h_foul_ratio": mu_info["h_foul_ratio"],
        "a_foul_ratio": mu_info["a_foul_ratio"],
        "h_ppda": mu_info["h_ppda"], "a_ppda": mu_info["a_ppda"],
        "h_possession": mu_info["h_possession"],
        "a_possession": mu_info["a_possession"],
        "ref_avg_cards": mu_info["ref_avg_cards"],
        "ref_avg_fouls": mu_info["ref_avg_fouls"],
        "ref_n": float(mu_info["ref_n"]),
        "ref_mult": mu_info["ref_mult"],
        "derby": 1.0 if ctx.get("derby") else 0.0,
        "importance": mu_info["importance"],
        "home_xi_card_risk": mu_info["h_xi_risk"],
        "away_xi_card_risk": mu_info["a_xi_risk"],
        "h2h_n": float(mu_info["h2h_n"]),
        "sample_n": float(mu_info["sample_n"]),
        "season_n_min": float(mu_info.get("season_n_min") or 0.0),
    }


_BOOSTER_CACHE = {}


def _load_booster(path):
    """Cache booster theo (path, mtime) de khong doc lai file moi tran."""
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _BOOSTER_CACHE:
        _BOOSTER_CACHE.clear()
        _BOOSTER_CACHE[key] = lgb.Booster(model_file=path)
    return _BOOSTER_CACHE[key]


def _resolve_lgb_paths(ctx, model_path, schema_path):
    model_path = (model_path or ctx.get("lgbm_model_path")
                  or ctx.get("lightgbm_model_path")
                  or os.environ.get("MUSE_CARDS_LGB_MODEL"))
    schema_path = (schema_path or ctx.get("lgbm_schema_path")
                   or ctx.get("lightgbm_schema_path")
                   or os.environ.get("MUSE_CARDS_LGB_SCHEMA")
                   or DEFAULT_LGB_SCHEMA)
    return model_path, schema_path


def _try_lgb_adjustment(ctx, mu_info, model_path=None, schema_path=None):
    """LightGBM hybrid: mu = (1-w)*statistical + w*LightGBM.

    Chỉ kích hoạt khi có đủ thư viện, file model và schema khớp feature.
    Mặc định trả nguyên statistical Poisson mu và ghi rõ lý do.
    Hỗ trợ schema model_files {home, away} (train_cards_lgb.py) và
    model đơn (output tổng thẻ hoặc [mu_h, mu_a]) như code gốc.
    """
    notes: List[str] = []
    stat_h, stat_a = mu_info["mu_h_ft"], mu_info["mu_a_ft"]
    if float(mu_info.get("season_n_min") or 0) < 5:
        notes.append("LightGBM: mau mua <5 tran/doi -> statistical "
                     "Poisson engine (ngoai phan phoi train).")
        return stat_h, stat_a, "statistical_poisson", notes
    model_path, schema_path = _resolve_lgb_paths(ctx, model_path, schema_path)

    if not _HAS_LGB:
        notes.append("LightGBM not installed; statistical Poisson engine. "
                     "Cai bang: pip install -r requirements.txt")
        return stat_h, stat_a, "statistical_poisson", notes
    if not schema_path or not os.path.isfile(schema_path):
        notes.append("LightGBM schema missing; statistical Poisson engine.")
        return stat_h, stat_a, "statistical_poisson", notes
    try:
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        features: List[str] = schema.get("features", [])
        if features != CARDS_LGB_FEATURES:
            raise ValueError(
                "schema features khong khop CARDS_LGB_FEATURES "
                f"({len(features)} vs {len(CARDS_LGB_FEATURES)})")
        feature_map = cards_lgb_features(ctx, mu_info)
        row = [[feature_map[k] for k in features]]
        schema_dir = os.path.dirname(os.path.abspath(schema_path))

        def _path(p):
            return p if os.path.isabs(p) else os.path.join(schema_dir, p)

        model_files = schema.get("model_files") or {}
        if model_path:
            booster = _load_booster(str(model_path))
            preds = booster.predict(row)[0]
            if isinstance(preds, (list, tuple)) and len(preds) >= 2:
                lgb_h = _clamp(float(preds[0]), 0.25, 5.5)
                lgb_a = _clamp(float(preds[1]), 0.25, 5.5)
            else:
                tot = _clamp(float(preds), 0.5, 11.0)
                share_h = stat_h / max(0.1, stat_h + stat_a)
                lgb_h, lgb_a = tot * share_h, tot * (1.0 - share_h)
            used = os.path.basename(str(model_path))
        elif model_files.get("home") and model_files.get("away"):
            home_path, away_path = _path(model_files["home"]), \
                _path(model_files["away"])
            if not (os.path.isfile(home_path) and os.path.isfile(away_path)):
                notes.append(
                    "LightGBM model files missing "
                    f"({model_files['home']}, {model_files['away']}); "
                    "statistical Poisson engine. Train: "
                    "python3 tools/train_cards_lgb.py --data <lich-su.jsonl>")
                return stat_h, stat_a, "statistical_poisson", notes
            lgb_h = _clamp(float(_load_booster(home_path)
                                 .predict(row)[0]), 0.25, 5.5)
            lgb_a = _clamp(float(_load_booster(away_path)
                                 .predict(row)[0]), 0.25, 5.5)
            used = f"{model_files['home']}+{model_files['away']}"
        else:
            notes.append("LightGBM schema khong co model_files; "
                         "statistical Poisson engine.")
            return stat_h, stat_a, "statistical_poisson", notes

        weight = _clamp(float(schema.get("blend_weight", 0.35)), 0.0, 0.6)
        adj_h = _clamp((1.0 - weight) * stat_h + weight * lgb_h, 0.25, 5.5)
        adj_a = _clamp((1.0 - weight) * stat_a + weight * lgb_a, 0.25, 5.5)
        notes.append(
            f"Hybrid Poisson + LightGBM ({used}, blend_weight={weight:.2f}, "
            f"lgb_mu={lgb_h:.2f}-{lgb_a:.2f}, stat_mu={stat_h:.2f}-{stat_a:.2f}).")
        return adj_h, adj_a, "hybrid_poisson_lgb", notes
    except Exception as exc:
        notes.append(f"LightGBM skipped ({exc}); statistical Poisson engine.")
        return stat_h, stat_a, "statistical_poisson", notes


# ==============================================================================
# HÀM CHÍNH: SINH XÁC SUẤT & DANH SÁCH CANDIDATE CHO CARDS (H1 & FT)
# ==============================================================================

def _run_cards_engine_impl(ctx, odds_feed=None, lgb_model_path=None,
                           lgb_schema_path=None) -> Dict[str, Any]:
    c = _to_dict(ctx)
    phase = _phase(c.get("phase"))
    h1_share = _clamp(_num(c, "h1_card_share") or 0.44, 0.25, 0.55)
    h2_share = 1.0 - h1_share
    mu_info = _compute_card_mu(c)
    mu_h_ft, mu_a_ft, model_mode, notes = _try_lgb_adjustment(
        c, mu_info, lgb_model_path, lgb_schema_path)
    notes = list(mu_info["notes"]) + notes
    mu_h_sec, mu_a_sec = mu_info["mu_h_base"], mu_info["mu_a_base"]

    live = _to_dict(c.get("live"))
    minute_raw = _num(live, "minute")
    minute = int(minute_raw or 0)
    # Presence-aware (lane D P0-1): thiếu thẻ live/HT là THIẾU.
    cur_h_raw, cur_a_raw = _num(live, "home_cards"), _num(live, "away_cards")
    cur_h_cards = int(cur_h_raw or 0)
    cur_a_cards = int(cur_a_raw or 0)
    ht_h_raw, ht_a_raw = _num(live, "ht_home_cards"), _num(live, "ht_away_cards")
    if phase == "HALF_TIME":
        if ht_h_raw is None:
            ht_h_raw = cur_h_raw
        if ht_a_raw is None:
            ht_a_raw = cur_a_raw
    ht_h_cards = int(ht_h_raw) if ht_h_raw is not None else None
    ht_a_cards = int(ht_a_raw) if ht_a_raw is not None else None
    live_missing = []
    if phase == "HALF_TIME" and (ht_h_cards is None or ht_a_cards is None):
        live_missing.append("ht_cards")
    if phase == "IN_PLAY":
        if minute_raw is None:
            live_missing.append("minute")
        if cur_h_raw is None or cur_a_raw is None:
            live_missing.append("live_cards")
    h_score = int(_num(live, "home_score") or 0)
    a_score = int(_num(live, "away_score") or 0)

    # grids[period] = (grid_main, grid_secondary, base_h, base_a,
    #                  expected_h, expected_a)
    grids: Dict[str, Tuple[Any, Any, int, int, float, float]] = {}
    if phase in ("EARLY", "LINEUP_CONFIRMED"):
        grids["H1"] = (
            _build_bivariate_card_grid(mu_h_ft * h1_share,
                                       mu_a_ft * h1_share, max_cards=8),
            _build_bivariate_card_grid(mu_h_sec * h1_share,
                                       mu_a_sec * h1_share, max_cards=8),
            0, 0, mu_h_ft * h1_share, mu_a_ft * h1_share)
        grids["FT"] = (
            _build_bivariate_card_grid(mu_h_ft, mu_a_ft, max_cards=12),
            _build_bivariate_card_grid(mu_h_sec, mu_a_sec, max_cards=12),
            0, 0, mu_h_ft, mu_a_ft)
        notes.append(f"Pre-match ({phase}): H1 share={h1_share:.2f}, "
                     f"ref_mult={mu_info['ref_mult']}.")
    elif phase == "HALF_TIME" and live_missing:
        notes.append("FAIL-CLOSED HALF_TIME: thieu the HT that, khong "
                     "bia 0-0, khong sinh candidate cards")
    elif phase == "HALF_TIME":
        ht_tot = ht_h_cards + ht_a_cards
        h1_fouls = int(_num(live, "home_fouls") or 0) \
            + int(_num(live, "away_fouls") or 0)
        heat_mult = 1.0
        if ht_tot >= 3:
            heat_mult += 0.12
        elif ht_tot == 0 and h1_fouls >= 14:
            heat_mult += 0.10
        if abs(h_score - a_score) <= 1:
            heat_mult += 0.06
        h_chase = 1.08 if (a_score - h_score) == 1 else 1.0
        a_chase = 1.08 if (h_score - a_score) == 1 else 1.0
        rem_h = mu_h_ft * h2_share * heat_mult * h_chase
        rem_a = mu_a_ft * h2_share * heat_mult * a_chase
        grids["FT"] = (
            _build_bivariate_card_grid(rem_h, rem_a, max_cards=10),
            _build_bivariate_card_grid(mu_h_sec * h2_share,
                                       mu_a_sec * h2_share, max_cards=10),
            ht_h_cards, ht_a_cards,
            ht_h_cards + rem_h, ht_a_cards + rem_a)
        notes.append(f"Half-Time re-pricing: HT cards="
                     f"{ht_h_cards}-{ht_a_cards}, heat_mult={heat_mult:.2f}.")
    elif phase == "IN_PLAY" and live_missing:
        notes.append("FAIL-CLOSED IN_PLAY: thieu %s that, khong sinh "
                     "candidate cards" % "/".join(live_missing))
    elif phase == "IN_PLAY":
        eff_min = _clamp(float(minute), 1.0, 89.0)
        if eff_min <= 45.0:
            elapsed_weight = (eff_min / 45.0) * h1_share
        else:
            elapsed_weight = h1_share + ((eff_min - 45.0) / 45.0) * h2_share
        rem_weight = max(0.05, 1.0 - elapsed_weight)
        close_game_mult = 1.07 if (eff_min >= 65.0
                                   and abs(h_score - a_score) <= 1) else 1.0
        rem_h = mu_h_ft * rem_weight * close_game_mult
        rem_a = mu_a_ft * rem_weight * close_game_mult
        if eff_min < 43.0:  # phút 43+ kèo H1 đã đóng
            h1_rem_ratio = max(0.05, (45.0 - eff_min) / 45.0)
            grids["H1"] = (
                _build_bivariate_card_grid(
                    mu_h_ft * h1_share * h1_rem_ratio,
                    mu_a_ft * h1_share * h1_rem_ratio, max_cards=6),
                _build_bivariate_card_grid(
                    mu_h_sec * h1_share * h1_rem_ratio,
                    mu_a_sec * h1_share * h1_rem_ratio, max_cards=6),
                cur_h_cards, cur_a_cards,
                cur_h_cards + mu_h_ft * h1_share * h1_rem_ratio,
                cur_a_cards + mu_a_ft * h1_share * h1_rem_ratio)
        grids["FT"] = (
            _build_bivariate_card_grid(rem_h, rem_a, max_cards=10),
            _build_bivariate_card_grid(mu_h_sec * rem_weight,
                                       mu_a_sec * rem_weight, max_cards=10),
            cur_h_cards, cur_a_cards,
            cur_h_cards + rem_h, cur_a_cards + rem_a)
        notes.append(f"In-Play ({minute}'): current cards="
                     f"{cur_h_cards}-{cur_a_cards}, "
                     f"rem_weight={rem_weight:.2f}.")
    else:
        raise ValueError(f"phase khong ho tro: {phase!r}")

    # odds-lane: grid the H2 rieng (base 0 truoc tran/HT; dang da H2
    # base = diem the tu sau HT, can the HT that).
    if "FT" in grids and "H2" not in grids:
        if phase in ("EARLY", "LINEUP_CONFIRMED") or (
                phase == "IN_PLAY" and minute < 45):
            _h2_h, _h2_a = mu_h_ft * h2_share, mu_a_ft * h2_share
            grids["H2"] = (
                _build_bivariate_card_grid(_h2_h, _h2_a, max_cards=8),
                _build_bivariate_card_grid(mu_h_sec * h2_share,
                                           mu_a_sec * h2_share,
                                           max_cards=8),
                0, 0, _h2_h, _h2_a)
        elif phase == "HALF_TIME" and ht_h_cards is not None and ht_a_cards is not None:
            _h2_h = max(0.02, grids["FT"][4] - ht_h_cards)
            _h2_a = max(0.02, grids["FT"][5] - ht_a_cards)
            grids["H2"] = (
                _build_bivariate_card_grid(_h2_h, _h2_a, max_cards=8),
                _build_bivariate_card_grid(mu_h_sec * h2_share,
                                           mu_a_sec * h2_share,
                                           max_cards=8),
                0, 0, _h2_h, _h2_a)
        elif phase == "IN_PLAY" and minute >= 45 and \
                ht_h_cards is not None and ht_a_cards is not None:
            _frac = max(0.04, (90.0 - min(89.0, float(minute))) / 45.0)
            _h2_h = mu_h_ft * h2_share * _frac
            _h2_a = mu_a_ft * h2_share * _frac
            grids["H2"] = (
                _build_bivariate_card_grid(_h2_h, _h2_a, max_cards=8),
                _build_bivariate_card_grid(mu_h_sec * h2_share * _frac,
                                           mu_a_sec * h2_share * _frac,
                                           max_cards=8),
                max(0, cur_h_cards - ht_h_cards),
                max(0, cur_a_cards - ht_a_cards),
                max(0, cur_h_cards - ht_h_cards) + _h2_h,
                max(0, cur_a_cards - ht_a_cards) + _h2_a)

    market = _to_dict(c.get("market"))
    ft_ou_line = _num(market, "total_cards_line") or 4.5
    ft_hdc_line = _num(market, "card_hdc_line") or 0.0
    h1_ou_line = _num(market, "h1_total_cards_line") \
        or round(ft_ou_line * h1_share * 2) / 2 or 1.5
    h1_hdc_line = _num(market, "h1_card_hdc_line") or 0.0
    summary_probs: Dict[str, Any] = {}
    for per, default_ou, default_hdc in [("H1", h1_ou_line, h1_hdc_line),
                                         ("FT", ft_ou_line, ft_hdc_line)]:
        if per not in grids:
            continue
        g_main, _, bh, ba, _, _ = grids[per]
        summary_probs[per] = {
            "ou_line": default_ou,
            "over": round(_eval_over_under(g_main, default_ou, True, bh + ba), 4),
            "under": round(_eval_over_under(g_main, default_ou, False, bh + ba), 4),
            "hdc_line": default_hdc,
            "home_hdc": round(_eval_handicap(g_main, default_hdc, True, bh, ba), 4),
            "away_hdc": round(_eval_handicap(g_main, -default_hdc, False, bh, ba), 4),
            "most_home": round(_eval_most_cards_1x2(g_main, "HOME", bh, ba), 4),
            "most_draw": round(_eval_most_cards_1x2(g_main, "DRAW", bh, ba), 4),
            "most_away": round(_eval_most_cards_1x2(g_main, "AWAY", bh, ba), 4),
        }

    candidates: List[Dict[str, Any]] = []
    has_lineup = phase in ("LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME")
    # Lineup Shock chưa có nguồn thật thì để 0.05 (ngưỡng trung tính:
    # không cộng điểm ngữ cảnh XI, không phạt sứt mẻ) thay vì bịa 0.
    lineup_shock = _num(c, "lineup_shock")
    if lineup_shock is None:
        lineup_shock = 0.05
    for m in (odds_feed or []):
        m = _to_dict(m)
        m_group = str(m.get("market_group", "")).upper()
        if m_group not in ("CARDS", "CARDS_OU", "CARDS_HDC", "CARDS_1X2",
                           "CARD", "CARD_OU", "CARD_HDC", "CARD_1X2"):
            continue
        period = str(m.get("period", "FT")).upper()
        if period not in grids:
            continue
        g_main, g_sec, bh, ba, _, _ = grids[period]
        sub_type = str(m.get("sub_type", m_group)).upper()
        line = _num(m, "line") or 0.0
        side = str(m.get("side", "")).upper()
        is_quarter = False
        if sub_type in ("CARDS_OU", "CARD_OU", "OU"):
            if side not in ("OVER", "UNDER"):
                continue
            is_over = (side == "OVER")
            _over = _settle_dist(_total_dist(g_main, bh + ba), -line)
            triple = _over if is_over else (_over[2], _over[1], _over[0])
            _over_sec = _settle_dist(_total_dist(g_sec, bh + ba), -line)
            p_main = triple[0]
            p_sec = _over_sec[0] if is_over else _over_sec[2]
            is_quarter = (abs(line * 4.0) % 2 == 1)
            tags = ["OVER_CARDS"] if is_over else ["UNDER_CARDS"]
            market_group = "CARDS_OU"
        elif sub_type in ("CARDS_HDC", "CARD_HDC", "HDC"):
            if side not in ("HOME", "AWAY"):
                continue
            is_home = (side == "HOME")
            _dist = _diff_dist(g_main, bh, ba)
            if not is_home:
                _dist = {-d: v for d, v in _dist.items()}
            triple = _settle_dist(_dist, line)
            _dist_sec = _diff_dist(g_sec, bh, ba)
            if not is_home:
                _dist_sec = {-d: v for d, v in _dist_sec.items()}
            p_main = triple[0]
            p_sec = _settle_dist(_dist_sec, line)[0]
            is_quarter = (abs(line * 4.0) % 2 == 1)
            tags = ["HOME_MORE_CARDS"] if (is_home and line <= 0) else (
                ["AWAY_MORE_CARDS"] if (not is_home and line <= 0) else [])
            market_group = "CARDS_HDC"
        elif sub_type in ("CARDS_1X2", "CARD_1X2", "1X2", "MOST_CARDS"):
            p_main = _eval_most_cards_1x2(g_main, side, bh, ba)
            p_sec = _eval_most_cards_1x2(g_sec, side, bh, ba)
            triple = (p_main, 0.0, 1.0 - p_main)
            tags = ["HOME_MORE_CARDS"] if side == "HOME" else (
                ["AWAY_MORE_CARDS"] if side == "AWAY" else [])
            market_group = "CARDS_1X2"
        else:
            continue
        opening = _num(m, "opening_odds")
        candidates.append({
            # market_group tách theo sub-type để select_top_picks không
            # chặn oan Tài thẻ FT + Chấp thẻ FT như cùng một thị trường.
            "market_group": market_group,
            "market_family": "CARDS",
            "period": period,
            "selection": m.get("selection_name",
                               f"Cards {side} {line} ({period})"),
            "odds": float(m.get("odds", 1.0)),
            "opposite_odds": [float(x) for x in m.get("opposite_odds", [])],
            # Thiếu opening odds thật thì None, không bịa odds ổn định.
            "opening_odds": opening,
            "bookmaker": m.get("bookmaker"), "provider": m.get("provider"),
            "source": m.get("source"),
            "previous_odd": _num(m, "previous_odd"),
            "is_main_line": m.get("is_main_line"),
            "dist_from_main": _num(m, "dist_from_main"),
            "overround": _num(m, "overround"),
            "consensus_books": m.get("consensus_books"),
            # p_calibrated giữ tên contract BetCandidate; giá trị là xác
            # suất model thô, calibration alpha nằm ở ranker/devig.
            "p_calibrated": round(_clamp(p_main, 0.001, 0.999), 4),
            "p_raw_model": round(_clamp(p_main, 0.001, 0.999), 4),
            "p_win": round(triple[0], 4), "p_push": round(triple[1], 4),
            "p_lose": round(triple[2], 4),
            "w_raw": round(triple[0] + 0.5 * triple[1], 4),
            "side": side.lower(), "line": line, "engine": "cards",
            "p_secondary_model": round(_clamp(p_sec, 0.001, 0.999), 4),
            "phase": phase,
            "has_lineup": has_lineup,
            "lineup_shock": lineup_shock,
            "context_matched": mu_info["context_hot"],
            "is_quarter_line": is_quarter,
            "conflict_tags": tags,
        })

    _total = mu_h_ft + mu_a_ft
    _ref_mult = mu_info.get("ref_mult", 1.0)
    _script = "%s+%s" % (
        "strict_ref" if _ref_mult >= 1.08 else
        "lenient_ref" if _ref_mult <= 0.93 else "normal_ref",
        "high_cards" if _total >= 4.8 else
        "low_cards" if _total <= 3.4 else "mid_cards")
    if c.get("derby"):
        _script += "+derby"
    return {
        "engine": "cards_engine",
        "script_tag": _script,
        "model_mode": model_mode,
        "notes": notes,
        "mu": {
            "home_ft": round(mu_h_ft, 3),
            "away_ft": round(mu_a_ft, 3),
            "total_ft": round(mu_h_ft + mu_a_ft, 3),
            "home_h1": round(mu_h_ft * h1_share, 3),
            "away_h1": round(mu_a_ft * h1_share, 3),
            "total_h1": round((mu_h_ft + mu_a_ft) * h1_share, 3),
            "home_h2": round(mu_h_ft * h2_share, 3),
            "away_h2": round(mu_a_ft * h2_share, 3),
            "total_h2": round((mu_h_ft + mu_a_ft) * h2_share, 3),
        },
        "probabilities": summary_probs,
        "candidates": candidates,
        "_grids": grids,
        "_mu_info": mu_info,
        "_phase": phase,
        "_h1_share": h1_share,
        "_ht_cards": (ht_h_cards, ht_a_cards),
        "_live_missing": live_missing,
        "live_missing": live_missing,
    }


def run_cards_engine(ctx: Any,
                     odds_feed: Optional[List[Dict[str, Any]]] = None,
                     lgb_model_path: Optional[str] = None,
                     lgb_schema_path: Optional[str] = None
                     ) -> Dict[str, Any]:
    """Xác suất thị trường thẻ (CARDS_OU/HDC/1X2) ở H1 & FT.

    Trả dict {engine, model_mode, notes, mu, probabilities, candidates};
    candidates tương thích BetCandidate/select_top_picks."""
    result = _run_cards_engine_impl(ctx, odds_feed, lgb_model_path,
                                    lgb_schema_path)
    return {k: v for k, v in result.items() if not k.startswith("_")}


# ==============================================================================
# INTERFACE DÙNG CHUNG VỚI GOALS/CORNERS (PIPELINE/RANKER)
# ==============================================================================

@dataclass
class CardsForecast:
    engine: str = ENGINE
    model_mode: str = "statistical_poisson"
    script_tag: str = "normal_ref+mid_cards"
    phase: str = "EARLY"
    mu_home_ft: float = 0.0
    mu_away_ft: float = 0.0
    mu_home_h1: float = 0.0
    mu_away_h1: float = 0.0
    mu_home_remaining: float = 0.0
    mu_away_remaining: float = 0.0
    h1_card_share: float = 0.44
    referee_factor: float = 1.0
    matrix_ft: List[List[float]] = field(default_factory=list)
    matrix_h1: List[List[float]] = field(default_factory=list)
    data_quality: float = 0.0
    notes: List[str] = field(default_factory=list)
    live_missing: List[str] = field(default_factory=list)
    _grids: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def second_half_share(self) -> float:
        return 1.0 - self.h1_card_share

    def _grid(self, period: str):
        p = str(period).upper()
        if p in ("H1", "1H", "FIRST_HALF"):
            p = "H1"
        elif p in ("FT", "FULL_TIME", "MATCH"):
            p = "FT"
        else:
            raise ValueError(f"period must be H1 or FT, got {period!r}")
        if p not in self._grids:
            raise ValueError(f"period {p} da chot o pha {self.phase}")
        return self._grids[p]

    def prob_ou(self, line: float = 4.5, period: str = "FT",
                side: str = "over") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        dist = _total_dist(grid, bh + ba)
        over = _settle_dist(dist, -float(line))
        if side.lower() in ("over", "o", "tai"):
            return over
        if side.lower() in ("under", "u", "xiu"):
            return (over[2], over[1], over[0])
        raise ValueError(f"side must be over/under, got {side!r}")

    def prob_hdc(self, side: str = "home", line: float = 0.0,
                 period: str = "FT") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        dist = _diff_dist(grid, bh, ba)
        if side.lower() in ("away", "2", "a"):
            dist = {-d: p for d, p in dist.items()}
        elif side.lower() not in ("home", "1", "h"):
            raise ValueError(f"side must be home/away, got {side!r}")
        return _settle_dist(dist, float(line))

    def prob_1x2(self, selection: str = "home",
                 period: str = "FT") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        dist = _diff_dist(grid, bh, ba)
        sel = selection.lower()
        if sel in ("home", "1", "h"):
            pw = sum(p for d, p in dist.items() if d > 0)
        elif sel in ("away", "2", "a"):
            pw = sum(p for d, p in dist.items() if d < 0)
        elif sel in ("draw", "x", "d"):
            pw = dist.get(0, 0.0)
        else:
            raise ValueError(
                f"selection must be home/draw/away, got {selection!r}")
        return (pw, 0.0, 1.0 - pw)

    def prob_team_total(self, side: str, line: float, period: str = "FT",
                        over_under: str = "over") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        dist: Dict[int, float] = {}
        for i, row in enumerate(grid):
            for j, p in enumerate(row):
                v = bh + i if side.lower() in ("home", "1", "h") else ba + j
                dist[v] = dist.get(v, 0.0) + p
        over = _settle_dist(dist, -float(line))
        return over if over_under.lower() == "over" \
            else (over[2], over[1], over[0])

    def candidates(self, lines: Optional[dict] = None) -> List[dict]:
        lines = lines or {}
        out: List[dict] = []

        def add(market, period, selection, line, triple, secondary):
            mu_h = self.mu_home_h1 if period == "H1" else self.mu_home_ft
            mu_a = self.mu_away_h1 if period == "H1" else self.mu_away_ft
            out.append({
                "engine": self.engine, "script_tag": self.script_tag,
                "market": market, "period": period, "selection": selection,
                "line": line, "p_win": triple[0], "p_push": triple[1],
                "p_lose": triple[2], "p_raw_win": triple[0],
                "p_raw_push": triple[1], "p_raw_lose": triple[2],
                "p_secondary_win": secondary[0],
                "fair_odds": (math.inf if triple[0] <= 0
                              else 1.0 + triple[2] / triple[0]),
                "mu_home": mu_h, "mu_away": mu_a,
            })

        for period in ("FT", "H1"):
            if period not in self._grids:
                continue
            grid, grid_sec, bh, ba, exp_h, exp_a = self._grids[period]
            diff, total = exp_h - exp_a, exp_h + exp_a
            for sel in ("home", "draw", "away"):
                add("CARD_1X2", period, sel, None,
                    self.prob_1x2(sel, period),
                    ( _eval_most_cards_1x2(
                        grid_sec, sel.upper(), bh, ba), 0.0, 0.0))
            hdc_lines = lines.get(f"hdc_{period.lower()}") or [
                round((-diff + d) * 2) / 2
                for d in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)]
            for line in hdc_lines:
                add("CARD_HDC", period, "home", line,
                    self.prob_hdc("home", line, period),
                    (_eval_handicap(grid_sec, line, True, bh, ba), 0.0, 0.0))
                add("CARD_HDC", period, "away", -line,
                    self.prob_hdc("away", -line, period),
                    (_eval_handicap(grid_sec, -line, False, bh, ba), 0.0, 0.0))
            ou_lines = lines.get(f"ou_{period.lower()}") or [
                round((total + d) * 2) / 2
                for d in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)]
            for line in ou_lines:
                if line < 0.5:
                    continue
                add("CARD_OU", period, "over", line,
                    self.prob_ou(line, period, "over"),
                    (_eval_over_under(grid_sec, line, True, bh + ba), 0.0, 0.0))
                add("CARD_OU", period, "under", line,
                    self.prob_ou(line, period, "under"),
                    (_eval_over_under(grid_sec, line, False, bh + ba), 0.0, 0.0))
            for side, mu in (("home", exp_h), ("away", exp_a)):
                line = round(mu * 2) / 2
                sec_dist: Dict[int, float] = {}
                for i, row in enumerate(grid_sec):
                    for j, p in enumerate(row):
                        v = bh + i if side == "home" else ba + j
                        sec_dist[v] = sec_dist.get(v, 0.0) + p
                sec_over = _settle_dist(sec_dist, -line)
                add("CARD_TEAM_OU", period, f"{side}_over", line,
                    self.prob_team_total(side, line, period, "over"),
                    sec_over)
                add("CARD_TEAM_OU", period, f"{side}_under", line,
                    self.prob_team_total(side, line, period, "under"),
                    (sec_over[2], sec_over[1], sec_over[0]))
        return out


def forecast(ctx) -> CardsForecast:
    """CardsForecast từ ctx dict/dataclass, dùng chung pipeline/ranker."""
    c = _to_dict(ctx)
    result = _run_cards_engine_impl(
        c, lgb_model_path=c.get("lgbm_model_path"),
        lgb_schema_path=c.get("lgbm_schema_path"))
    grids = result["_grids"]
    mu_info = result["_mu_info"]
    phase = result["_phase"]
    h1_share = result["_h1_share"]

    if "FT" in grids:
        _, _, bh, ba, exp_h_ft, exp_a_ft = grids["FT"]
        rem_h, rem_a = exp_h_ft - bh, exp_a_ft - ba
    else:  # fail-closed HT/IN_PLAY thiếu dữ kiện
        exp_h_ft, exp_a_ft = result["mu"]["home_ft"], result["mu"]["away_ft"]
        rem_h = rem_a = 0.0
    if "H1" in grids:
        _, _, _, _, exp_h_h1, exp_a_h1 = grids["H1"]
    else:
        ht_h, ht_a = result["_ht_cards"]
        exp_h_h1 = float(ht_h) if ht_h is not None else None
        exp_a_h1 = float(ht_a) if ht_a is not None else None

    total = exp_h_ft + exp_a_ft
    ref_mult = mu_info["ref_mult"]
    ref_tag = "strict_ref" if ref_mult >= 1.08 else \
        "lenient_ref" if ref_mult <= 0.93 else "normal_ref"
    total_tag = "high_cards" if total >= 4.8 else \
        "low_cards" if total <= 3.4 else "mid_cards"
    script_tag = f"{ref_tag}+{total_tag}" + ("+derby" if c.get("derby") else "")

    quality = mu_info["layers_present"] / 6.0
    if mu_info["ref_n"] > 0:
        quality = min(1.0, quality + 0.1)

    return CardsForecast(
        model_mode=result["model_mode"], script_tag=script_tag, phase=phase,
        mu_home_ft=exp_h_ft, mu_away_ft=exp_a_ft,
        mu_home_h1=exp_h_h1, mu_away_h1=exp_a_h1,
        mu_home_remaining=rem_h, mu_away_remaining=rem_a,
        h1_card_share=h1_share, referee_factor=ref_mult,
        matrix_ft=grids["FT"][0] if "FT" in grids else [],
        matrix_h1=grids["H1"][0] if "H1" in grids else [],
        data_quality=quality, notes=result["notes"],
        live_missing=list(result.get("_live_missing") or []),
        _grids=grids)


__all__ = ["ENGINE", "CardsForecast", "forecast", "poisson_pmf",
           "run_cards_engine", "cards_lgb_features", "CARDS_LGB_FEATURES"]


if __name__ == "__main__":
    sample_ctx = {
        "phase": "HALF_TIME",
        "league": {"home_cards": 1.85, "away_cards": 2.05, "fouls": 11.0},
        "home": {
            "season": {"cf": 1.9, "ca": 2.0, "ff": 11.5, "fa": 10.8, "n": 22},
            "venue": {"cf": 1.8, "ca": 2.2, "ff": 11.2, "fa": 11.4, "n": 11},
            "recent": {"cf": 2.2, "ca": 2.1, "ff": 12.4, "fa": 11.0, "n": 5},
            "possession": 55.0, "ppda": 8.8, "xi_card_risk": 0.72,
        },
        "away": {
            "season": {"cf": 2.3, "ca": 1.8, "ff": 12.6, "fa": 10.2, "n": 22},
            "venue": {"cf": 2.5, "ca": 1.7, "ff": 13.1, "fa": 9.8, "n": 11},
            "recent": {"cf": 2.6, "ca": 1.9, "ff": 13.5, "fa": 10.0, "n": 5},
            "possession": 45.0, "ppda": 11.2, "xi_card_risk": 0.80,
        },
        "referee": {"avg_cards": 4.6, "avg_fouls": 24.0, "n": 18},
        "derby": True, "importance": 0.85,
        "h2h": {"home_cf": 2.4, "away_cf": 2.8, "n": 6},
        "market": {"total_cards_line": 5.5, "card_hdc_line": 0.5},
        "live": {"minute": 45, "home_score": 0, "away_score": 1,
                 "home_cards": 1, "away_cards": 2,
                 "ht_home_cards": 1, "ht_away_cards": 2,
                 "home_fouls": 7, "away_fouls": 9},
        "h1_card_share": 0.44,
    }
    sample_odds = [
        {"market_group": "CARDS", "sub_type": "CARDS_OU", "period": "FT",
         "side": "OVER", "line": 5.5, "selection_name": "Tài Thẻ 5.5 Cả Trận",
         "odds": 1.90, "opposite_odds": [1.90], "opening_odds": 1.98},
        {"market_group": "CARDS", "sub_type": "CARDS_HDC", "period": "FT",
         "side": "AWAY", "line": -0.5,
         "selection_name": "Đội khách chấp thẻ -0.5 FT",
         "odds": 1.85, "opposite_odds": [1.95], "opening_odds": 1.92},
    ]
    res = run_cards_engine(sample_ctx, sample_odds)
    print(json.dumps(res, ensure_ascii=False, indent=2))
