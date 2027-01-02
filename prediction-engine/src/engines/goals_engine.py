"""Goals engine: Dixon-Coles Bivariate Poisson -> 1X2 / HDC / OU / BTTS (H1 & FT).

Bản Sếp gửi 22:59 01/01/2027, đã sửa smart quotes. Engine độc lập:
chỉ đọc dữ liệu bàn thắng/xG/xGA, Elo, Lineup Shock, thời tiết, H2H
và diễn biến tỷ số/xG/thẻ đỏ live trong ctx; không đọc output của
corners/cards engine.

LightGBM là hook tùy chọn: chỉ chạy khi có thư viện lightgbm + file
model + schema khớp feature (ctx lgbm_model_path/lgbm_schema_path
hoặc env MUSE_GOALS_LGB_MODEL / MUSE_GOALS_LGB_SCHEMA). Thiếu bất kỳ
phần nào thì chạy statistical Dixon-Coles và ghi rõ trong
notes/model_mode — không bịa đã train.

Interface dùng chung với corners/cards (pipeline/ranker):
    ENGINE = "goals"
    forecast(ctx) -> GoalsForecast (mu_*, prob_* -> (win, push, lose),
                                    candidates(), script_tag, notes)
Interface code Sếp gửi:
    run_goals_engine(ctx, odds_feed=None, ...) -> dict
        {engine, model_mode, notes, mu, probabilities, candidates}
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import lightgbm as lgb  # type: ignore

    _HAS_LGB = True
except Exception:  # ImportError hoặc lỗi binary khi load
    lgb = None
    _HAS_LGB = False

ENGINE = "goals"
ProbTriple = Tuple[float, float, float]

_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(_ENGINE_DIR)),
                           "models")
DEFAULT_LGB_SCHEMA = os.path.join(_MODELS_DIR, "goals_lgb_schema.json")

# Feature LightGBM dung chung train (tools/train_lgb.py) va inference.
GOALS_LGB_FEATURES = [
    "mu_h_stat", "mu_a_stat", "mu_h_base", "mu_a_base",
    "h_att", "h_def", "a_att", "a_def",
    "league_home_goals", "league_away_goals",
    "h_shots_for", "a_shots_for", "h_shots_against", "a_shots_against",
    "elo_diff", "h_possession", "a_possession", "h_ppda", "a_ppda",
    "max_shock", "weather_mult", "h2h_n", "sample_n", "season_n_min",
]


# ==============================================================================
# CÁC HÀM TOÁN HỌC & XỬ LÝ KÈO BÀN THẮNG (STDLIB ONLY)
# ==============================================================================

def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(val, hi))


def _num(d: Dict[str, Any], *keys: str) -> Optional[float]:
    """Số thật đầu tiên trong keys; None nếu thiếu/không phải số.

    Không dùng `or default` vì 0.0 là giá trị thật (shock 0, gió 0,
    xG H1 bằng 0) và không được biến thành mặc định.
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
    return math.exp(k * math.log(mu) - mu - math.lgamma(k + 1))


def _build_dixon_coles_grid(mu_h: float, mu_a: float,
                            max_goals: int = 9,
                            rho: float = -0.085) -> List[List[float]]:
    """Ma trận xác suất tỷ số P(H=i, A=j) với hiệu chỉnh Dixon-Coles
    cho các tỷ số thấp (0-0, 1-0, 0-1, 1-1)."""
    grid = [[0.0] * (max_goals + 1) for _ in range(max_goals + 1)]
    total_p = 0.0

    for i in range(max_goals + 1):
        ph = _poisson_pmf(i, mu_h)
        for j in range(max_goals + 1):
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


def score_matrix(lam_home: float, lam_away: float,
                 rho: float = -0.085) -> List[List[float]]:
    """Ma trận tỷ số Dixon-Coles; matrix[h][a], tổng bằng 1."""
    return _build_dixon_coles_grid(lam_home, lam_away, max_goals=12, rho=rho)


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
    """Xác suất thắng hiệu dụng Tài/Xỉu bàn thắng (hòa tiền tính nửa,
    hỗ trợ cả kèo 0.25 và 0.75)."""
    win, push, lose = _settle_dist(_total_dist(grid, base_total), -line)
    if not is_over:
        win, lose = lose, win
    return win + 0.5 * push


def _eval_handicap(grid, line: float, is_home: bool,
                   base_h: int = 0, base_a: int = 0) -> float:
    """Xác suất thắng hiệu dụng kèo chấp châu Á HDC (hòa tiền tính
    nửa, hỗ trợ cả kèo 0.25 và 0.75)."""
    dist = _diff_dist(grid, base_h, base_a)
    if not is_home:
        dist = {-d: p for d, p in dist.items()}
    win, push, _ = _settle_dist(dist, line)
    return win + 0.5 * push


def _eval_1x2(grid, side: str, base_h: int = 0, base_a: int = 0) -> float:
    """Xác suất 1X2 (HOME / DRAW / AWAY)."""
    dist = _diff_dist(grid, base_h, base_a)
    if side == "HOME":
        return sum(p for d, p in dist.items() if d > 0)
    if side == "AWAY":
        return sum(p for d, p in dist.items() if d < 0)
    return dist.get(0, 0.0)


def _eval_btts(grid, is_yes: bool, base_h: int = 0, base_a: int = 0) -> float:
    """Xác suất hai đội cùng ghi bàn (BTTS: YES / NO)."""
    prob = 0.0
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            both = (base_h + i > 0) and (base_a + j > 0)
            if (is_yes and both) or (not is_yes and not both):
                prob += p
    return prob


# ==============================================================================
# TỔNG HỢP LAYER THỐNG KÊ & TÍNH MU ĐỘC LẬP CHO BÀN THẮNG
# ==============================================================================

def _layer_att_def(layer: Dict[str, Any]) -> Tuple[Optional[float],
                                                   Optional[float]]:
    """(tấn công, phòng ngự) của một layer: 70% xG/xGA + 30% bàn
    thắng/thua khi có cả hai; thiếu một phía thì dùng phía còn lại,
    không lấp bằng trung bình giải rồi tính như dữ kiện thật."""
    gf = _num(layer, "gf", "goals_for", "for")
    xgf = _num(layer, "xgf", "xg_for", "xg")
    ga = _num(layer, "ga", "goals_against", "against")
    xga = _num(layer, "xga", "xg_against")
    # xG estimated (tu SOT/big chances) chi trong so 35%, khong
    # huong 70% nhu xG that.
    w_att = 0.35 if (layer.get("xgf_estimated")
                     or layer.get("xg_estimated")) else 0.70
    w_def = 0.35 if (layer.get("xga_estimated")
                     or layer.get("xg_estimated")) else 0.70
    if gf is not None and xgf is not None:
        att: Optional[float] = w_att * xgf + (1 - w_att) * gf
    else:
        att = xgf if xgf is not None else gf
    if ga is not None and xga is not None:
        dfn: Optional[float] = w_def * xga + (1 - w_def) * ga
    else:
        dfn = xga if xga is not None else ga
    return att, dfn


def _blend_team_goal_layers(team_data: Dict[str, Any], default_gf: float,
                            default_ga: float
                            ) -> Tuple[float, float, int, int]:
    """Trộn 3 lớp (season, venue, recent), làm mượt Bayesian theo n.

    Ưu tiên 70% xG/xGA + 30% bàn thắng/thua thực tế. Lớp season co
    về trung bình giải; venue/recent co về rate season của chính đội
    đó (co về trung bình giải pha loãng tín hiệu sân thật). Tấn công
    và phòng ngự trộn riêng trên các lớp thật có chỉ số đó.

    Trả về (att, def, total_n, số lớp có dữ kiện).
    """
    layer_weights = [("season", 0.35, 12.0), ("venue", 0.35, 6.0),
                     ("recent", 0.30, 5.0)]
    default_n = {"season": 15.0, "venue": 8.0, "recent": 10.0}

    season = _to_dict(team_data.get("season"))
    season_att, season_def = _layer_att_def(season)
    season_n = _num(season, "n", "matches", "sample")
    prior_att, prior_def = default_gf, default_ga
    if season_n is not None and season_n > 0:
        shrink_s = season_n / (season_n + 12.0)
        if season_att is not None:
            prior_att = shrink_s * season_att + (1.0 - shrink_s) * default_gf
        if season_def is not None:
            prior_def = shrink_s * season_def + (1.0 - shrink_s) * default_ga

    att_num = att_w = def_num = def_w = 0.0
    total_n = 0
    layers_present = 0
    for name, base_w, prior_k in layer_weights:
        layer = _to_dict(team_data.get(name))
        att, dfn = _layer_att_def(layer)
        if att is None and dfn is None:
            continue
        n = _num(layer, "n", "matches", "sample")
        if n is None or n <= 0:
            n = default_n[name]
        total_n += int(n)
        layers_present += 1
        shrink = n / (n + prior_k)
        w = base_w * (0.4 + 0.6 * shrink)
        if att is not None:
            prior = default_gf if name == "season" else prior_att
            att_num += w * (shrink * att + (1.0 - shrink) * prior)
            att_w += w
        if dfn is not None:
            prior = default_ga if name == "season" else prior_def
            def_num += w * (shrink * dfn + (1.0 - shrink) * prior)
            def_w += w

    att_blend = att_num / att_w if att_w > 0 else default_gf
    def_blend = def_num / def_w if def_w > 0 else default_ga
    return att_blend, def_blend, total_n, layers_present


def _shock(team: Dict[str, Any], *keys: str) -> Optional[float]:
    v = _num(team, *keys)
    if v is None:
        generic = _num(team, "missing_quality")
        v = 0.5 * generic if generic is not None else None
    return _clamp(v, 0.0, 0.6) if v is not None else None


def _compute_goal_mu(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Bàn thắng kỳ vọng (mu_home_ft, mu_away_ft) độc lập từ
    xG/xGA, Elo, Lineup Shock, thời tiết và đối đầu H2H."""
    notes: List[str] = []
    league = _to_dict(ctx.get("league"))
    lg_home_g = _num(league, "home_goals", "home_avg")
    if lg_home_g is None:
        lg_home_g = _num(ctx, "league_home_goals")
    if lg_home_g is None or lg_home_g <= 0:
        lg_home_g = 1.50
    lg_away_g = _num(league, "away_goals", "away_avg")
    if lg_away_g is None:
        lg_away_g = _num(ctx, "league_away_goals")
    if lg_away_g is None or lg_away_g <= 0:
        lg_away_g = 1.20

    home = _to_dict(ctx.get("home"))
    away = _to_dict(ctx.get("away"))

    h_att, h_def, h_n, h_layers = _blend_team_goal_layers(
        home, lg_home_g, lg_away_g)
    a_att, a_def, a_n, a_layers = _blend_team_goal_layers(
        away, lg_away_g, lg_home_g)
    if h_layers == 0:
        notes.append("thieu du lieu ban thang/xG doi nha: "
                     "dung trung binh giai")
    if a_layers == 0:
        notes.append("thieu du lieu ban thang/xG doi khach: "
                     "dung trung binh giai")
    for _side, _team in (("nha", home), ("khach", away)):
        if any(isinstance(_team.get(k), dict) and (
                _team[k].get("xg_estimated")
                or _team[k].get("xgf_estimated")
                or _team[k].get("xga_estimated"))
               for k in ("season", "venue", "recent")):
            notes.append(f"xG doi {_side} la estimated tu "
                         "shots_on_target/big_chances, khong phai xG that")

    # 1. Mô hình tấn công - phòng ngự chuẩn hóa theo trung bình giải
    raw_h = (h_att / max(0.3, lg_home_g)) * (a_def / max(0.3, lg_home_g)) \
        * lg_home_g
    raw_a = (a_att / max(0.3, lg_away_g)) * (h_def / max(0.3, lg_away_g)) \
        * lg_away_g

    # 2. Chênh lệch sức mạnh Elo (chỉ khi có cả hai đội)
    elo_ctx = _to_dict(ctx.get("elo"))
    h_elo = _num(home, "elo")
    if h_elo is None:
        h_elo = _num(elo_ctx, "home")
    a_elo = _num(away, "elo")
    if a_elo is None:
        a_elo = _num(elo_ctx, "away")
    elo_diff: Optional[float] = None
    if h_elo is not None and a_elo is not None:
        elo_diff = _clamp(h_elo - a_elo, -500.0, 500.0)
        elo_mult = _clamp(1.0 + elo_diff / 1400.0, 0.72, 1.35)
        raw_h *= elo_mult
        raw_a /= elo_mult
    else:
        notes.append("thieu Elo")

    # 3. Lineup Shock: thiếu tiền đạo chủ lực giảm công, thiếu trung
    # vệ tăng thủng lưới. Thiếu dữ kiện thì ghi rõ, không coi shock=0.
    phase = _phase(ctx.get("phase"))
    shock_weight = 1.0 if phase in ("LINEUP_CONFIRMED", "IN_PLAY",
                                    "HALF_TIME") else 0.45
    h_att_shock = _shock(home, "att_shock", "attack_shock",
                         "attack_missing_quality", "lineup_shock")
    h_def_shock = _shock(home, "def_shock", "defence_shock",
                         "defense_shock", "defence_missing_quality",
                         "defense_missing_quality")
    a_att_shock = _shock(away, "att_shock", "attack_shock",
                         "attack_missing_quality", "lineup_shock")
    a_def_shock = _shock(away, "def_shock", "defence_shock",
                         "defense_shock", "defence_missing_quality",
                         "defense_missing_quality")
    shocks = [s for s in (h_att_shock, h_def_shock, a_att_shock,
                          a_def_shock) if s is not None]
    shock_known = bool(shocks)
    if not shock_known:
        notes.append("thieu thong tin XI/chan thuong (lineup shock)")
    raw_h *= (1.0 - 0.35 * shock_weight * (h_att_shock or 0.0)) \
        * (1.0 + 0.25 * shock_weight * (a_def_shock or 0.0))
    raw_a *= (1.0 - 0.35 * shock_weight * (a_att_shock or 0.0)) \
        * (1.0 + 0.25 * shock_weight * (h_def_shock or 0.0))

    # 3b. Thể lực: nghỉ <=3 ngày (rest_days đếm MỌI giải kể cả cúp/
    # giao hữu, derived.rest_detail) giảm nhẹ mu đội đó. Thiếu
    # rest_days -> factor 1.0 trung tính, không phạt oan.
    def _fatigue(team):
        rest = _num(team, "rest_days")
        if rest is None:
            return 1.0, None
        if rest <= 1:
            return 0.95, rest
        if rest <= 2:
            return 0.965, rest
        if rest <= 3:
            return 0.98, rest
        return 1.0, rest

    h_fatigue, h_rest = _fatigue(home)
    a_fatigue, a_rest = _fatigue(away)
    # Không nhân vào raw ở đây: fatigue áp ở mu cuối sau blend
    # LightGBM (_run_goals_engine_impl) để hybrid không pha loãng.
    if h_rest is not None and h_rest <= 3:
        notes.append(f"doi nha nghi {h_rest} ngay (moi giai): "
                     f"fatigue x{h_fatigue}")
    if a_rest is not None and a_rest <= 3:
        notes.append(f"doi khach nghi {a_rest} ngay (moi giai): "
                     f"fatigue x{a_fatigue}")

    # 4. Thời tiết khắc nghiệt giảm nhẹ nhịp phối hợp
    weather = _to_dict(ctx.get("weather"))
    weather_mult = _num(weather, "goal_factor")
    if weather_mult is None:
        wind_kmh = _num(weather, "wind_kmh", "windKmh") or 0.0
        rain_mm = _num(weather, "rain_mm") or 0.0
        condition = str(weather.get("condition") or "").lower()
        heavy_rain = bool(weather.get("heavy_rain")) \
            or "heavy rain" in condition or rain_mm >= 10.0
        weather_mult = 0.94 if (heavy_rain or wind_kmh >= 28.0) else 1.0
    weather_mult = _clamp(weather_mult, 0.85, 1.05)

    # 5. Đối đầu trực tiếp (H2H)
    h2h = _to_dict(ctx.get("h2h"))
    h2h_n = _num(h2h, "n", "matches") or 0.0
    h2h_home = _num(h2h, "home_gf")
    h2h_away = _num(h2h, "away_gf")
    if h2h_n >= 3 and (h2h_home is not None or h2h_away is not None):
        h2h_w = min(0.12, h2h_n * 0.02)
        if h2h_home is not None:
            raw_h = (1.0 - h2h_w) * raw_h + h2h_w * h2h_home
        if h2h_away is not None:
            raw_a = (1.0 - h2h_w) * raw_a + h2h_w * h2h_away
    else:
        notes.append("thieu H2H")

    mu_h_ft = _clamp(raw_h * weather_mult, 0.20, 4.8)
    mu_a_ft = _clamp(raw_a * weather_mult, 0.15, 4.5)

    # Model đối chiếu: pure xG/xGA, không Elo/Shock/thời tiết/H2H
    mu_h_base = _clamp(0.55 * h_att + 0.45 * a_def, 0.20, 4.8)
    mu_a_base = _clamp(0.55 * a_att + 0.45 * h_def, 0.15, 4.5)

    # Sanity với mốc Tài xỉu nhà cái: ghi rõ, không đuổi theo giá
    market = _to_dict(ctx.get("market"))
    mkt_line = _num(market, "total_goals_line", "ou_line")
    if mkt_line is not None and abs((mu_h_ft + mu_a_ft) - mkt_line) > 0.75:
        notes.append(
            f"sanity: mu tong ban {mu_h_ft + mu_a_ft:.2f} lech moc nha cai "
            f"{mkt_line} >0.75 -> kiem tra thong tin thieu truoc khi tin model")

    max_shock = max(shocks) if shocks else 0.0
    season_n_min = min(
        _num(_to_dict(home.get("season")), "n", "matches", "sample") or 0.0,
        _num(_to_dict(away.get("season")), "n", "matches", "sample") or 0.0)
    return {
        "mu_h_ft": mu_h_ft,
        "mu_a_ft": mu_a_ft,
        "mu_h_base": mu_h_base,
        "mu_a_base": mu_a_base,
        "max_shock": round(max_shock, 3),
        "shock_known": shock_known,
        "elo_diff": elo_diff,
        "rest_days_home": h_rest, "rest_days_away": a_rest,
        "fatigue_home": h_fatigue, "fatigue_away": a_fatigue,
        "weather_mult": round(weather_mult, 3),
        "sample_n": min(h_n, a_n),
        "season_n_min": season_n_min,
        "h_att": h_att, "h_def": h_def, "a_att": a_att, "a_def": a_def,
        "league_home_goals": lg_home_g, "league_away_goals": lg_away_g,
        "h_shots_for": _num(home, "shots_for", "shots"),
        "a_shots_for": _num(away, "shots_for", "shots"),
        "h_shots_against": _num(home, "shots_against"),
        "a_shots_against": _num(away, "shots_against"),
        "h_possession": _num(home, "possession"),
        "a_possession": _num(away, "possession"),
        "h_ppda": _num(home, "ppda"), "a_ppda": _num(away, "ppda"),
        "h2h_n": float(h2h_n),
        "layers_present": h_layers + a_layers,
        "notes": notes,
        "context_hot": (
            min(h_n, a_n) >= 8
            and shock_known and max_shock < 0.08
            and (abs(mu_h_ft - mu_a_ft) >= 0.65
                 or (mu_h_ft + mu_a_ft) >= 2.85
                 or (mu_h_ft + mu_a_ft) <= 2.05)
        ),
    }


# ==============================================================================
# OPTIONAL LIGHTGBM HOOK (CHỈ CHẠY KHI CÓ MODEL + SCHEMA HỢP LỆ)
# ==============================================================================


_BOOSTER_CACHE = {}


def _load_booster(path):
    """Cache booster theo (path, mtime) de khong doc lai file moi tran."""
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _BOOSTER_CACHE:
        _BOOSTER_CACHE.clear()
        _BOOSTER_CACHE[key] = lgb.Booster(model_file=path)
    return _BOOSTER_CACHE[key]


def goals_lgb_features(ctx: Dict[str, Any],
                       mu_info: Dict[str, Any]) -> Dict[str, float]:
    """Vector feature LightGBM tu ctx + mu statistical (train=inference).

    Thieu du kien thi gia tri trung tinh (possession 50, ppda 11,
    shots 12, elo_diff 0) nhu luc train tren nguon khong co chi so do;
    model khong split tren feature hang so luc train.
    """
    def _or(v, default):
        return float(v) if v is not None else default
    return {
        "mu_h_stat": mu_info["mu_h_ft"], "mu_a_stat": mu_info["mu_a_ft"],
        "mu_h_base": mu_info["mu_h_base"], "mu_a_base": mu_info["mu_a_base"],
        "h_att": mu_info["h_att"], "h_def": mu_info["h_def"],
        "a_att": mu_info["a_att"], "a_def": mu_info["a_def"],
        "league_home_goals": mu_info["league_home_goals"],
        "league_away_goals": mu_info["league_away_goals"],
        "h_shots_for": _or(mu_info.get("h_shots_for"), 12.0),
        "a_shots_for": _or(mu_info.get("a_shots_for"), 12.0),
        "h_shots_against": _or(mu_info.get("h_shots_against"), 12.0),
        "a_shots_against": _or(mu_info.get("a_shots_against"), 12.0),
        "elo_diff": _or(mu_info.get("elo_diff"), 0.0),
        "h_possession": _or(mu_info.get("h_possession"), 50.0),
        "a_possession": _or(mu_info.get("a_possession"), 50.0),
        "h_ppda": _or(mu_info.get("h_ppda"), 11.0),
        "a_ppda": _or(mu_info.get("a_ppda"), 11.0),
        "max_shock": mu_info["max_shock"],
        "weather_mult": mu_info["weather_mult"],
        "h2h_n": float(mu_info.get("h2h_n") or 0.0),
        "sample_n": float(mu_info["sample_n"]),
        "season_n_min": float(mu_info.get("season_n_min") or 0.0),
    }


def _try_lgb_adjustment(ctx, mu_info, model_path=None, schema_path=None):
    """LightGBM hybrid: mu = (1-w)*statistical + w*LightGBM.

    Chi kich hoat khi co du thu vien, file model, schema khop feature
    va mau mua du lon (season_n_min>=5, dung phan phoi luc train).
    Thieu bat ky phan nao thi tra nguyen statistical mu va ghi ro.
    Ho tro schema model_files {home, away} (tools/train_lgb.py) va
    model don (output tong hoac [mu_h, mu_a]) nhu hook cu.
    """
    notes: List[str] = []
    stat_h, stat_a = mu_info["mu_h_ft"], mu_info["mu_a_ft"]
    if float(mu_info.get("season_n_min") or 0) < 5:
        notes.append("LightGBM: mau mua <5 tran/doi -> statistical "
                     "engine (ngoai phan phoi train).")
        return stat_h, stat_a, "statistical_dixon_coles", notes
    model_path = (model_path or ctx.get("lgbm_model_path")
                  or ctx.get("lightgbm_model_path")
                  or os.environ.get("MUSE_GOALS_LGB_MODEL"))
    schema_path = (schema_path or ctx.get("lgbm_schema_path")
                   or ctx.get("lightgbm_schema_path")
                   or os.environ.get("MUSE_GOALS_LGB_SCHEMA")
                   or DEFAULT_LGB_SCHEMA)
    if not _HAS_LGB:
        notes.append("LightGBM not installed; statistical engine. "
                     "Cai bang: pip install -r requirements.txt")
        return stat_h, stat_a, "statistical_dixon_coles", notes
    if not schema_path or not os.path.isfile(schema_path):
        notes.append("LightGBM schema missing; statistical engine.")
        return stat_h, stat_a, "statistical_dixon_coles", notes
    try:
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        features: List[str] = schema.get("features", [])
        if features != GOALS_LGB_FEATURES:
            raise ValueError(
                "schema features khong khop GOALS_LGB_FEATURES "
                f"({len(features)} vs {len(GOALS_LGB_FEATURES)})")
        feature_map = goals_lgb_features(ctx, mu_info)
        row = [[feature_map[k] for k in features]]
        schema_dir = os.path.dirname(os.path.abspath(schema_path))

        def _path(p):
            return p if os.path.isabs(p) else os.path.join(schema_dir, p)

        model_files = schema.get("model_files") or {}
        if model_path:
            preds = _load_booster(str(model_path)).predict(row)[0]
            if hasattr(preds, "__len__") and not isinstance(preds, str) \
                    and len(preds) >= 2:
                lgb_h = _clamp(float(preds[0]), 0.15, 5.0)
                lgb_a = _clamp(float(preds[1]), 0.1, 4.5)
            else:
                tot = _clamp(float(preds), 0.25, 9.5)
                share_h = stat_h / max(0.1, stat_h + stat_a)
                lgb_h, lgb_a = tot * share_h, tot * (1.0 - share_h)
            used = os.path.basename(str(model_path))
        elif model_files.get("home") and model_files.get("away"):
            home_path, away_path = _path(model_files["home"]), \
                _path(model_files["away"])
            if not (os.path.isfile(home_path)
                    and os.path.isfile(away_path)):
                notes.append(
                    "LightGBM model files missing "
                    f"({model_files['home']}, {model_files['away']}); "
                    "statistical engine. Train: python3 "
                    "tools/train_lgb.py --engine goals")
                return stat_h, stat_a, "statistical_dixon_coles", notes
            lgb_h = _clamp(float(_load_booster(home_path)
                                 .predict(row)[0]), 0.15, 5.0)
            lgb_a = _clamp(float(_load_booster(away_path)
                                 .predict(row)[0]), 0.1, 4.5)
            used = f"{model_files['home']}+{model_files['away']}"
        else:
            notes.append("LightGBM schema khong co model_files; "
                         "statistical engine.")
            return stat_h, stat_a, "statistical_dixon_coles", notes

        weight = _clamp(float(schema.get("blend_weight", 0.35)), 0.0, 0.6)
        adj_h = _clamp((1.0 - weight) * stat_h + weight * lgb_h,
                       0.15, 5.0)
        adj_a = _clamp((1.0 - weight) * stat_a + weight * lgb_a,
                       0.1, 4.5)
        notes.append(
            f"Hybrid + LightGBM ({used}, blend_weight={weight:.2f}, "
            f"lgb_mu={lgb_h:.2f}-{lgb_a:.2f}, "
            f"stat_mu={stat_h:.2f}-{stat_a:.2f}).")
        return adj_h, adj_a, "hybrid_dixon_coles_lgb", notes
    except Exception as exc:
        notes.append(f"LightGBM skipped ({exc}); statistical engine.")
        return stat_h, stat_a, "statistical_dixon_coles", notes


# ==============================================================================
# HÀM CHÍNH: SINH XÁC SUẤT & DANH SÁCH CANDIDATE CHO BÀN THẮNG (H1 & FT)
# ==============================================================================

def _run_goals_engine_impl(ctx, odds_feed=None, lgb_model_path=None,
                           lgb_schema_path=None) -> Dict[str, Any]:
    c = _to_dict(ctx)
    phase = _phase(c.get("phase"))
    if phase not in ("EARLY", "LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME"):
        phase = "EARLY"
    h1_share = _clamp(_num(c, "h1_goal_share") or 0.44, 0.34, 0.52)
    h2_share = 1.0 - h1_share
    rho = _num(c, "rho")
    rho = _clamp(rho if rho is not None else -0.085, -0.25, 0.05)
    mu_info = _compute_goal_mu(c)
    mu_h_ft, mu_a_ft, model_mode, lgb_notes = _try_lgb_adjustment(
        c, mu_info, lgb_model_path, lgb_schema_path)
    # Fatigue nghỉ <=3 ngày áp mu cuối (sau hybrid LightGBM).
    mu_h_ft = _clamp(mu_h_ft * mu_info.get("fatigue_home", 1.0),
                     0.15, 5.0)
    mu_a_ft = _clamp(mu_a_ft * mu_info.get("fatigue_away", 1.0),
                     0.1, 4.5)
    notes = list(mu_info["notes"]) + lgb_notes
    mu_h_sec, mu_a_sec = mu_info["mu_h_base"], mu_info["mu_a_base"]

    live = _to_dict(c.get("live"))
    minute_raw = _num(live, "minute")
    minute = int(minute_raw or 0)
    # Presence-aware (lane D P0-1): thiếu tỷ số live/HT là THIẾU, không
    # mặc định 0-0. HALF_TIME/IN_PLAY thiếu dữ kiện thật -> fail-closed
    # (không dựng grid, không candidate), lớp trên giữ kèo cũ SWR.
    cur_h_raw, cur_a_raw = _num(live, "home_score"), _num(live, "away_score")
    cur_h = int(cur_h_raw or 0)
    cur_a = int(cur_a_raw or 0)
    ht_h_raw = _num(live, "ht_home_score")
    ht_a_raw = _num(live, "ht_away_score")
    if phase == "HALF_TIME":
        # Ở HT, tỷ số hiện tại chính là tỷ số HT nếu nguồn cấp thật.
        if ht_h_raw is None:
            ht_h_raw = cur_h_raw
        if ht_a_raw is None:
            ht_a_raw = cur_a_raw
    ht_h = int(ht_h_raw) if ht_h_raw is not None else None
    ht_a = int(ht_a_raw) if ht_a_raw is not None else None
    live_missing = []
    if phase == "HALF_TIME" and (ht_h is None or ht_a is None):
        live_missing.append("ht_score")
    if phase == "IN_PLAY":
        if minute_raw is None:
            live_missing.append("minute")
        if cur_h_raw is None or cur_a_raw is None:
            live_missing.append("live_score")
    h1_xg_h = _num(live, "h1_home_xg", "home_xg")
    h1_xg_a = _num(live, "h1_away_xg", "away_xg")
    h_reds = int(_num(live, "home_red_cards") or 0)
    a_reds = int(_num(live, "away_red_cards") or 0)
    # Thẻ đỏ: mất người giảm mạnh ghi bàn, tăng khả năng thủng lưới
    red_h_att = (0.72 ** h_reds) * (1.22 ** a_reds)
    red_a_att = (0.72 ** a_reds) * (1.22 ** h_reds)

    # grids[period] = (grid_main, grid_secondary, base_h, base_a,
    #                  expected_h, expected_a); grid là phần còn lại,
    # base là bàn đã ghi, expected = base + kỳ vọng còn lại.
    grids: Dict[str, Tuple[Any, Any, int, int, float, float]] = {}
    if phase in ("EARLY", "LINEUP_CONFIRMED"):
        grids["H1"] = (
            _build_dixon_coles_grid(mu_h_ft * h1_share,
                                    mu_a_ft * h1_share,
                                    max_goals=6, rho=rho),
            _build_dixon_coles_grid(mu_h_sec * h1_share,
                                    mu_a_sec * h1_share,
                                    max_goals=6, rho=rho),
            0, 0, mu_h_ft * h1_share, mu_a_ft * h1_share)
        grids["FT"] = (
            _build_dixon_coles_grid(mu_h_ft, mu_a_ft, max_goals=9, rho=rho),
            _build_dixon_coles_grid(mu_h_sec, mu_a_sec, max_goals=9,
                                    rho=rho),
            0, 0, mu_h_ft, mu_a_ft)
        notes.append(f"Pre-match ({phase}): H1 share={h1_share:.2f}, "
                     f"max_shock={mu_info['max_shock']}.")
    elif phase == "HALF_TIME" and live_missing:
        notes.append("FAIL-CLOSED HALF_TIME: thieu ty so HT that "
                     "(ht_home_score/ht_away_score), khong bia 0-0, "
                     "khong sinh candidate goals")
    elif phase == "HALF_TIME":
        # Cộng tỷ số HT + kỳ vọng H2 chỉnh theo xG H1 và thẻ đỏ
        if h1_xg_h is not None and h1_xg_a is not None:
            h1_tot_xg = h1_xg_h + h1_xg_a
            tempo_mult = 1.14 if h1_tot_xg >= 1.35 else (
                0.92 if h1_tot_xg <= 0.45 else 1.0)
        else:
            h1_tot_xg = None
            tempo_mult = 1.0
            notes.append("thieu xG H1 cho dieu chinh HT")
        open_game_mult = 1.08 if abs(ht_h - ht_a) == 1 else 1.0
        rem_h = mu_h_ft * h2_share * tempo_mult * open_game_mult * red_h_att
        rem_a = mu_a_ft * h2_share * tempo_mult * open_game_mult * red_a_att
        grids["FT"] = (
            _build_dixon_coles_grid(rem_h, rem_a, max_goals=7, rho=rho),
            _build_dixon_coles_grid(mu_h_sec * h2_share * red_h_att,
                                    mu_a_sec * h2_share * red_a_att,
                                    max_goals=7, rho=rho),
            ht_h, ht_a, ht_h + rem_h, ht_a + rem_a)
        xg_txt = f"{h1_tot_xg:.2f}" if h1_tot_xg is not None else "thieu"
        notes.append(f"Half-Time re-pricing: HT score={ht_h}-{ht_a}, "
                     f"H1 xG={xg_txt}, tempo_mult={tempo_mult:.2f}.")
    elif phase == "IN_PLAY" and live_missing:
        notes.append("FAIL-CLOSED IN_PLAY: thieu %s that, khong bia "
                     "ty so/phut, khong sinh candidate goals"
                     % "/".join(live_missing))
    elif phase == "IN_PLAY":
        eff_min = _clamp(float(minute), 1.0, 89.0)
        if eff_min <= 45.0:
            elapsed_w = (eff_min / 45.0) * h1_share
        else:
            elapsed_w = h1_share + ((eff_min - 45.0) / 45.0) * h2_share
        rem_w = max(0.04, 1.0 - elapsed_w)
        if eff_min < 43.0:  # phút 43+ kèo H1 đã đóng
            h1_rem_ratio = max(0.04, (45.0 - eff_min) / 45.0)
            rem_h1_h = mu_h_ft * h1_share * h1_rem_ratio * red_h_att
            rem_h1_a = mu_a_ft * h1_share * h1_rem_ratio * red_a_att
            grids["H1"] = (
                _build_dixon_coles_grid(rem_h1_h, rem_h1_a,
                                        max_goals=5, rho=rho),
                _build_dixon_coles_grid(
                    mu_h_sec * h1_share * h1_rem_ratio * red_h_att,
                    mu_a_sec * h1_share * h1_rem_ratio * red_a_att,
                    max_goals=5, rho=rho),
                cur_h, cur_a, cur_h + rem_h1_h, cur_a + rem_h1_a)
        rem_h = mu_h_ft * rem_w * red_h_att
        rem_a = mu_a_ft * rem_w * red_a_att
        grids["FT"] = (
            _build_dixon_coles_grid(rem_h, rem_a, max_goals=7, rho=rho),
            _build_dixon_coles_grid(mu_h_sec * rem_w * red_h_att,
                                    mu_a_sec * rem_w * red_a_att,
                                    max_goals=7, rho=rho),
            cur_h, cur_a, cur_h + rem_h, cur_a + rem_a)
        notes.append(f"In-Play ({minute}'): score={cur_h}-{cur_a}, "
                     f"reds={h_reds}-{a_reds}, rem_weight={rem_w:.2f}.")

    # odds-lane 02/01: grid H2 that (truoc day period H2 bi continue
    # o candidate loop du backend/cron co gia H2 that). H2 tinh rieng
    # hiep 2: base 0-0 truoc tran/HT; dang da H2 thi base = ban tu
    # sau HT (can ty so HT that, thieu thi khong dinh gia H2).
    if "FT" in grids and "H2" not in grids:
        if phase in ("EARLY", "LINEUP_CONFIRMED") or (
                phase == "IN_PLAY" and minute < 45):
            _h2_h, _h2_a = mu_h_ft * h2_share, mu_a_ft * h2_share
            _h2_hs, _h2_as = mu_h_sec * h2_share, mu_a_sec * h2_share
            grids["H2"] = (
                _build_dixon_coles_grid(_h2_h, _h2_a, max_goals=6, rho=rho),
                _build_dixon_coles_grid(_h2_hs, _h2_as, max_goals=6, rho=rho),
                0, 0, _h2_h, _h2_a)
        elif phase == "HALF_TIME" and ht_h is not None and ht_a is not None:
            _exp_h, _exp_a = grids["FT"][4], grids["FT"][5]
            _h2_h = max(0.02, _exp_h - ht_h)
            _h2_a = max(0.02, _exp_a - ht_a)
            grids["H2"] = (
                _build_dixon_coles_grid(_h2_h, _h2_a, max_goals=6, rho=rho),
                _build_dixon_coles_grid(mu_h_sec * h2_share,
                                        mu_a_sec * h2_share,
                                        max_goals=6, rho=rho),
                0, 0, _h2_h, _h2_a)
        elif phase == "IN_PLAY" and minute >= 45 and \
                ht_h is not None and ht_a is not None:
            _frac = max(0.04, (90.0 - min(89.0, float(minute))) / 45.0)
            _h2_h = mu_h_ft * h2_share * _frac * red_h_att
            _h2_a = mu_a_ft * h2_share * _frac * red_a_att
            grids["H2"] = (
                _build_dixon_coles_grid(_h2_h, _h2_a, max_goals=6, rho=rho),
                _build_dixon_coles_grid(mu_h_sec * h2_share * _frac,
                                        mu_a_sec * h2_share * _frac,
                                        max_goals=6, rho=rho),
                max(0, cur_h - ht_h), max(0, cur_a - ht_a),
                max(0, cur_h - ht_h) + _h2_h,
                max(0, cur_a - ht_a) + _h2_a)

    # Bảng xác suất tham chiếu theo ctx["market"]
    market = _to_dict(c.get("market"))
    ft_ou_line = _num(market, "total_goals_line", "ou_line")
    ft_ou_line = 2.5 if ft_ou_line is None else ft_ou_line
    ft_hdc_line = _num(market, "goal_hdc_line", "hdc_line")
    ft_hdc_line = 0.0 if ft_hdc_line is None else ft_hdc_line
    h1_ou_line = _num(market, "h1_total_goals_line")
    h1_ou_line = 1.0 if h1_ou_line is None else h1_ou_line
    h1_hdc_line = _num(market, "h1_goal_hdc_line")
    h1_hdc_line = 0.0 if h1_hdc_line is None else h1_hdc_line
    summary_probs: Dict[str, Any] = {}
    for per, def_ou, def_hdc in [("H1", h1_ou_line, h1_hdc_line),
                                  ("FT", ft_ou_line, ft_hdc_line)]:
        if per not in grids:
            continue
        g_main, _, bh, ba, _, _ = grids[per]
        summary_probs[per] = {
            "1x2_home": round(_eval_1x2(g_main, "HOME", bh, ba), 4),
            "1x2_draw": round(_eval_1x2(g_main, "DRAW", bh, ba), 4),
            "1x2_away": round(_eval_1x2(g_main, "AWAY", bh, ba), 4),
            "hdc_line": def_hdc,
            "hdc_home": round(_eval_handicap(g_main, def_hdc, True,
                                             bh, ba), 4),
            "hdc_away": round(_eval_handicap(g_main, -def_hdc, False,
                                             bh, ba), 4),
            "ou_line": def_ou,
            "ou_over": round(_eval_over_under(g_main, def_ou, True,
                                              bh + ba), 4),
            "ou_under": round(_eval_over_under(g_main, def_ou, False,
                                               bh + ba), 4),
            "btts_yes": round(_eval_btts(g_main, True, bh, ba), 4),
            "btts_no": round(_eval_btts(g_main, False, bh, ba), 4),
        }

    # Candidate BetCandidate từ odds_feed (nếu có)
    candidates: List[Dict[str, Any]] = []
    has_lineup = phase in ("LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME")
    lineup_shock = _num(c, "lineup_shock")
    if lineup_shock is None:
        # Shock chưa biết thì để 0.05: không khẳng định đội hình nguyên
        lineup_shock = mu_info["max_shock"] if mu_info["shock_known"] \
            else 0.05
    for m in (odds_feed or []):
        m = _to_dict(m)
        m_group = str(m.get("market_group", "")).upper()
        sub_type = str(m.get("sub_type", m_group)).upper()
        if sub_type.startswith("GOALS_"):
            sub_type = sub_type[len("GOALS_"):]
        if m_group not in ("1X2", "HDC", "OU", "BTTS", "DC", "GOALS") \
                and sub_type not in ("1X2", "HDC", "OU", "BTTS", "DC"):
            continue
        if sub_type == "GOALS":
            continue
        period = str(m.get("period", "FT")).upper()
        if period not in grids:
            continue
        g_main, g_sec, bh, ba, _, _ = grids[period]
        line = _num(m, "line")
        line = 0.0 if line is None else line
        side = str(m.get("side", "")).upper()
        tags: List[str] = []
        is_quarter = False
        if sub_type == "1X2":
            if side not in ("HOME", "DRAW", "AWAY"):
                continue
            p_main = _eval_1x2(g_main, side, bh, ba)
            p_sec = _eval_1x2(g_sec, side, bh, ba)
            triple = (p_main, 0.0, 1.0 - p_main)
            tags = ["HOME_WIN"] if side == "HOME" else (
                ["AWAY_WIN"] if side == "AWAY" else [])
        elif sub_type == "HDC":
            if side not in ("HOME", "AWAY"):
                continue
            is_home = side == "HOME"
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
            tags = ["HOME_WIN"] if (is_home and line <= 0) else (
                ["AWAY_WIN"] if (not is_home and line <= 0) else [])
        elif sub_type == "OU":
            if side not in ("OVER", "UNDER"):
                continue
            is_over = side == "OVER"
            _over = _settle_dist(_total_dist(g_main, bh + ba), -line)
            triple = _over if is_over else (_over[2], _over[1], _over[0])
            _over_sec = _settle_dist(_total_dist(g_sec, bh + ba), -line)
            p_main = triple[0]
            p_sec = _over_sec[0] if is_over else _over_sec[2]
            is_quarter = (abs(line * 4.0) % 2 == 1)
            tags = ["OVER_GOALS"] if is_over else ["UNDER_GOALS"]
        elif sub_type == "BTTS":
            if side not in ("YES", "NO"):
                continue
            is_yes = side == "YES"
            p_main = _eval_btts(g_main, is_yes, bh, ba)
            p_sec = _eval_btts(g_sec, is_yes, bh, ba)
            triple = (p_main, 0.0, 1.0 - p_main)
            # BTTS Yes vẫn đi cùng Xỉu 2.5 được (1-1): không gắn
            # OVER_GOALS để khỏi loại nhầm kèo không mâu thuẫn.
            tags = ["BTTS_YES"] if is_yes else ["BTTS_NO"]
        elif sub_type == "DC":
            if side not in ("HOME_DRAW", "DRAW_AWAY", "HOME_AWAY"):
                continue
            parts = {"HOME_DRAW": ("HOME", "DRAW"),
                     "DRAW_AWAY": ("DRAW", "AWAY"),
                     "HOME_AWAY": ("HOME", "AWAY")}[side]
            p_main = sum(_eval_1x2(g_main, x, bh, ba) for x in parts)
            p_sec = sum(_eval_1x2(g_sec, x, bh, ba) for x in parts)
            triple = (p_main, 0.0, 1.0 - p_main)
            tags = []
        else:
            continue
        candidates.append({
            "market_group": sub_type,
            "period": period,
            "selection": m.get("selection_name")
            or f"{sub_type} {side} {line} ({period})",
            "odds": _num(m, "odds"),
            "opposite_odds": [float(x) for x in m.get("opposite_odds", [])
                              if isinstance(x, (int, float))
                              and not isinstance(x, bool)],
            "opening_odds": _num(m, "opening_odds"),
            "bookmaker": m.get("bookmaker"), "provider": m.get("provider"),
            "source": m.get("source"),
            "previous_odd": _num(m, "previous_odd"),
            "is_main_line": m.get("is_main_line"),
            "dist_from_main": _num(m, "dist_from_main"),
            "overround": _num(m, "overround"),
            "consensus_books": m.get("consensus_books"),
            # p_calibrated/p_raw_model = p_win THÔ (chưa calibration);
            # W tách riêng, không gán W vào p (lane D P1-1).
            "p_calibrated": round(_clamp(p_main, 0.001, 0.999), 4),
            "p_raw_model": round(_clamp(p_main, 0.001, 0.999), 4),
            "p_win": round(triple[0], 4), "p_push": round(triple[1], 4),
            "p_lose": round(triple[2], 4),
            "w_raw": round(triple[0] + 0.5 * triple[1], 4),
            "side": side.lower(), "line": line, "engine": "goals",
            "p_secondary_model": round(_clamp(p_sec, 0.001, 0.999), 4),
            "phase": phase,
            "has_lineup": has_lineup,
            "lineup_shock": lineup_shock,
            "context_matched": mu_info["context_hot"],
            "is_quarter_line": is_quarter,
            "conflict_tags": tags,
        })

    _total, _sup = mu_h_ft + mu_a_ft, mu_h_ft - mu_a_ft
    _script = "%s+%s" % (
        "high_total" if _total >= 2.9 else
        "low_total" if _total <= 2.2 else "mid_total",
        "home_edge" if _sup >= 0.7 else
        "away_edge" if _sup <= -0.7 else "even")
    return {
        "engine": "goals_engine",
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
        "_rho": rho,
        "_ht_score": (ht_h, ht_a),
        "_live_missing": live_missing,
        "live_missing": live_missing,
    }


def run_goals_engine(ctx: Any,
                     odds_feed: Optional[List[Dict[str, Any]]] = None,
                     lgb_model_path: Optional[str] = None,
                     lgb_schema_path: Optional[str] = None
                     ) -> Dict[str, Any]:
    """Xác suất 4 thị trường bàn thắng (1X2, HDC, OU, BTTS) ở H1 & FT.

    Trả dict {engine, model_mode, notes, mu, probabilities,
    candidates}; candidates tương thích BetCandidate/select_top_picks."""
    result = _run_goals_engine_impl(ctx, odds_feed, lgb_model_path,
                                    lgb_schema_path)
    return {k: v for k, v in result.items() if not k.startswith("_")}


# ==============================================================================
# INTERFACE DÙNG CHUNG VỚI CORNERS/CARDS (PIPELINE/RANKER)
# ==============================================================================

def _shifted_matrix(grid, base_h: int, base_a: int) -> List[List[float]]:
    out = [[0.0] * (len(grid[0]) + base_a)
           for _ in range(len(grid) + base_h)]
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            out[base_h + i][base_a + j] += p
    return out


@dataclass
class GoalsForecast:
    engine: str = ENGINE
    model_mode: str = "statistical_dixon_coles"
    script_tag: str = "mid_total+even"
    phase: str = "EARLY"
    mu_home_ft: float = 0.0
    mu_away_ft: float = 0.0
    mu_home_h1: float = 0.0
    mu_away_h1: float = 0.0
    lambda_home_remaining: float = 0.0
    lambda_away_remaining: float = 0.0
    rho: float = -0.085
    h1_goal_share: float = 0.44
    score_matrix_ft: List[List[float]] = field(default_factory=list)
    score_matrix_h1: List[List[float]] = field(default_factory=list)
    data_quality: float = 0.0
    notes: List[str] = field(default_factory=list)
    live_missing: List[str] = field(default_factory=list)
    _grids: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def mu_home_remaining(self) -> float:
        return self.lambda_home_remaining

    @property
    def mu_away_remaining(self) -> float:
        return self.lambda_away_remaining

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

    def prob_1x2(self, selection: str = "home",
                 period: str = "FT") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        sel = selection.lower()
        if sel in ("home", "1", "h"):
            pw = _eval_1x2(grid, "HOME", bh, ba)
        elif sel in ("away", "2", "a"):
            pw = _eval_1x2(grid, "AWAY", bh, ba)
        elif sel in ("draw", "x", "d"):
            pw = _eval_1x2(grid, "DRAW", bh, ba)
        else:
            raise ValueError(
                f"selection must be home/draw/away, got {selection!r}")
        return (pw, 0.0, 1.0 - pw)

    def prob_hdc(self, side: str = "home", line: float = 0.0,
                 period: str = "FT") -> ProbTriple:
        """Chấp châu Á; `line` là mốc của cửa đang xét (vd -0.25)."""
        grid, _, bh, ba, _, _ = self._grid(period)
        dist = _diff_dist(grid, bh, ba)
        if side.lower() in ("away", "2", "a"):
            dist = {-d: p for d, p in dist.items()}
        elif side.lower() not in ("home", "1", "h"):
            raise ValueError(f"side must be home/away, got {side!r}")
        return _settle_dist(dist, float(line))

    def prob_ou(self, line: float = 2.5, period: str = "FT",
                side: str = "over") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        over = _settle_dist(_total_dist(grid, bh + ba), -float(line))
        if side.lower() in ("over", "o", "tai"):
            return over
        if side.lower() in ("under", "u", "xiu"):
            return (over[2], over[1], over[0])
        raise ValueError(f"side must be over/under, got {side!r}")

    def prob_btts(self, period: str = "FT",
                  side: str = "yes") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        yes = _eval_btts(grid, True, bh, ba)
        if side.lower() in ("yes", "y"):
            return (yes, 0.0, 1.0 - yes)
        if side.lower() in ("no", "n"):
            return (1.0 - yes, 0.0, yes)
        raise ValueError(f"side must be yes/no, got {side!r}")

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
                add("1X2", period, sel, None, self.prob_1x2(sel, period),
                    (_eval_1x2(grid_sec, sel.upper(), bh, ba), 0.0, 0.0))
            hdc_lines = lines.get(f"hdc_{period.lower()}") or [
                round((-diff + d) * 4) / 4
                for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]
            for line in hdc_lines:
                add("HDC", period, "home", line,
                    self.prob_hdc("home", line, period),
                    (_eval_handicap(grid_sec, line, True, bh, ba), 0.0, 0.0))
                add("HDC", period, "away", -line,
                    self.prob_hdc("away", -line, period),
                    (_eval_handicap(grid_sec, -line, False, bh, ba),
                     0.0, 0.0))
            ou_lines = lines.get(f"ou_{period.lower()}") or [
                round((total + d) * 2) / 2
                for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]
            for line in ou_lines:
                if line < 0.5:
                    continue
                add("OU", period, "over", line,
                    self.prob_ou(line, period, "over"),
                    (_eval_over_under(grid_sec, line, True, bh + ba),
                     0.0, 0.0))
                add("OU", period, "under", line,
                    self.prob_ou(line, period, "under"),
                    (_eval_over_under(grid_sec, line, False, bh + ba),
                     0.0, 0.0))
            add("BTTS", period, "yes", None, self.prob_btts(period, "yes"),
                (_eval_btts(grid_sec, True, bh, ba), 0.0, 0.0))
            add("BTTS", period, "no", None, self.prob_btts(period, "no"),
                (_eval_btts(grid_sec, False, bh, ba), 0.0, 0.0))
        return out


def forecast(ctx) -> GoalsForecast:
    """GoalsForecast từ ctx dict/dataclass, dùng chung pipeline/ranker."""
    c = _to_dict(ctx)
    result = _run_goals_engine_impl(
        c, lgb_model_path=c.get("lgbm_model_path"),
        lgb_schema_path=c.get("lgbm_schema_path"))
    grids = dict(result["_grids"])
    mu_info = result["_mu_info"]
    phase = result["_phase"]

    if "FT" in grids:
        _, _, bh_ft, ba_ft, exp_h_ft, exp_a_ft = grids["FT"]
        rem_h, rem_a = exp_h_ft - bh_ft, exp_a_ft - ba_ft
    else:
        # Fail-closed HT/IN_PLAY thiếu dữ kiện: mu FT là mu trước trận
        # tham chiếu, không có grid nào để định giá.
        mu = result["mu"]
        exp_h_ft, exp_a_ft = mu["home_ft"], mu["away_ft"]
        rem_h = rem_a = 0.0
    if "H1" in grids:
        _, _, _, _, exp_h_h1, exp_a_h1 = grids["H1"]
    else:
        # H1 đã chốt: KHÔNG dựng ma trận suy biến (lane C P0-1: ma trận
        # suy biến + HT mặc định 0-0 sinh pick H1 W=0.92). prob_* H1
        # raise qua _grid; mu_h1 là tỷ số HT thật nếu biết, else None.
        ht_h, ht_a = result["_ht_score"]
        exp_h_h1 = float(ht_h) if ht_h is not None else None
        exp_a_h1 = float(ht_a) if ht_a is not None else None

    total, sup = exp_h_ft + exp_a_ft, exp_h_ft - exp_a_ft
    total_tag = "high_total" if total >= 2.9 else \
        "low_total" if total <= 2.2 else "mid_total"
    sup_tag = "home_edge" if sup >= 0.7 else \
        "away_edge" if sup <= -0.7 else "even"
    script_tag = f"{total_tag}+{sup_tag}"

    if "FT" in grids:
        grid_ft, _, bh, ba, _, _ = grids["FT"]
        matrix_ft = _shifted_matrix(grid_ft, bh, ba)
    else:
        matrix_ft = []
    if "H1" in grids:
        grid_h1, _, bh1, ba1, _, _ = grids["H1"]
        matrix_h1 = _shifted_matrix(grid_h1, bh1, ba1)
    else:
        matrix_h1 = []
    return GoalsForecast(
        model_mode=result["model_mode"], script_tag=script_tag, phase=phase,
        mu_home_ft=exp_h_ft, mu_away_ft=exp_a_ft,
        mu_home_h1=exp_h_h1, mu_away_h1=exp_a_h1,
        lambda_home_remaining=rem_h, lambda_away_remaining=rem_a,
        rho=result["_rho"], h1_goal_share=result["_h1_share"],
        score_matrix_ft=matrix_ft,
        score_matrix_h1=matrix_h1,
        data_quality=mu_info["layers_present"] / 6.0,
        notes=result["notes"],
        live_missing=list(result.get("_live_missing") or []),
        _grids=grids)


__all__ = ["ENGINE", "GoalsForecast", "forecast", "score_matrix",
           "run_goals_engine", "goals_lgb_features",
           "GOALS_LGB_FEATURES"]


if __name__ == "__main__":
    # Demo chạy thử (Norwich chấp -0.75 FT, Tài 1.0 hiệp 1)
    sample_ctx = {
        "phase": "LINEUP_CONFIRMED",
        "league": {"home_goals": 1.52, "away_goals": 1.22},
        "home": {
            "season": {"gf": 1.75, "ga": 1.10, "xgf": 1.82, "xga": 1.05,
                       "n": 22},
            "venue": {"gf": 2.00, "ga": 0.90, "xgf": 2.05, "xga": 0.92,
                      "n": 11},
            "recent": {"gf": 1.80, "ga": 1.00, "xgf": 1.90, "xga": 0.95,
                       "n": 5},
            "elo": 1640.0,
            "att_shock": 0.0,
            "def_shock": 0.0,
        },
        "away": {
            "season": {"gf": 1.15, "ga": 1.55, "xgf": 1.10, "xga": 1.60,
                       "n": 22},
            "venue": {"gf": 0.95, "ga": 1.75, "xgf": 0.92, "xga": 1.78,
                      "n": 11},
            "recent": {"gf": 1.00, "ga": 1.60, "xgf": 1.05, "xga": 1.65,
                       "n": 5},
            "elo": 1510.0,
            "att_shock": 0.12,
            "def_shock": 0.10,
        },
        "weather": {"heavy_rain": False, "wind_kmh": 17.0},
        "h2h": {"home_gf": 1.8, "away_gf": 1.2, "n": 5},
        "market": {"total_goals_line": 2.5, "goal_hdc_line": -0.75},
        "h1_goal_share": 0.44,
    }
    sample_odds = [
        {
            "market_group": "HDC",
            "sub_type": "HDC",
            "period": "FT",
            "side": "HOME",
            "line": -0.75,
            "selection_name": "Norwich chấp -0.75 Cả Trận",
            "odds": 1.92,
            "opposite_odds": [1.98],
            "opening_odds": 2.00,
        },
        {
            "market_group": "OU",
            "sub_type": "OU",
            "period": "H1",
            "side": "OVER",
            "line": 1.0,
            "selection_name": "Tài 1.0 Hiệp 1",
            "odds": 1.86,
            "opposite_odds": [2.02],
            "opening_odds": 1.90,
        },
    ]
    res = run_goals_engine(sample_ctx, sample_odds)
    print(json.dumps(res, ensure_ascii=False, indent=2))
