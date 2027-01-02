"""Corners engine: Bivariate Poisson -> corner totals / handicap / most-corners (H1 & FT).

Bản Sếp gửi 22:58 01/01/2027, đã sửa smart quotes. Engine độc lập:
chỉ đọc dữ liệu phạt góc (cf/ca), tạt bóng (crosses), sút bị chặn
(shots_blocked), kiểm soát bóng, thời tiết và diễn biến góc live
trong ctx; không đọc output của goals/cards engine.

LightGBM là hook tùy chọn: chỉ chạy khi có thư viện lightgbm + file
model + schema khớp feature (ctx lgbm_model_path/lgbm_schema_path
hoặc env MUSE_CORNERS_LGB_MODEL / MUSE_CORNERS_LGB_SCHEMA). Thiếu
bất kỳ phần nào thì chạy statistical Bivariate Poisson và ghi rõ
trong notes/model_mode — không bịa đã train.

Interface dùng chung với goals/cards (pipeline/ranker):
    ENGINE = "corners"
    forecast(ctx) -> CornersForecast (mu_*, prob_* -> (win, push, lose),
                                     candidates(), script_tag, notes)
Interface code Sếp gửi:
    run_corners_engine(ctx, odds_feed=None, ...) -> dict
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

ENGINE = "corners"
ProbTriple = Tuple[float, float, float]

_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(_ENGINE_DIR)),
                           "models")
DEFAULT_LGB_SCHEMA = os.path.join(_MODELS_DIR, "corners_lgb_schema.json")

# Feature LightGBM dung chung train (tools/train_lgb.py) va inference.
CORNERS_LGB_FEATURES = [
    "mu_h_stat", "mu_a_stat", "mu_h_base", "mu_a_base",
    "h_cf", "h_ca", "a_cf", "a_ca",
    "h_crosses", "a_crosses", "h_blocked", "a_blocked",
    "h_shots_for", "a_shots_for",
    "h_possession", "a_possession", "h_ppda", "a_ppda",
    "weather_mult", "h2h_n", "sample_n", "season_n_min",
]


# ==============================================================================
# CÁC HÀM TOÁN HỌC & XỬ LÝ KÈO CHÂU Á (STDLIB ONLY)
# ==============================================================================

def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(val, hi))


def _num(d: Dict[str, Any], *keys: str) -> Optional[float]:
    """Số thật đầu tiên trong keys; None nếu thiếu/không phải số.

    Không dùng `or default` vì 0.0 là giá trị thật (gió 0 km/h,
    xi_corner_boost 0) và không được biến thành mặc định.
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


def poisson_pmf(mu: float, kmax: int = 24) -> List[float]:
    """Danh sách P(X=k), k=0..kmax, chuẩn hoá (interface tiện ích)."""
    pmf = [_poisson_pmf(k, max(mu, 1e-9)) for k in range(kmax + 1)]
    s = sum(pmf) or 1.0
    return [p / s for p in pmf]


def _build_bivariate_corner_grid(mu_h: float, mu_a: float,
                                 max_corners: int = 20) -> List[List[float]]:
    """Ma trận xác suất P(H=i, A=j) cho phạt góc.

    Hệ số tương quan nhẹ rho = -0.025 phản ánh thế trận áp đảo một
    chiều: đội cầm bóng ép sân tạo nhiều góc thường khiến đối thủ
    ít lên bóng được.
    """
    rho = -0.025
    grid = [[0.0] * (max_corners + 1) for _ in range(max_corners + 1)]
    total_p = 0.0
    for i in range(max_corners + 1):
        ph = _poisson_pmf(i, mu_h)
        for j in range(max_corners + 1):
            p = ph * _poisson_pmf(j, mu_a)
            if i <= 2 and j <= 2:
                # Điều chỉnh nhẹ vùng góc thấp
                factor = 1.0 + rho * (2 - i) * (2 - j) * 0.15
                p *= max(0.2, factor)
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
    """Xác suất thắng hiệu dụng Tài/Xỉu góc (hòa tiền tính nửa,
    hỗ trợ cả kèo 0.25 và 0.75)."""
    win, push, lose = _settle_dist(_total_dist(grid, base_total), -line)
    if not is_over:
        win, lose = lose, win
    return win + 0.5 * push


def _eval_handicap(grid, line: float, is_home: bool,
                   base_h: int = 0, base_a: int = 0) -> float:
    """Xác suất thắng hiệu dụng chấp góc (hòa tiền tính nửa,
    hỗ trợ cả kèo 0.25 và 0.75)."""
    dist = _diff_dist(grid, base_h, base_a)
    if not is_home:
        dist = {-d: p for d, p in dist.items()}
    win, push, _ = _settle_dist(dist, line)
    return win + 0.5 * push


def _eval_most_corners_1x2(grid, side: str,
                           base_h: int = 0, base_a: int = 0) -> float:
    """Xác suất đội nhiều phạt góc hơn (HOME / DRAW / AWAY)."""
    dist = _diff_dist(grid, base_h, base_a)
    if side == "HOME":
        return sum(p for d, p in dist.items() if d > 0)
    if side == "AWAY":
        return sum(p for d, p in dist.items() if d < 0)
    return dist.get(0, 0.0)


# ==============================================================================
# TỔNG HỢP LAYER THỐNG KÊ & TÍNH MU ĐỘC LẬP CHO PHẠT GÓC
# ==============================================================================

def _blend_team_corner_layers(
    team_data: Dict[str, Any],
    default_cf: float,
    default_ca: float,
    default_crosses: float,
    default_blocked: float,
) -> Tuple[float, float, Optional[float], Optional[float], int, int]:
    """Trộn 3 lớp (season/venue/recent), làm mượt Bayesian theo n.

    Mỗi chỉ số trộn riêng trên các lớp thật có chỉ số đó; lớp thiếu
    crosses/shots_blocked không bị lấp bằng trung bình giải rồi tính
    như dữ kiện thật (thiếu hẳn thì trả None, hệ số biên trung tính).

    Shrinkage: lớp season co về trung bình giải, lớp venue/recent co
    về rate season của chính đội đó. Co venue về trung bình giải như
    bản gốc pha loãng mất tín hiệu sân thật (Lincoln phải chịu 8,1
    góc/trận sân khách cả mùa bị kéo về ~5,3, chênh góc kỳ vọng
    Norwich-Lincoln tụt từ ~2,5 xuống ~2,0); co về season giữ tín
    hiệu sân mà mẫu nhỏ vẫn bị kìm theo n.

    Trả về (cf, ca, crosses|None, blocked|None, total_n, so_lop_co_cf).
    """
    layer_weights = [("season", 0.35, 12.0), ("venue", 0.35, 6.0),
                     ("recent", 0.30, 5.0)]
    defaults = {"cf": default_cf, "ca": default_ca,
                "crosses": default_crosses,
                "shots_blocked": default_blocked}
    # Rate season đã co về trung bình giải, làm prior cho venue/recent.
    season = _to_dict(team_data.get("season"))
    season_n = _num(season, "n", "matches", "sample")
    priors = dict(defaults)
    if season_n is not None and season_n > 0:
        shrink_s = season_n / (season_n + 12.0)
        for key in defaults:
            val = _num(season, key)
            if val is not None:
                priors[key] = shrink_s * val + (1.0 - shrink_s) * defaults[key]

    sums = {key: [0.0, 0.0] for key in defaults}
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
        for key in defaults:
            val = _num(layer, key)
            if val is None:
                continue
            seen = True
            if key == "cf":
                layers_with_cf += 1
            prior = defaults[key] if name == "season" else priors[key]
            blended = shrink * val + (1.0 - shrink) * prior
            sums[key][0] += w * blended
            sums[key][1] += w
        if seen:
            total_n += int(n)

    def _out(key):
        num, den = sums[key]
        return num / den if den > 0 else None

    cf = _out("cf")
    ca = _out("ca")
    return (cf if cf is not None else default_cf,
            ca if ca is not None else default_ca,
            _out("crosses"), _out("shots_blocked"),
            total_n, layers_with_cf)


def _compute_corner_mu(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Số phạt góc kỳ vọng (mu_home_ft, mu_away_ft) độc lập từ chỉ số
    góc, lối chơi biên (crosses), dứt điểm bị chặn, kiểm soát bóng
    và thời tiết."""
    league = _to_dict(ctx.get("league"))
    lg_home_c = _num(league, "home_corners") or 5.3
    lg_away_c = _num(league, "away_corners") or 4.5
    lg_crosses = _num(league, "crosses") or 17.5
    lg_blocked = _num(league, "shots_blocked") or 3.2

    home = _to_dict(ctx.get("home"))
    away = _to_dict(ctx.get("away"))

    h_cf, h_ca, h_cr, h_bl, h_n, h_layers = _blend_team_corner_layers(
        home, lg_home_c, lg_away_c, lg_crosses, lg_blocked)
    a_cf, a_ca, a_cr, a_bl, a_n, a_layers = _blend_team_corner_layers(
        away, lg_away_c, lg_home_c, lg_crosses, lg_blocked)

    # 1. Nền tảng đối đầu góc (khả năng kiếm góc vs số góc phải chịu)
    raw_h = 0.56 * h_cf + 0.44 * a_ca
    raw_a = 0.56 * a_cf + 0.44 * h_ca

    # 2. Cường độ tạt bóng & cú sút bị chặn (nguồn sinh góc trực tiếp).
    # Thiếu chỉ số nào thì bỏ chỉ số đó, thiếu cả hai thì trung tính.
    def _wing_pressure(crosses, blocked):
        parts = []
        if crosses is not None:
            parts.append(crosses / max(8.0, lg_crosses))
        if blocked is not None:
            parts.append(blocked / max(1.5, lg_blocked))
        if not parts:
            return None
        return sum(parts) / len(parts)

    h_wing = _wing_pressure(h_cr, h_bl)
    a_wing = _wing_pressure(a_cr, a_bl)
    if h_wing is not None:
        raw_h *= _clamp(0.80 + 0.20 * h_wing, 0.82, 1.25)
    if a_wing is not None:
        raw_a *= _clamp(0.80 + 0.20 * a_wing, 0.82, 1.25)

    # 3. Tỷ lệ kiểm soát bóng (thiếu thì trung tính, không bịa 50/50
    # thành tín hiệu; 50/50 vốn cho hệ số 1.0 nên chỉ ghi notes).
    h_poss = _num(home, "possession")
    a_poss = _num(away, "possession")
    if h_poss is not None:
        h_poss = _clamp(h_poss, 25.0, 75.0)
        raw_h *= _clamp(1.0 + (h_poss - 50.0) * 0.0045, 0.88, 1.14)
        if a_poss is None:
            a_poss = 100.0 - h_poss
    if a_poss is not None:
        a_poss = _clamp(a_poss, 25.0, 75.0)
        raw_a *= _clamp(1.0 + (a_poss - 50.0) * 0.0045, 0.88, 1.14)

    # 4. Đội hình ra sân (cầu thủ chạy cánh/hậu vệ biên dâng cao)
    phase = _phase(ctx.get("phase"))
    xi_weight = 0.14 if phase in ("LINEUP_CONFIRMED", "IN_PLAY",
                                  "HALF_TIME") else 0.05
    h_xi = _num(home, "xi_corner_boost")
    a_xi = _num(away, "xi_corner_boost")
    raw_h *= 1.0 + xi_weight * ((h_xi if h_xi is not None else 0.5) - 0.5) * 2.0
    raw_a *= 1.0 + xi_weight * ((a_xi if a_xi is not None else 0.5) - 0.5) * 2.0

    # 5. Thời tiết (mưa phùn/sân trơn/gió mạnh tăng phá bóng hết biên).
    # Nhận cả keys collector thật: windKmh / rainChance / condition.
    weather = _to_dict(ctx.get("weather"))
    condition = str(weather.get("condition") or "").lower()
    rain_chance = _num(weather, "rainChance", "rain_chance")
    rain = bool(weather.get("rain")) or "rain" in condition \
        or (rain_chance is not None and rain_chance >= 70.0)
    wind_kmh = _num(weather, "wind_kmh", "windKmh") or 0.0
    bad_weather = bool(weather.get("bad_weather")) or rain or wind_kmh >= 22.0
    weather_mult = 1.07 if (rain and wind_kmh >= 15.0) \
        else (1.04 if bad_weather else 1.0)

    # 6. Đối đầu trực tiếp (H2H) nếu đủ mẫu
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

    mu_h_ft = _clamp(raw_h * weather_mult, 1.2, 12.5)
    mu_a_ft = _clamp(raw_a * weather_mult, 1.0, 11.5)

    # Model đối chiếu (baseline không thời tiết & XI boost) để ranker
    # kiểm tra độ đồng thuận hai model con.
    mu_h_base = _clamp(0.56 * h_cf + 0.44 * a_ca, 1.2, 12.5)
    mu_a_base = _clamp(0.56 * a_cf + 0.44 * h_ca, 1.0, 11.5)
    season_n_min = min(
        _num(_to_dict(home.get("season")), "n", "matches", "sample") or 0.0,
        _num(_to_dict(away.get("season")), "n", "matches", "sample") or 0.0)

    notes: List[str] = []
    if h_layers == 0:
        notes.append("thieu du lieu goc doi nha: dung trung binh giai")
    if a_layers == 0:
        notes.append("thieu du lieu goc doi khach: dung trung binh giai")
    if h_wing is None and a_wing is None:
        notes.append("thieu crosses/shots_blocked ca hai doi: "
                     "he so bien trung tinh")
    if h_poss is None and a_poss is None:
        notes.append("thieu possession")
    if h2h_n < 3:
        notes.append("thieu H2H goc (n<3)")

    return {
        "mu_h_ft": mu_h_ft,
        "mu_a_ft": mu_a_ft,
        "mu_h_base": mu_h_base,
        "mu_a_base": mu_a_base,
        "weather_mult": round(weather_mult, 3),
        "sample_n": min(h_n, a_n),
        "season_n_min": season_n_min,
        "h_cf": h_cf, "h_ca": h_ca, "a_cf": a_cf, "a_ca": a_ca,
        "h_crosses": h_cr, "a_crosses": a_cr,
        "h_blocked": h_bl, "a_blocked": a_bl,
        "h_shots_for": _num(home, "shots_for", "shots"),
        "a_shots_for": _num(away, "shots_for", "shots"),
        "h_possession": _num(home, "possession"),
        "a_possession": _num(away, "possession"),
        "h_ppda": _num(home, "ppda"), "a_ppda": _num(away, "ppda"),
        "h2h_n": float(h2h_n),
        "layers_present": h_layers + a_layers,
        "notes": notes,
        "context_hot": (
            bad_weather
            or (mu_h_ft + mu_a_ft) >= 10.6
            or abs(mu_h_ft - mu_a_ft) >= 2.4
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


def corners_lgb_features(ctx: Dict[str, Any],
                         mu_info: Dict[str, Any]) -> Dict[str, float]:
    """Vector feature LightGBM tu ctx + mu statistical (train=inference).

    Thieu crosses/blocked/possession/ppda thi gia tri trung tinh giai
    (17.5 / 3.2 / 50 / 11) nhu luc train tren nguon khong co chi so do.
    """
    def _or(v, default):
        return float(v) if v is not None else default
    return {
        "mu_h_stat": mu_info["mu_h_ft"], "mu_a_stat": mu_info["mu_a_ft"],
        "mu_h_base": mu_info["mu_h_base"], "mu_a_base": mu_info["mu_a_base"],
        "h_cf": mu_info["h_cf"], "h_ca": mu_info["h_ca"],
        "a_cf": mu_info["a_cf"], "a_ca": mu_info["a_ca"],
        "h_crosses": _or(mu_info.get("h_crosses"), 17.5),
        "a_crosses": _or(mu_info.get("a_crosses"), 17.5),
        "h_blocked": _or(mu_info.get("h_blocked"), 3.2),
        "a_blocked": _or(mu_info.get("a_blocked"), 3.2),
        "h_shots_for": _or(mu_info.get("h_shots_for"), 12.0),
        "a_shots_for": _or(mu_info.get("a_shots_for"), 12.0),
        "h_possession": _or(mu_info.get("h_possession"), 50.0),
        "a_possession": _or(mu_info.get("a_possession"), 50.0),
        "h_ppda": _or(mu_info.get("h_ppda"), 11.0),
        "a_ppda": _or(mu_info.get("a_ppda"), 11.0),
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
        return stat_h, stat_a, "statistical_poisson", notes
    model_path = (model_path or ctx.get("lgbm_model_path")
                  or ctx.get("lightgbm_model_path")
                  or os.environ.get("MUSE_CORNERS_LGB_MODEL"))
    schema_path = (schema_path or ctx.get("lgbm_schema_path")
                   or ctx.get("lightgbm_schema_path")
                   or os.environ.get("MUSE_CORNERS_LGB_SCHEMA")
                   or DEFAULT_LGB_SCHEMA)
    if not _HAS_LGB:
        notes.append("LightGBM not installed; statistical engine. "
                     "Cai bang: pip install -r requirements.txt")
        return stat_h, stat_a, "statistical_poisson", notes
    if not schema_path or not os.path.isfile(schema_path):
        notes.append("LightGBM schema missing; statistical engine.")
        return stat_h, stat_a, "statistical_poisson", notes
    try:
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        features: List[str] = schema.get("features", [])
        if features != CORNERS_LGB_FEATURES:
            raise ValueError(
                "schema features khong khop CORNERS_LGB_FEATURES "
                f"({len(features)} vs {len(CORNERS_LGB_FEATURES)})")
        feature_map = corners_lgb_features(ctx, mu_info)
        row = [[feature_map[k] for k in features]]
        schema_dir = os.path.dirname(os.path.abspath(schema_path))

        def _path(p):
            return p if os.path.isabs(p) else os.path.join(schema_dir, p)

        model_files = schema.get("model_files") or {}
        if model_path:
            preds = _load_booster(str(model_path)).predict(row)[0]
            if hasattr(preds, "__len__") and not isinstance(preds, str) \
                    and len(preds) >= 2:
                lgb_h = _clamp(float(preds[0]), 1.0, 13.0)
                lgb_a = _clamp(float(preds[1]), 0.8, 12.0)
            else:
                tot = _clamp(float(preds), 1.8, 25.0)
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
                    "tools/train_lgb.py --engine corners")
                return stat_h, stat_a, "statistical_poisson", notes
            lgb_h = _clamp(float(_load_booster(home_path)
                                 .predict(row)[0]), 1.0, 13.0)
            lgb_a = _clamp(float(_load_booster(away_path)
                                 .predict(row)[0]), 0.8, 12.0)
            used = f"{model_files['home']}+{model_files['away']}"
        else:
            notes.append("LightGBM schema khong co model_files; "
                         "statistical engine.")
            return stat_h, stat_a, "statistical_poisson", notes

        weight = _clamp(float(schema.get("blend_weight", 0.35)), 0.0, 0.6)
        adj_h = _clamp((1.0 - weight) * stat_h + weight * lgb_h,
                       1.0, 13.0)
        adj_a = _clamp((1.0 - weight) * stat_a + weight * lgb_a,
                       0.8, 12.0)
        notes.append(
            f"Hybrid + LightGBM ({used}, blend_weight={weight:.2f}, "
            f"lgb_mu={lgb_h:.2f}-{lgb_a:.2f}, "
            f"stat_mu={stat_h:.2f}-{stat_a:.2f}).")
        return adj_h, adj_a, "hybrid_poisson_lgb", notes
    except Exception as exc:
        notes.append(f"LightGBM skipped ({exc}); statistical engine.")
        return stat_h, stat_a, "statistical_poisson", notes


# ==============================================================================
# HÀM CHÍNH: SINH XÁC SUẤT & DANH SÁCH CANDIDATE CHO CORNERS (H1 & FT)
# ==============================================================================

def _run_corners_engine_impl(ctx, odds_feed=None, lgb_model_path=None,
                             lgb_schema_path=None) -> Dict[str, Any]:
    c = _to_dict(ctx)
    phase = _phase(c.get("phase"))
    h1_share = _clamp(_num(c, "h1_corner_share") or 0.46, 0.35, 0.55)
    h2_share = 1.0 - h1_share
    mu_info = _compute_corner_mu(c)
    mu_h_ft, mu_a_ft, model_mode, notes = _try_lgb_adjustment(
        c, mu_info, lgb_model_path, lgb_schema_path)
    notes = list(mu_info["notes"]) + notes
    mu_h_sec, mu_a_sec = mu_info["mu_h_base"], mu_info["mu_a_base"]

    live = _to_dict(c.get("live"))
    minute_raw = _num(live, "minute")
    minute = int(minute_raw or 0)
    # Presence-aware (lane D P0-1): thiếu góc live/HT là THIẾU, không
    # mặc định 0. HT/IN_PLAY thiếu -> fail-closed không candidate.
    cur_h_raw, cur_a_raw = _num(live, "home_corners"), _num(live, "away_corners")
    cur_h_c = int(cur_h_raw or 0)
    cur_a_c = int(cur_a_raw or 0)
    ht_h_raw, ht_a_raw = _num(live, "ht_home_corners"), _num(live, "ht_away_corners")
    if phase == "HALF_TIME":
        if ht_h_raw is None:
            ht_h_raw = cur_h_raw
        if ht_a_raw is None:
            ht_a_raw = cur_a_raw
    ht_h_c = int(ht_h_raw) if ht_h_raw is not None else None
    ht_a_c = int(ht_a_raw) if ht_a_raw is not None else None
    h_score = int(_num(live, "home_score") or 0)
    a_score = int(_num(live, "away_score") or 0)
    live_missing = []
    if phase == "HALF_TIME" and (ht_h_c is None or ht_a_c is None):
        live_missing.append("ht_corners")
    if phase == "IN_PLAY":
        if minute_raw is None:
            live_missing.append("minute")
        if cur_h_raw is None or cur_a_raw is None:
            live_missing.append("live_corners")

    # grids[period] = (grid_main, grid_secondary, base_h, base_a,
    #                  expected_h, expected_a)
    grids: Dict[str, Tuple[Any, Any, int, int, float, float]] = {}
    if phase in ("EARLY", "LINEUP_CONFIRMED"):
        grids["H1"] = (
            _build_bivariate_corner_grid(mu_h_ft * h1_share,
                                         mu_a_ft * h1_share, max_corners=14),
            _build_bivariate_corner_grid(mu_h_sec * h1_share,
                                         mu_a_sec * h1_share, max_corners=14),
            0, 0, mu_h_ft * h1_share, mu_a_ft * h1_share)
        grids["FT"] = (
            _build_bivariate_corner_grid(mu_h_ft, mu_a_ft, max_corners=20),
            _build_bivariate_corner_grid(mu_h_sec, mu_a_sec, max_corners=20),
            0, 0, mu_h_ft, mu_a_ft)
        notes.append(f"Pre-match ({phase}): H1 share={h1_share:.2f}, "
                     f"weather_mult={mu_info['weather_mult']}.")
    elif phase == "HALF_TIME" and live_missing:
        notes.append("FAIL-CLOSED HALF_TIME: thieu goc HT that, khong "
                     "bia 0-0, khong sinh candidate corners")
    elif phase == "HALF_TIME":
        # H1 đã kết thúc -> tính lại FT từ góc HT + kỳ vọng H2 theo
        # nhịp độ thực tế H1.
        ht_tot = ht_h_c + ht_a_c
        exp_h1 = (mu_h_ft + mu_a_ft) * h1_share
        pace_ratio = _clamp(ht_tot / max(2.0, exp_h1), 0.75, 1.30)
        pace_mult = 0.75 + 0.25 * pace_ratio
        # Đội cửa trên / chủ nhà bị dẫn bàn dồn ép biên ở H2
        h_chase = 1.16 if (a_score - h_score) >= 1 and mu_h_ft >= mu_a_ft \
            else (1.08 if (a_score - h_score) >= 1 else 1.0)
        a_chase = 1.16 if (h_score - a_score) >= 1 and mu_a_ft >= mu_h_ft \
            else (1.08 if (h_score - a_score) >= 1 else 1.0)
        rem_h = mu_h_ft * h2_share * pace_mult * h_chase
        rem_a = mu_a_ft * h2_share * pace_mult * a_chase
        grids["FT"] = (
            _build_bivariate_corner_grid(rem_h, rem_a, max_corners=16),
            _build_bivariate_corner_grid(mu_h_sec * h2_share,
                                         mu_a_sec * h2_share, max_corners=16),
            ht_h_c, ht_a_c, ht_h_c + rem_h, ht_a_c + rem_a)
        notes.append(f"Half-Time re-pricing: HT corners={ht_h_c}-{ht_a_c}, "
                     f"pace_mult={pace_mult:.2f}.")
    elif phase == "IN_PLAY" and live_missing:
        notes.append("FAIL-CLOSED IN_PLAY: thieu %s that, khong sinh "
                     "candidate corners" % "/".join(live_missing))
    elif phase == "IN_PLAY":
        eff_min = _clamp(float(minute), 1.0, 89.0)
        if eff_min <= 45.0:
            elapsed_w = (eff_min / 45.0) * h1_share
        else:
            elapsed_w = h1_share + ((eff_min - 45.0) / 45.0) * h2_share
        rem_w = max(0.05, 1.0 - elapsed_w)
        # Phút 70+ một đội bị dẫn 1 bàn -> tăng tốc ép góc
        late_h = 1.18 if (eff_min >= 70.0 and (a_score - h_score) == 1) else 1.0
        late_a = 1.18 if (eff_min >= 70.0 and (h_score - a_score) == 1) else 1.0
        if eff_min < 43.0:  # phút 43+ kèo H1 đã đóng
            h1_rem_ratio = max(0.05, (45.0 - eff_min) / 45.0)
            grids["H1"] = (
                _build_bivariate_corner_grid(
                    mu_h_ft * h1_share * h1_rem_ratio,
                    mu_a_ft * h1_share * h1_rem_ratio, max_corners=10),
                _build_bivariate_corner_grid(
                    mu_h_sec * h1_share * h1_rem_ratio,
                    mu_a_sec * h1_share * h1_rem_ratio, max_corners=10),
                cur_h_c, cur_a_c,
                cur_h_c + mu_h_ft * h1_share * h1_rem_ratio,
                cur_a_c + mu_a_ft * h1_share * h1_rem_ratio)
        grids["FT"] = (
            _build_bivariate_corner_grid(mu_h_ft * rem_w * late_h,
                                         mu_a_ft * rem_w * late_a,
                                         max_corners=16),
            _build_bivariate_corner_grid(mu_h_sec * rem_w,
                                         mu_a_sec * rem_w, max_corners=16),
            cur_h_c, cur_a_c,
            cur_h_c + mu_h_ft * rem_w * late_h,
            cur_a_c + mu_a_ft * rem_w * late_a)
        notes.append(f"In-Play ({minute}'): current corners="
                     f"{cur_h_c}-{cur_a_c}, rem_weight={rem_w:.2f}.")
    else:
        raise ValueError(f"phase khong ho tro: {phase!r}")

    # odds-lane: grid goc H2 rieng (base 0 truoc tran/HT; dang da H2
    # base = goc tu sau HT, can goc HT that).
    if "FT" in grids and "H2" not in grids:
        if phase in ("EARLY", "LINEUP_CONFIRMED") or (
                phase == "IN_PLAY" and minute < 45):
            _h2_h, _h2_a = mu_h_ft * h2_share, mu_a_ft * h2_share
            grids["H2"] = (
                _build_bivariate_corner_grid(_h2_h, _h2_a, max_corners=14),
                _build_bivariate_corner_grid(mu_h_sec * h2_share,
                                             mu_a_sec * h2_share,
                                             max_corners=14),
                0, 0, _h2_h, _h2_a)
        elif phase == "HALF_TIME" and ht_h_c is not None and ht_a_c is not None:
            _h2_h = max(0.02, grids["FT"][4] - ht_h_c)
            _h2_a = max(0.02, grids["FT"][5] - ht_a_c)
            grids["H2"] = (
                _build_bivariate_corner_grid(_h2_h, _h2_a, max_corners=14),
                _build_bivariate_corner_grid(mu_h_sec * h2_share,
                                             mu_a_sec * h2_share,
                                             max_corners=14),
                0, 0, _h2_h, _h2_a)
        elif phase == "IN_PLAY" and minute >= 45 and \
                ht_h_c is not None and ht_a_c is not None:
            _frac = max(0.04, (90.0 - min(89.0, float(minute))) / 45.0)
            _h2_h = mu_h_ft * h2_share * _frac
            _h2_a = mu_a_ft * h2_share * _frac
            grids["H2"] = (
                _build_bivariate_corner_grid(_h2_h, _h2_a, max_corners=12),
                _build_bivariate_corner_grid(mu_h_sec * h2_share * _frac,
                                             mu_a_sec * h2_share * _frac,
                                             max_corners=12),
                max(0, cur_h_c - ht_h_c), max(0, cur_a_c - ht_a_c),
                max(0, cur_h_c - ht_h_c) + _h2_h,
                max(0, cur_a_c - ht_a_c) + _h2_a)

    # Bảng xác suất tham chiếu nhanh theo ctx["market"]
    market = _to_dict(c.get("market"))
    ft_ou_line = _num(market, "total_corners_line") or 9.5
    ft_hdc_line = _num(market, "corner_hdc_line") or 0.0
    h1_ou_line = _num(market, "h1_total_corners_line") \
        or round(ft_ou_line * h1_share * 2) / 2 or 4.5
    h1_hdc_line = _num(market, "h1_corner_hdc_line") or 0.0
    summary_probs: Dict[str, Any] = {}
    for per, def_ou, def_hdc in [("H1", h1_ou_line, h1_hdc_line),
                                  ("FT", ft_ou_line, ft_hdc_line)]:
        if per not in grids:
            continue
        g_main, _, bh, ba, _, _ = grids[per]
        summary_probs[per] = {
            "ou_line": def_ou,
            "over": round(_eval_over_under(g_main, def_ou, True, bh + ba), 4),
            "under": round(_eval_over_under(g_main, def_ou, False, bh + ba), 4),
            "hdc_line": def_hdc,
            "home_hdc": round(_eval_handicap(g_main, def_hdc, True, bh, ba), 4),
            "away_hdc": round(_eval_handicap(g_main, -def_hdc, False, bh, ba), 4),
            "most_home": round(_eval_most_corners_1x2(g_main, "HOME", bh, ba), 4),
            "most_draw": round(_eval_most_corners_1x2(g_main, "DRAW", bh, ba), 4),
            "most_away": round(_eval_most_corners_1x2(g_main, "AWAY", bh, ba), 4),
        }

    # Tạo danh sách BetCandidate từ odds_feed
    candidates: List[Dict[str, Any]] = []
    has_lineup = phase in ("LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME")
    # Lineup Shock chưa có nguồn thật thì 0.05 (ngưỡng trung tính:
    # không cộng điểm ngữ cảnh XI, không phạt sứt mẻ) thay vì bịa 0.
    lineup_shock = _num(c, "lineup_shock")
    if lineup_shock is None:
        lineup_shock = 0.05
    for m in (odds_feed or []):
        m = _to_dict(m)
        m_group = str(m.get("market_group", "")).upper()
        if m_group not in ("CORNERS", "CORNERS_OU", "CORNERS_HDC",
                           "CORNERS_1X2", "CORNER", "CORNER_OU",
                           "CORNER_HDC", "CORNER_1X2"):
            continue
        period = str(m.get("period", "FT")).upper()
        if period not in grids:
            continue
        g_main, g_sec, bh, ba, _, _ = grids[period]
        sub_type = str(m.get("sub_type", m_group)).upper()
        line = _num(m, "line") or 0.0
        side = str(m.get("side", "")).upper()
        is_quarter = False
        if sub_type in ("CORNERS_OU", "CORNER_OU", "OU"):
            if side not in ("OVER", "UNDER"):
                continue
            is_over = (side == "OVER")
            _over = _settle_dist(_total_dist(g_main, bh + ba), -line)
            triple = _over if is_over else (_over[2], _over[1], _over[0])
            _over_sec = _settle_dist(_total_dist(g_sec, bh + ba), -line)
            p_main = triple[0]
            p_sec = _over_sec[0] if is_over else _over_sec[2]
            is_quarter = (abs(line * 4.0) % 2 == 1)
            tags = ["OVER_CORNERS"] if is_over else ["UNDER_CORNERS"]
            market_group = "CORNERS_OU"
        elif sub_type in ("CORNERS_HDC", "CORNER_HDC", "HDC"):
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
            tags = ["HOME_MORE_CORNERS"] if (is_home and line <= 0) else (
                ["AWAY_MORE_CORNERS"] if (not is_home and line <= 0) else [])
            market_group = "CORNERS_HDC"
        elif sub_type in ("CORNERS_1X2", "CORNER_1X2", "1X2", "MOST_CORNERS"):
            if side not in ("HOME", "DRAW", "AWAY"):
                continue
            p_main = _eval_most_corners_1x2(g_main, side, bh, ba)
            p_sec = _eval_most_corners_1x2(g_sec, side, bh, ba)
            triple = (p_main, 0.0, 1.0 - p_main)
            tags = ["HOME_MORE_CORNERS"] if side == "HOME" else (
                ["AWAY_MORE_CORNERS"] if side == "AWAY" else [])
            market_group = "CORNERS_1X2"
        else:
            continue
        candidates.append({
            # market_group tách theo sub-type để select_top_picks không
            # chặn oan Tài góc FT + Chấp góc FT như cùng một thị trường.
            "market_group": market_group,
            "market_family": "CORNERS",
            "period": period,
            "selection": m.get("selection_name",
                               f"Corners {side} {line} ({period})"),
            "odds": float(m.get("odds", 1.0)),
            "opposite_odds": [float(x) for x in m.get("opposite_odds", [])],
            # Thiếu opening odds thật thì None, không bịa odds ổn định.
            "opening_odds": _num(m, "opening_odds"),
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
            "side": side.lower(), "line": line, "engine": "corners",
            "p_secondary_model": round(_clamp(p_sec, 0.001, 0.999), 4),
            "phase": phase,
            "has_lineup": has_lineup,
            "lineup_shock": lineup_shock,
            "context_matched": mu_info["context_hot"],
            "is_quarter_line": is_quarter,
            "conflict_tags": tags,
        })

    _diff, _total = mu_h_ft - mu_a_ft, mu_h_ft + mu_a_ft
    _script = "%s+%s" % (
        "home_pressure" if _diff >= 1.5 else
        "away_pressure" if _diff <= -1.5 else "even_pressure",
        "high_total" if _total >= 11.0 else
        "low_total" if _total <= 9.0 else "mid_total")
    return {
        "engine": "corners_engine",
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
        "_ht_corners": (ht_h_c, ht_a_c),
        "_live_missing": live_missing,
        "live_missing": live_missing,
    }


def run_corners_engine(ctx: Any,
                       odds_feed: Optional[List[Dict[str, Any]]] = None,
                       lgb_model_path: Optional[str] = None,
                       lgb_schema_path: Optional[str] = None
                       ) -> Dict[str, Any]:
    """Xác suất thị trường phạt góc (CORNERS_OU/HDC/1X2) ở H1 & FT.

    Trả dict {engine, model_mode, notes, mu, probabilities, candidates};
    candidates tương thích BetCandidate/select_top_picks."""
    result = _run_corners_engine_impl(ctx, odds_feed, lgb_model_path,
                                      lgb_schema_path)
    return {k: v for k, v in result.items() if not k.startswith("_")}


# ==============================================================================
# INTERFACE DÙNG CHUNG VỚI GOALS/CARDS (PIPELINE/RANKER)
# ==============================================================================

@dataclass
class CornersForecast:
    engine: str = ENGINE
    model_mode: str = "statistical_poisson"
    script_tag: str = "even_pressure+mid_total"
    phase: str = "EARLY"
    mu_home_ft: float = 0.0
    mu_away_ft: float = 0.0
    mu_home_h1: float = 0.0
    mu_away_h1: float = 0.0
    mu_home_remaining: float = 0.0
    mu_away_remaining: float = 0.0
    h1_corner_share: float = 0.46
    matrix_ft: List[List[float]] = field(default_factory=list)
    matrix_h1: List[List[float]] = field(default_factory=list)
    data_quality: float = 0.0
    notes: List[str] = field(default_factory=list)
    live_missing: List[str] = field(default_factory=list)
    _grids: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def expected_diff_ft(self) -> float:
        """Chênh lệch phạt góc kỳ vọng (nhà - khách), cả trận."""
        return self.mu_home_ft - self.mu_away_ft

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

    def prob_ou(self, line: float = 9.5, period: str = "FT",
                side: str = "over") -> ProbTriple:
        grid, _, bh, ba, _, _ = self._grid(period)
        over = _settle_dist(_total_dist(grid, bh + ba), -float(line))
        if side.lower() in ("over", "o", "tai"):
            return over
        if side.lower() in ("under", "u", "xiu"):
            return (over[2], over[1], over[0])
        raise ValueError(f"side must be over/under, got {side!r}")

    def prob_hdc(self, side: str = "home", line: float = 0.0,
                 period: str = "FT") -> ProbTriple:
        """Chấp góc; `line` là mốc của cửa đang xét (vd -2.5)."""
        grid, _, bh, ba, _, _ = self._grid(period)
        dist = _diff_dist(grid, bh, ba)
        if side.lower() in ("away", "2", "a"):
            dist = {-d: p for d, p in dist.items()}
        elif side.lower() not in ("home", "1", "h"):
            raise ValueError(f"side must be home/away, got {side!r}")
        return _settle_dist(dist, float(line))

    def prob_1x2(self, selection: str = "home",
                 period: str = "FT") -> ProbTriple:
        """Đội nhiều phạt góc hơn: home / draw (bằng nhau) / away."""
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
                add("CORNER_1X2", period, sel, None,
                    self.prob_1x2(sel, period),
                    (_eval_most_corners_1x2(grid_sec, sel.upper(), bh, ba),
                     0.0, 0.0))
            hdc_lines = lines.get(f"hdc_{period.lower()}") or [
                round((-diff + d) * 2) / 2
                for d in (-2.0, -1.0, 0.0, 1.0, 2.0)]
            for line in hdc_lines:
                add("CORNER_HDC", period, "home", line,
                    self.prob_hdc("home", line, period),
                    (_eval_handicap(grid_sec, line, True, bh, ba), 0.0, 0.0))
                add("CORNER_HDC", period, "away", -line,
                    self.prob_hdc("away", -line, period),
                    (_eval_handicap(grid_sec, -line, False, bh, ba), 0.0, 0.0))
            ou_lines = lines.get(f"ou_{period.lower()}") or [
                round((total + d) * 2) / 2
                for d in (-2.0, -1.0, 0.0, 1.0, 2.0)]
            for line in ou_lines:
                if line < 0.5:
                    continue
                add("CORNER_OU", period, "over", line,
                    self.prob_ou(line, period, "over"),
                    (_eval_over_under(grid_sec, line, True, bh + ba), 0.0, 0.0))
                add("CORNER_OU", period, "under", line,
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
                add("CORNER_TEAM_OU", period, f"{side}_over", line,
                    self.prob_team_total(side, line, period, "over"),
                    sec_over)
                add("CORNER_TEAM_OU", period, f"{side}_under", line,
                    self.prob_team_total(side, line, period, "under"),
                    (sec_over[2], sec_over[1], sec_over[0]))
        return out


def forecast(ctx) -> CornersForecast:
    """CornersForecast từ ctx dict/dataclass, dùng chung pipeline/ranker."""
    c = _to_dict(ctx)
    result = _run_corners_engine_impl(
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
        # H1 đã chốt: không ma trận suy biến (lane C P0-1).
        ht_h, ht_a = result["_ht_corners"]
        exp_h_h1 = float(ht_h) if ht_h is not None else None
        exp_a_h1 = float(ht_a) if ht_a is not None else None

    diff, total = exp_h_ft - exp_a_ft, exp_h_ft + exp_a_ft
    pressure = "home_pressure" if diff >= 1.5 else \
        "away_pressure" if diff <= -1.5 else "even_pressure"
    total_tag = "high_total" if total >= 11.0 else \
        "low_total" if total <= 9.0 else "mid_total"
    script_tag = f"{pressure}+{total_tag}"

    return CornersForecast(
        model_mode=result["model_mode"], script_tag=script_tag, phase=phase,
        mu_home_ft=exp_h_ft, mu_away_ft=exp_a_ft,
        mu_home_h1=exp_h_h1, mu_away_h1=exp_a_h1,
        mu_home_remaining=rem_h, mu_away_remaining=rem_a,
        h1_corner_share=h1_share,
        matrix_ft=grids["FT"][0] if "FT" in grids else [],
        matrix_h1=grids["H1"][0] if "H1" in grids else [],
        data_quality=mu_info["layers_present"] / 6.0,
        notes=result["notes"],
        live_missing=list(result.get("_live_missing") or []),
        _grids=grids)


__all__ = ["ENGINE", "CornersForecast", "forecast", "poisson_pmf",
           "run_corners_engine", "corners_lgb_features",
           "CORNERS_LGB_FEATURES"]


if __name__ == "__main__":
    # Demo Norwich vs Lincoln — mưa phùn, gió 17 km/h, phút 14
    sample_ctx = {
        "phase": "IN_PLAY",
        "league": {"home_corners": 5.4, "away_corners": 4.4,
                   "crosses": 18.0, "shots_blocked": 3.3},
        "home": {
            "season": {"cf": 5.8, "ca": 4.2, "crosses": 20.5,
                       "shots_blocked": 3.8, "n": 22},
            "venue": {"cf": 6.4, "ca": 3.9, "crosses": 22.0,
                      "shots_blocked": 4.1, "n": 11},
            "recent": {"cf": 6.2, "ca": 4.0, "crosses": 21.4,
                       "shots_blocked": 3.9, "n": 5},
            "possession": 58.0, "ppda": 9.4, "xi_corner_boost": 0.75,
        },
        "away": {
            "season": {"cf": 4.5, "ca": 5.3, "crosses": 15.2,
                       "shots_blocked": 2.9, "n": 22},
            "venue": {"cf": 4.1, "ca": 5.7, "crosses": 14.0,
                      "shots_blocked": 2.6, "n": 11},
            "recent": {"cf": 4.3, "ca": 5.5, "crosses": 14.8,
                       "shots_blocked": 2.8, "n": 5},
            "possession": 42.0, "ppda": 12.1, "xi_corner_boost": 0.55,
        },
        "weather": {"rain": True, "wind_kmh": 17.0, "bad_weather": True},
        "h2h": {"home_cf": 6.0, "away_cf": 4.5, "n": 4},
        "market": {"total_corners_line": 9.5, "corner_hdc_line": -1.5},
        "live": {"minute": 14, "home_score": 0, "away_score": 0,
                 "home_corners": 1, "away_corners": 0,
                 "ht_home_corners": 0, "ht_away_corners": 0},
        "h1_corner_share": 0.46,
    }
    sample_odds = [
        {"market_group": "CORNERS", "sub_type": "CORNERS_OU",
         "period": "FT", "side": "OVER", "line": 9.5,
         "selection_name": "Tài Góc 9.5 Cả Trận",
         "odds": 1.88, "opposite_odds": [1.92], "opening_odds": 1.95},
        {"market_group": "CORNERS", "sub_type": "CORNERS_HDC",
         "period": "FT", "side": "HOME", "line": -1.5,
         "selection_name": "Norwich chấp góc -1.5 FT",
         "odds": 1.91, "opposite_odds": [1.89], "opening_odds": 1.96},
    ]
    res = run_corners_engine(sample_ctx, sample_odds)
    print(json.dumps(res, ensure_ascii=False, indent=2))
