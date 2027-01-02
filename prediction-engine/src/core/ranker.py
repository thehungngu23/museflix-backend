"""Ranker cho DỰ ĐOÁN CỦA MUSE — lane C.

Luật Sếp chốt (01/01/2027), áp đầy đủ trong file này:

1. KHÔNG max-edge (winner's curse đã chứng minh): chọn theo utility
       utility = W - phạt + thưởng edge (phụ, có cap)
   với W = p_win + 0.5 * p_push (xác suất thắng hiệu dụng, hòa tiền tính nửa).
   Phạt: bất đồng thị trường (edge quá lớn = model lệch thị trường),
   hòa tiền (p_push), bất định (uncertainty), alt-line xa (alt_distance),
   consensus xấu, stale (odds cũ/khóa), lệch mu (mu_model vs mu_market).
   Edge chỉ là thành phần phụ: thưởng = 0.30 * min(max(edge,0), 0.05),
   tối đa +0.015 — không bao giờ đủ sức lật một kèo W thấp hơn rõ.
2. Mỗi trận mỗi pha đúng 1 pick chính cho sổ (UI hiện Top 1-2, pick phụ
   không vào mẫu số), không bỏ trận. Odd >= 1.8 là điểm cộng ưu tiên
   +3 trong S_market, không chặn cứng. Utility nhận +0.003 khi đạt
   ngưỡng và trừ mềm bậc hai 1.2*(khoảng odd thiếu)^2 (cap 0.45):
   cửa ngon 1.65-1.75 chỉ trừ 0.027-0.003 nên vẫn thắng nếu xác suất
   hơn rõ, nhưng odd 1.02-1.30 không nuốt bảng chỉ vì W cao. Chỉ lọc
   min_odd khi người dùng chủ động bật filter riêng.
3. Confidence Score theo BetCandidate code Sếp gửi 22:48 01/01/2027
   (src/core/confidence_scorer.py là nguồn chuẩn duy nhất):
   Score = clamp(S_prob + S_edge + S_market + S_context - P_risk, 0, 100),
   S_prob<=45, S_edge<=25, S_market<=15, S_context<=15, P_risk<=25.
   Nhãn TÍN CAO 75-100 (kèm P_cal>=65%, Edge>=4%, đã có XI/HT rõ nét),
   CÂN NHẮC 60-74 (P_cal>=58%, không phạt rủi ro nặng), THAM KHẢO <60.
   Score != xác suất thắng; tỷ lệ ăn thắng/hòa/thua luôn đi kèm riêng.
   Lane nhãn L1/L2: EARLY/LINEUP_CONFIRMED chỉ TÍN CAO ("Kèo nên
   vào")/CÂN NHẮC khi đủ XI chính thức + xG thật + góc thật hai đội
   + non-fallback + qua cổng dữ kiện (bất định/stale/consensus);
   thiếu/trượt/fallback luôn THAM KHẢO ("Tham khảo nhẹ"), score
   cap 59. Pha LINEUP một mình không tính là đã có XI. HT giữ
   chuẩn cũ (chỉ hạ trần TÍN CAO -> CÂN NHẮC khi trượt cổng).
4. ~50 kèo xếp hạng: không cùng thị trường (diversity penalty + soft cap
   theo họ thị trường trong top-N), không mâu thuẫn logic (Conflict Filter
   theo kịch bản trận), đa dạng Engine (goals/corners/cards — phạt khi một
   engine chiếm áp đảo mà utility chênh nhỏ, báo phân bố engine).
5. Cổng Tài thẻ (02/01/2027): L1/L2 (EARLY/LINEUP) cấm Tài thẻ
   fallback — chỉ qua cổng chính khi non-fallback + label_gate_ok +
   gate_ok + edge>=4% rõ + confidence>=65 + |Elo diff|<200 (thiếu Elo
   = fail-closed). HT: Tài thẻ H2 (kể cả FT tại HT) chỉ khi H1>=2
   điểm thẻ và trận giằng co (chênh tỉ số HT<=1); H1 0 thẻ + một
   chiều (chênh tỉ số>=2 hoặc |Elo diff|>=200) thì ưu tiên mềm
   Xỉu thẻ/bàn/góc (+0.03 utility), Tài các họ đó -0.03.
6. Concentration check toàn slate: >40% pick cùng một họ thị trường là dấu
   hiệu lỗi model -> cảnh báo + cờ needs_rerun, ghi phơi nhiễm. Không quota
   cứng mù: phạt mềm + cảnh báo, utility chênh lớn rõ thì vẫn giữ kèo.

Contract Candidate (dict):
    {match_id, market, period(H1/FT), side, line, odd, bookmaker,
     p_win, p_push, p_lose, mu_model, mu_market, edge, stale_sec,
     consensus, alt_distance, uncertainty, script_tag}
    + engine ("goals"|"corners"|"cards") — 3 engine độc lập, nếu thiếu
      thì suy từ market.
    + calibration (tùy chọn, engine trả): p_raw, alpha, p_cal. Ranker chấm
      điểm/nhãn bằng xác suất ĐÃ calibration p_cal. Thiếu p_cal mà có alpha
      thì p_cal = sigmoid(alpha * logit(p_raw)) (alpha<1 kéo về 0.5).
      Thiếu cả hai: p_cal = p_win, alpha = 1, ghi rõ "chưa calibration".
Context (dict, tùy chọn):
    {match_id, phase, home, away, script_tag, script (mô tả),
     conflicting_script_tags, anchor (kèo chính đã chốt để lọc kèo phụ),
     missing_fields: [dữ kiện thiếu], data_complete: bool}
Config (dict, tùy chọn — lane A nạp từ config/settings.yaml rồi truyền vào):
    {preferred_odd, min_odd_filter_enabled, min_odd, min_score,
     strong_min_w, max_uncertainty, max_stale_sec, min_consensus,
     concentration_limit, ...} — mọi khóa đều có mặc định; filter odd
     mặc định tắt.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from copy import deepcopy

from .confidence_scorer import (
    BetCandidate, PREFERRED_ODD, S_MARKET_PREFERRED_ODD_BONUS,
    calculate_confidence_score)
from .devig import calibrate as _calibrate_logit
try:
    from ..competitions import classify_competition
except ImportError:  # import thẳng module (không qua package src)
    from competitions import classify_competition  # type: ignore

# ---------------------------------------------------------------- mặc định
DEFAULT_CONFIG = {
    "preferred_odd": PREFERRED_ODD,  # >= ngưỡng này: +3 S_market
    "preferred_odd_utility_bonus": 0.003,  # đạt ngưỡng: thưởng nhỏ
    "preferred_odd_shortfall_penalty": 1.2,  # hệ số bậc hai khoảng thiếu
    "preferred_odd_shortfall_cap": 0.45,
    "min_odd_filter_enabled": False,  # chỉ lọc khi người dùng bật riêng
    "min_odd": PREFERRED_ODD,     # ngưỡng dùng khi filter riêng được bật
    "strong_min_w": 0.57,         # sàn W tham chiếu (TÍN CAO tự nó đã cao hơn)
    "min_score": 75.0,            # ngưỡng TÍN CAO (settings min_score=45 là
                                  # ngưỡng cảnh báo chất lượng, khác thang)
    "max_uncertainty": 0.45,      # cổng bất định (thang 0..1)
    "max_stale_sec": 900,         # odds cũ hơn 15 phút không gọi Mạnh
    "min_consensus": 0.45,        # consensus (0..1, cao = thị trường đồng thuận)
    "edge_bonus_weight": 0.25,    # edge chỉ là thành phần phụ...
    "edge_bonus_cap": 0.06,       # ...và bị cap ở edge 6 điểm %
    "selection_shrinkage": 0.75,  # shrink thêm p_cal về market khi CHỌN
                                  # kèo (winner's curse): utility xếp theo
                                  # p_rank, hiển thị vẫn p_cal/W thật
    "candidates_target": 50,      # universe mục tiêu/trận; hụt phải cảnh báo
    "concentration_limit": 0.40,  # >40% pick cùng họ thị trường = lỗi model
    "engine_dominance_limit": 0.60,
    "diversity_close_gap": 0.02,  # utility chênh < 2 điểm % coi là "chênh nhỏ"
    "top_n": 50,
}

ENGINES = ("goals", "corners", "cards")

# Họ thị trường chuẩn hoá từ tên market tự do của các engine/collector.
_FAMILY_ALIASES = [
    ("1X2", ("1x2", "match_winner", "match winner", "moneyline", "ml")),
    ("HDC", ("hdc", "handicap", "asian_handicap", "ah", "spread")),
    ("OU", ("ou", "over_under", "over/under", "total_goals", "goals_ou", "totals")),
    ("BTTS", ("btts", "both_teams_to_score", "gg")),
    ("Corner", ("corner", "corners", "corner_ou", "corner_hdc", "goc", "góc")),
    ("Card", ("card", "cards", "booking", "bookings", "the", "thẻ")),
]

_ENGINE_BY_FAMILY = {
    "1X2": "goals", "HDC": "goals", "OU": "goals", "BTTS": "goals",
    "Corner": "corners", "Card": "cards",
}

# Cặp script_tag đối nghịch. Tag THẬT của 3 engine (lane D, audit P1-3:
# bảng cũ home_press/open_game không khớp tag engine nên filter chết):
#   goals:   high_total|mid_total|low_total + home_edge|away_edge|even
#   corners: home_pressure|away_pressure|even_pressure + high|mid|low_total
#   cards:   strict_ref|normal_ref|lenient_ref + high_cards|mid|low_cards
# Tag cũ giữ để candidate ngoài hệ vẫn lọc được.
_OPPOSITE_SCRIPTS = {
    "home_press": {"away_press", "home_sit_back", "away_dominant", "tight_game"},
    "away_press": {"home_press", "away_sit_back", "home_dominant", "tight_game"},
    "home_dominant": {"away_dominant", "away_press", "home_sit_back"},
    "away_dominant": {"home_dominant", "home_press", "away_sit_back"},
    "open_game": {"tight_game", "low_block", "cagey"},
    "tight_game": {"open_game", "end_to_end", "shootout"},
    "end_to_end": {"tight_game", "low_block", "cagey"},
    "low_block": {"open_game", "end_to_end"},
    "high_total": {"low_total"},
    "low_total": {"high_total"},
    "home_edge": {"away_edge"},
    "away_edge": {"home_edge"},
    "home_pressure": {"away_pressure"},
    "away_pressure": {"home_pressure"},
    "high_cards": {"low_cards"},
    "low_cards": {"high_cards"},
    "strict_ref": {"lenient_ref"},
    "lenient_ref": {"strict_ref"},
}

# Cặp conflict_tags đối nghịch (tag hướng kèo của 3 engine).
_OPPOSITE_TAGS = {
    "OVER_GOALS": "UNDER_GOALS", "UNDER_GOALS": "OVER_GOALS",
    "HOME_WIN": "AWAY_WIN", "AWAY_WIN": "HOME_WIN",
    "BTTS_YES": "BTTS_NO", "BTTS_NO": "BTTS_YES",
    "OVER_CORNERS": "UNDER_CORNERS", "UNDER_CORNERS": "OVER_CORNERS",
    "HOME_MORE_CORNERS": "AWAY_MORE_CORNERS",
    "AWAY_MORE_CORNERS": "HOME_MORE_CORNERS",
    "OVER_CARDS": "UNDER_CARDS", "UNDER_CARDS": "OVER_CARDS",
    "HOME_MORE_CARDS": "AWAY_MORE_CARDS",
    "AWAY_MORE_CARDS": "HOME_MORE_CARDS",
}


def _script_parts(tag):
    return {t.strip() for t in str(tag or "").split("+") if t.strip()}


def _cfg(config):
    cfg = dict(DEFAULT_CONFIG)
    explicit_min_odd = False
    explicit_filter_flag = False
    if config:
        flat = dict(config)
        # Chấp nhận settings.yaml lồng nhau: engine.preferred_odd,
        # engine.min_odd_filter_enabled/min_odd,
        # engine.concentration.max_same_market_share...
        engine_cfg = flat.pop("engine", None) or {}
        if isinstance(engine_cfg, dict):
            conc = engine_cfg.pop("concentration", None) or {}
            flat.update(engine_cfg)
            if isinstance(conc, dict) and conc.get("max_same_market_share"):
                flat.setdefault("concentration_limit",
                                conc["max_same_market_share"])
        explicit_min_odd = flat.get("min_odd") is not None
        explicit_filter_flag = flat.get("min_odd_filter_enabled") is not None
        cfg.update({k: v for k, v in flat.items()
                    if v is not None and k in DEFAULT_CONFIG})
    # Odd>=1.8 mặc định chỉ là điểm cộng ưu tiên. Truyền riêng min_odd
    # (không kèm cờ tắt) được hiểu là người dùng chủ động bật filter;
    # settings chuẩn luôn ghi rõ min_odd_filter_enabled=false.
    if explicit_min_odd and not explicit_filter_flag:
        cfg["min_odd_filter_enabled"] = True
    flag = cfg.get("min_odd_filter_enabled")
    if isinstance(flag, str):
        cfg["min_odd_filter_enabled"] = flag.strip().lower() in (
            "1", "true", "yes", "on")
    else:
        cfg["min_odd_filter_enabled"] = bool(flag)
    for key in ("preferred_odd", "min_odd"):
        try:
            value = float(cfg.get(key) or PREFERRED_ODD)
            cfg[key] = value if value > 1.0 else PREFERRED_ODD
        except (TypeError, ValueError):
            cfg[key] = PREFERRED_ODD
    try:
        cfg["preferred_odd_utility_bonus"] = _clamp(
            float(cfg.get("preferred_odd_utility_bonus") or 0.0),
            0.0, 0.01)
    except (TypeError, ValueError):
        cfg["preferred_odd_utility_bonus"] = 0.003
    for key, default, hi in (
            ("preferred_odd_shortfall_penalty", 1.2, 2.0),
            ("preferred_odd_shortfall_cap", 0.45, 0.60)):
        try:
            cfg[key] = _clamp(float(cfg.get(key)), 0.0, hi)
        except (TypeError, ValueError):
            cfg[key] = default
    return cfg


def _f(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def market_family(market) -> str:
    """Chuẩn hoá market về 6 họ: 1X2, HDC, OU, BTTS, Corner, Card."""
    raw = str(market or "").strip().lower()
    # Engine đặt tên CORNER_1X2 / CARD_OU...: tiền tố góc/thẻ thắng 1X2/OU.
    if raw.startswith("corner"):
        return "Corner"
    if raw.startswith("card"):
        return "Card"
    for family, aliases in _FAMILY_ALIASES:
        if raw == family.lower() or raw in aliases:
            return family
    # khớp chứa: "corner_ou_h1", "cards_total_ft", "ou_goals"...
    for family, aliases in _FAMILY_ALIASES:
        if any(a in raw for a in aliases if len(a) >= 3):
            return family
    return str(market or "Unknown")


def candidate_engine(candidate) -> str:
    """Engine nguồn của candidate; thiếu thì suy từ họ thị trường."""
    eng = str(candidate.get("engine") or "").strip().lower()
    if eng in ENGINES:
        return eng
    return _ENGINE_BY_FAMILY.get(market_family(candidate.get("market")), "goals")


def _side(candidate) -> str:
    # Engine dùng "selection", contract ranker dùng "side" — nhận cả hai.
    return str(candidate.get("side") or candidate.get("selection")
               or "").strip().lower()


def _is_over(c):
    return _side(c) in ("over", "tai", "tài", "o") or _side(c).endswith("_over")


def _is_under(c):
    return _side(c) in ("under", "xiu", "xỉu", "u") or _side(c).endswith("_under")


def _is_yes(c):
    return _side(c) in ("yes", "co", "có", "gg")


def _is_no(c):
    return _side(c) in ("no", "khong", "không", "ng")


def _is_home(c):
    return _side(c) in ("home", "1", "chu", "chủ")


def _is_away(c):
    return _side(c) in ("away", "2", "khach", "khách")


def confidence_label(score) -> str:
    """Nhãn phân tầng độ tin cậy theo score (Sếp chốt 22:43 01/01/2027).

    >=75 TÍN CAO, 60<=score<75 CÂN NHẮC, <60 THAM KHẢO.
    Chỉ là thang điểm; nhãn cuối còn phải qua cổng P_cal/Edge/XI-HT.
    """
    score = _f(score)
    if score >= 75.0:
        return "TÍN CAO"
    if score >= 60.0:
        return "CÂN NHẮC"
    return "THAM KHẢO"


def calibrated_probs(candidate):
    """(p_raw, alpha, p_cal, p_win, p_push, p_lose) — xác suất đã calibration.

    p_cal là xác suất thắng đã calibration của engine. Khối lượng còn lại
    (1-p_cal) chia cho hòa/thua theo tỷ lệ p_push:p_lose gốc. Edge chấm
    điểm cũng tính lại từ p_cal, không dùng edge thô.
    """
    p_raw = _clamp(_f(candidate.get("p_raw"),
                      _f(candidate.get("p_raw_win"), _f(candidate.get("p_win")))),
                   0.001, 0.999)
    p_push_raw = _clamp(_f(candidate.get("p_push")), 0.0, 1.0)
    p_lose_raw = _clamp(_f(candidate.get("p_lose"),
                           max(0.0, 1.0 - p_raw - p_push_raw)), 0.0, 1.0)
    alpha = candidate.get("alpha")
    alpha = _f(alpha, 1.0) if alpha is not None else 1.0
    p_cal_in = candidate.get("p_cal")
    if p_cal_in is None:
        p_cal_in = candidate.get("p_win_cal")
    # Guard phi lý (Villa -1 H1 @9.5, 02/01/2027): p_market devig
    # không bao giờ vượt implied thô 1/odd quá ~5% (overround>=0.95).
    # Vượt xa = devig một phía/thiếu cửa -> thay bằng 1/odd.
    odd_in = _f(candidate.get("odd") or candidate.get("odds"))
    p_mkt_raw = candidate.get("p_market", candidate.get("p_implied"))
    p_mkt = None
    p_mkt_sanitized = False
    if p_mkt_raw is not None:
        p_mkt = _clamp(_f(p_mkt_raw), 0.001, 0.999)
        if odd_in > 1.0 and p_mkt > 1.10 / odd_in:
            p_mkt = 1.0 / odd_in
            p_mkt_sanitized = True
    if p_cal_in is not None:
        p_cal = _clamp(_f(p_cal_in), 0.001, 0.999)
        calibrated = True
        # p_cal cấp sẵn suy từ p_market hỏng (đã bị thay ở trên) thì
        # tính lại blend; p_cal hợp lệ từ engine giữ nguyên.
        if p_mkt_sanitized and p_mkt is not None:
            p_cal = _calibrate_logit(p_raw, p_mkt, alpha=alpha)
    elif candidate.get("alpha") is not None:
        # MỘT định nghĩa calibration duy nhất: devig.calibrate (logit
        # blend về p_market devig). Không tự cài lại ở đây (lane C P0-2).
        p_cal = _calibrate_logit(
            p_raw, p_mkt if p_mkt is not None else 0.5, alpha=alpha)
        calibrated = True
    else:
        p_cal, calibrated = p_raw, False
    rest_raw = p_push_raw + p_lose_raw
    rest = max(0.0, 1.0 - p_cal)
    if rest_raw > 0:
        p_push = rest * p_push_raw / rest_raw
        p_lose = rest * p_lose_raw / rest_raw
    else:
        p_push, p_lose = 0.0, rest
    return {"p_raw": round(p_raw, 4), "alpha": alpha,
            "p_cal": round(p_cal, 4), "calibrated": calibrated,
            "p_win": p_cal, "p_push": p_push, "p_lose": p_lose}


# ------------------------------------------------------- chấm điểm utility
def score_candidate(candidate, context=None, config=None) -> dict:
    """Chấm 1 candidate: W, utility, score 0-100, bảng phạt đầy đủ.

    utility = W - (bất đồng thị trường + hòa tiền + bất định + alt-line xa
                   + consensus xấu + stale + lệch mu) + thưởng edge có cap.
    """
    cfg = _cfg(config)
    c = candidate
    cal = calibrated_probs(c)
    p_win, p_push, p_lose = cal["p_win"], cal["p_push"], cal["p_lose"]
    odd = _f(c.get("odd"))
    # Edge chấm điểm tính từ p_cal (EV gồm hoàn tiền hòa); edge thô giữ để trace.
    edge_raw = _f(c.get("edge"), cal["p_raw"] * odd - 1.0 if odd > 0 else 0.0)
    edge = (p_win * odd + p_push - 1.0) if odd > 0 else edge_raw
    uncertainty = _f(c.get("uncertainty"))
    if uncertainty > 1.0:  # chấp nhận thang 0..100 từ engine
        uncertainty /= 100.0
    uncertainty = _clamp(uncertainty, 0.0, 1.0)
    consensus_known = c.get("consensus_known")
    if consensus_known is None:
        consensus_known = c.get("consensus") is not None
    consensus = _f(c.get("consensus"), 0.5)
    if consensus > 1.0:
        consensus /= 100.0
    consensus = _clamp(consensus, 0.0, 1.0)
    alt_distance = abs(_f(c.get("alt_distance")))
    stale_known = c.get("stale_known")
    if stale_known is None:
        stale_known = c.get("stale_sec") is not None
    stale_sec = max(0.0, _f(c.get("stale_sec")))
    mu_model = _f(c.get("mu_model"))
    if not mu_model and (c.get("mu_home") is not None or c.get("mu_away") is not None):
        mu_model = _f(c.get("mu_home")) + _f(c.get("mu_away"))
    mu_market = _f(c.get("mu_market"))

    w = p_win + 0.5 * p_push

    # --- các khoản phạt (đơn vị: điểm xác suất) ---
    # Bất đồng thị trường: edge vượt 3 điểm % bị nghi là model sai
    # (winner's curse) — phạt tăng dần, cap 6 điểm %.
    market_disagreement = min(0.06, 0.35 * max(0.0, abs(edge) - 0.03))
    # Hòa tiền: vốn nằm chết + W tính push là nửa thắng nên line nguyên
    # nhiều push được ưu ái giả (lane C P1-1). Phạt 0.20*p_push: push
    # chỉ còn đóng góp ròng +0.30 vào utility thay vì +0.50 của W.
    push_penalty = 0.20 * p_push
    # Bất định của model (thiếu dữ kiện / mẫu nhỏ / biến động đội hình).
    uncertainty_penalty = 0.25 * uncertainty
    # Alt-line xa line chính của thị trường: thanh khoản/định giá kém tin.
    alt_penalty = min(0.06, 0.02 * alt_distance)
    # Consensus xấu: chỉ phạt khi ĐO được; chưa rõ đồng thuận thì
    # không phạt như consensus=0.5 thật (lane C P1-2).
    consensus_penalty = 0.08 * (1.0 - consensus) if consensus_known else 0.0
    # Stale: chỉ phạt khi biết tuổi odds thật.
    stale_penalty = min(0.06, (stale_sec / 3600.0) * 0.02) \
        if stale_known else 0.0
    if c.get("odds_locked"):
        stale_penalty = min(0.08, stale_penalty + 0.02)
    # Lệch mu: mu_model xa mu_market quá 10% tương đối thì trừ dần.
    if mu_market > 0:
        rel_mu = abs(mu_model - mu_market) / mu_market
    else:
        rel_mu = 0.0
    mu_penalty = min(0.08, 0.15 * max(0.0, rel_mu - 0.10))

    penalties = {
        "market_disagreement": round(market_disagreement, 4),
        "push": round(push_penalty, 4),
        "uncertainty": round(uncertainty_penalty, 4),
        "alt_distance": round(alt_penalty, 4),
        "consensus": round(consensus_penalty, 4),
        "stale": round(stale_penalty, 4),
        "mu_deviation": round(mu_penalty, 4),
    }
    # Selection shrinkage chống winner's curse: khi CHỌN kèo trong
    # ~28-50 candidate tương quan, p_cal của kèo thắng cuộc bị thổi bởi
    # chính việc chọn max. Utility xếp theo p_rank shrink thêm về
    # p_market (hệ số 0.75); p_cal/W hiển thị giữ nguyên, trace ghi rõ.
    p_mkt_rank = c.get("p_market", c.get("p_implied"))
    if p_mkt_rank is not None and odd > 1.0 \
            and _f(p_mkt_rank) > 1.10 / odd:
        p_mkt_rank = 1.0 / odd  # devig một phía, xem calibrated_probs
    shrink = _clamp(_f(cfg.get("selection_shrinkage"), 0.75), 0.0, 1.0)
    if p_mkt_rank is not None:
        p_rank_win = _calibrate_logit(p_win, _clamp(_f(p_mkt_rank), 0.001, 0.999),
                                      alpha=shrink)
    else:
        p_rank_win = p_win
    rest_rank = max(0.0, 1.0 - p_rank_win)
    rest_cal = p_push + p_lose
    p_rank_push = rest_rank * p_push / rest_cal if rest_cal > 0 else 0.0
    w_rank = p_rank_win + 0.5 * p_rank_push
    edge_rank = (p_rank_win * odd + p_rank_push - 1.0) if odd > 0 else edge
    # Edge chỉ là thành phần phụ, có cap cứng, tính trên edge đã shrink.
    edge_bonus = cfg["edge_bonus_weight"] * min(
        max(edge_rank, 0.0), cfg["edge_bonus_cap"])
    # Điểm cộng ưu tiên odd>=1.8: +3 nằm trong S_market. Utility là
    # thang xác suất nên cần dịch ưu tiên mềm sang thang này: đạt
    # ngưỡng +0.003; dưới ngưỡng trừ bậc hai 1.2*(khoảng thiếu)^2
    # (1.75 trừ 0.003, 1.65 trừ 0.027, 1.45 trừ 0.147, cap 0.45).
    # Không chặn cứng, nhưng odd rất thấp không thắng chỉ vì W cao.
    preferred_odd = cfg["preferred_odd"]
    preferred_odd_s_market_bonus = (
        S_MARKET_PREFERRED_ODD_BONUS if odd >= preferred_odd else 0.0)
    preferred_odd_utility_bonus = (
        cfg["preferred_odd_utility_bonus"]
        if odd >= preferred_odd else 0.0)
    preferred_odd_shortfall_penalty = min(
        cfg["preferred_odd_shortfall_cap"],
        cfg["preferred_odd_shortfall_penalty"]
        * max(0.0, preferred_odd - odd) ** 2)
    preferred_odd_utility_adjustment = (
        preferred_odd_utility_bonus
        - preferred_odd_shortfall_penalty)
    utility = (w_rank - sum(penalties.values()) + edge_bonus
               + preferred_odd_utility_adjustment)
    # Confidence Score: dùng nguyên BetCandidate/calculate_confidence_score
    # trong confidence_scorer.py (code Sếp gửi 22:48), không giữ công thức song song.
    ctx = context or {}
    phase = str(c.get("phase") or ctx.get("phase") or "EARLY").upper()
    p_cal = cal["p_cal"]
    p_implied_in = c.get("p_implied", c.get("p_market", c.get("fair_prob")))
    p_implied = (_clamp(_f(p_implied_in), 0.001, 0.999)
                 if p_implied_in is not None
                 else (1.0 / odd if odd > 0 else 0.5))
    if odd > 1.0 and p_implied > 1.10 / odd:
        p_implied = 1.0 / odd  # devig một phía, xem calibrated_probs

    def _flag(*names):
        for name in names:
            for src in (c, ctx):
                if src.get(name) is not None:
                    return bool(src.get(name))
        return None

    def _num(*names):
        for name in names:
            for src in (c, ctx):
                if src.get(name) is not None:
                    return _f(src.get(name))
        return None

    family = market_family(c.get("market"))
    market_group = {"Corner": "CORNERS", "Card": "CARDS"}.get(family, family)
    line_val = _f(c.get("line"), None) if c.get("line") is not None else None
    quarter_line = bool(line_val is not None and (
        abs(abs(line_val) % 1.0 - 0.25) < 1e-9
        or abs(abs(line_val) % 1.0 - 0.75) < 1e-9))
    safety_bonus = 3.0 if quarter_line else 0.0

    # opposite_odds thật nếu candidate có; nếu chỉ có p_implied đã devig thì
    # suy một cửa đối ứng tương đương để devig_odds trả đúng p_implied đó.
    opposite_odds = [_f(o) for o in (c.get("opposite_odds") or []) if _f(o) > 1.0]
    if not opposite_odds and odd > 1.0 and 0.0 < p_implied < 1.0:
        other_raw = (1.0 / odd) / p_implied - (1.0 / odd)
        if other_raw > 0:
            opposite_odds = [1.0 / other_raw]

    # Code gốc so odds hiện tại với opening_odds. Pipeline có thể chỉ có
    # previous_odd (giá ngay trước) — dùng làm mốc biến động thật, không bịa.
    opening_odds = _num("opening_odd", "opening_odds",
                        "previous_odd", "odds_from", "odd_from")
    if opening_odds is None and _flag("odds_stable"):
        opening_odds = odd

    lineup_confirmed = _flag("lineup_confirmed", "official_lineup",
                             "has_starting_xi", "has_lineup")
    if lineup_confirmed is None:
        # Lane nhãn L1/L2: pha LINEUP_CONFIRMED một mình KHÔNG phải
        # XI chính thức (worker bắn T-10m khi XI chưa về). Chỉ
        # IN_PLAY/HT mới suy XI đã có trên sân như chuẩn cũ.
        lineup_confirmed = phase in ("IN_PLAY", "HALF_TIME")
    # Đủ xG/góc hai đội: chỉ True khi pipeline/context khai báo từ
    # dữ kiện thật; thiếu khai báo hoặc missing ghi rõ = chưa đủ
    # (fail-closed cho nhãn mạnh EARLY/LINEUP ở scorer).
    _missing_all = [str(x) for x in
                    (ctx.get("missing_fields") or ctx.get("missing")
                     or [])] + [str(x) for x in
                                (c.get("missing_fields")
                                 or c.get("missing") or [])]
    has_xg = _flag("has_xg_10", "xg_10_complete", "has_xg",
                   "xg_complete")
    _xg_missing = any("xg_layers" in m or m.endswith(".xg")
                      or m == "xg" for m in _missing_all)
    if has_xg is None or _xg_missing:
        # missing xG thắng cờ True mâu thuẫn (estimated không tính).
        has_xg = bool(has_xg) and not _xg_missing
    has_corners = _flag("has_corners", "corners_complete",
                        "has_corner_data", "corner_data_complete")
    _corner_missing = any(m.endswith(".corners")
                          or "corner_layers" in m
                          for m in _missing_all)
    if has_corners is None or _corner_missing:
        has_corners = bool(has_corners) and not _corner_missing
    cand_fallback = bool(_flag("is_fallback", "fallback"))
    lineup_shock = _num("lineup_shock", "lineup_shock_pct")
    if lineup_shock is not None and lineup_shock > 1.0:
        lineup_shock /= 100.0

    xg_h1 = _num("xg_h1", "h1_xg")
    shots_box = _num("shots_in_box_h1", "h1_shots_in_box")
    corners_h1 = _num("corners_h1", "h1_corners")
    ht_clear = bool(_flag("ht_clear", "ht_stats_clear", "ht_support") or (
        (xg_h1 is not None and xg_h1 >= 1.3
         and shots_box is not None and shots_box >= 6)
        or (corners_h1 is not None and corners_h1 >= 6)))
    context_matched = _flag("context_matched")
    if context_matched is None:
        if phase == "EARLY":
            context_matched = bool(
                _flag("has_xg_10", "xg_10_complete")
                and _flag("has_weather", "weather_complete")
                and _flag("has_referee", "referee_complete"))
        elif phase == "HALF_TIME":
            context_matched = ht_clear
        else:
            context_matched = bool(
                _flag("has_weather", "weather_complete")
                or _flag("has_referee", "referee_complete")
                or ht_clear)

    p_secondary = _num("p_secondary_model", "p_model_alt",
                       "p_secondary", "secondary_prob")
    if p_secondary is not None and cal["calibrated"]:
        # p_secondary từ engine là p thô: calibration cùng alpha/market
        # như p chính, nếu không khoảng lệch model bị thổi bởi chính
        # shrinkage (phạt model_disagreement oan).
        p_secondary = _calibrate_logit(
            _clamp(p_secondary, 0.001, 0.999), p_implied, alpha=cal["alpha"])
    if p_secondary is None:
        model_gap = _num("model_disagreement", "model_gap",
                         "poisson_lightgbm_gap", "submodel_gap")
        if model_gap is not None:
            if abs(model_gap) > 1.0:
                model_gap = abs(model_gap) / 100.0
            p_secondary = p_cal - abs(model_gap)

    # Lọc đa giải: cúp quốc nội Lượt 1 cap THAM KHẢO ở scorer; chỉ
    # Lượt 2 sau XI chính thức (official_lineup/lineup_confirmed +
    # pha LINEUP_CONFIRMED trở đi) mới nâng tin cậy.
    comp_in = c.get("competition") or ctx.get("competition")
    if isinstance(comp_in, dict) and comp_in.get("kind"):
        competition = comp_in
    elif c.get("competition_kind") or ctx.get("competition_kind"):
        competition = {"kind": c.get("competition_kind")
                       or ctx.get("competition_kind")}
    else:
        competition = classify_competition(
            c.get("league") or ctx.get("league")
            or c.get("league_slug") or ctx.get("league_slug"),
            c.get("league_name") or ctx.get("league_name"))
    official_lineup = bool(_flag("official_lineup")
                           or lineup_confirmed)

    bet = BetCandidate(
        market_group=market_group,
        period=str(c.get("period") or "FT").upper(),
        selection=str(c.get("selection") or c.get("side") or ""),
        odds=odd,
        opposite_odds=opposite_odds,
        opening_odds=opening_odds,
        p_calibrated=p_cal,
        p_secondary_model=p_secondary,
        phase=phase,
        has_lineup=bool(lineup_confirmed),
        # Chưa có Lineup Shock thật thì không được cộng điểm XI: đặt 0.05
        # để điều kiện shock < 0.05 của code gốc không tự thỏa.
        lineup_shock=lineup_shock if lineup_shock is not None else 0.05,
        context_matched=bool(context_matched),
        competition_kind=competition.get("kind"),
        official_lineup=official_lineup,
        has_xg=bool(has_xg),
        has_corners=bool(has_corners),
        is_fallback=cand_fallback,
        is_quarter_line=quarter_line,
        conflict_tags=list(c.get("conflict_tags") or []),
    )
    confidence = calculate_confidence_score(
        bet, preferred_odd=preferred_odd)
    breakdown = confidence["breakdown"]
    score_parts = {"S_prob": breakdown["s_prob"], "S_edge": breakdown["s_edge"],
                   "S_market": breakdown["s_market"],
                   "S_context": breakdown["s_context"],
                   "P_risk": breakdown["p_risk"]}
    score = confidence["confidence_score"]
    label = confidence["badge"].split(" ", 1)[-1]
    p_implied = confidence["implied_prob"]
    edge_prob = confidence["edge"]
    odds_move = confidence["odds_change_ratio"]
    risk_parts = confidence["risk_parts"]
    # Lane nhãn L1/L2 (cổng ranker): EARLY/LINEUP trượt cổng dữ
    # kiện (bất định/stale/consensus/filter) thì fallback Tham khảo
    # nhẹ luôn, không dừng ở CÂN NHẮC như chuẩn HT cũ. Áp ngay ở
    # score_candidate để ranking/top2/shadow cùng một nhãn.
    label_gate_fails = list(confidence.get("label_gate_fails") or [])
    if phase in ("EARLY", "LINEUP_CONFIRMED") and label_gate_fails:
        # Thiếu XI/xG/góc hoặc candidate fallback: pick này là
        # fallback nhãn, payload/web không được nâng nhãn mạnh.
        cand_fallback = True
    gate_ok, gate_fails = _gate(
        {"odd": odd, "uncertainty": uncertainty,
         "stale_known": stale_known, "stale_sec": stale_sec,
         "consensus_known": consensus_known, "consensus": consensus,
         "candidate": c}, ctx, cfg)
    is_fallback = cand_fallback
    if phase in ("EARLY", "LINEUP_CONFIRMED") and not gate_ok:
        is_fallback = True
        for fail in gate_fails:
            if fail not in label_gate_fails:
                label_gate_fails.append("trượt cổng: " + fail)
        if label != "THAM KHẢO" or score > 59.0:
            risk_parts = dict(risk_parts)
            risk_parts.setdefault(
                "label_gate_cap", round(max(0.0, score - 59.0), 1))
            score = min(score, 59.0)
            label = "THAM KHẢO"
            confidence = dict(confidence)
            confidence.update({
                "confidence_score": score, "tier": "LOW",
                "badge": "⚪ THAM KHẢO",
                "display_label": "Tham khảo nhẹ",
                "label_gate_ok": False,
                "label_gate_fails": label_gate_fails,
                "label_capped": True, "is_fallback": True,
                "risk_parts": risk_parts})
    display_label = confidence.get("display_label") or label

    return {
        "candidate": deepcopy(c),
        "match_id": c.get("match_id") or (context or {}).get("match_id"),
        "market": c.get("market") or c.get("group"),
        "selection": c.get("selection") or c.get("side"),
        "family": market_family(c.get("market")),
        "period": str(c.get("period") or "FT").upper(),
        "side": c.get("side") or c.get("selection"),
        "line": c.get("line"),
        "odd": odd,
        "bookmaker": c.get("bookmaker"),
        "engine": candidate_engine(c),
        "script_tag": c.get("script_tag"),
        "p_win": round(p_win, 4), "p_push": round(p_push, 4),
        "p_lose": round(p_lose, 4),
        "p_raw": cal["p_raw"], "alpha": cal["alpha"], "p_cal": cal["p_cal"],
        "calibrated": cal["calibrated"],
        "calibration_chain": "p_raw %.3f -> alpha %.3f -> p_cal %.3f -> score %.1f -> %s"
            % (cal["p_raw"], cal["alpha"], cal["p_cal"], score,
               label),
        "W": round(w, 4),
        "W_definition": "W = p_win + 0.5*p_push (thắng hiệu dụng, "
                        "không phải tỷ lệ thắng thuần, không phải score)",
        "W_rank": round(w_rank, 4),
        "p_rank_win": round(p_rank_win, 4),
        "selection_shrinkage": shrink,
        "edge": round(edge, 4), "edge_raw": round(edge_raw, 4),
        "edge_bonus": round(edge_bonus, 4),
        "preferred_odd": preferred_odd,
        "preferred_odd_s_market_bonus": preferred_odd_s_market_bonus,
        "preferred_odd_utility_bonus": round(
            preferred_odd_utility_bonus, 4),
        "preferred_odd_shortfall_penalty": round(
            preferred_odd_shortfall_penalty, 4),
        "preferred_odd_utility_adjustment": round(
            preferred_odd_utility_adjustment, 4),
        "penalties": penalties,
        "penalty_total": round(sum(penalties.values()), 4),
        "utility": round(utility, 4),
        "score": score,
        "score_breakdown": score_parts,
        "score_formula": "Score=clamp(S_prob+S_edge+S_market+S_context-P_risk,0,100)",
        "confidence_label": label,
        "label": label,
        "display_label": display_label,
        "label_gate_ok": not label_gate_fails,
        "label_gate_fails": label_gate_fails,
        "label_capped": bool(confidence.get("label_capped")),
        "is_fallback": bool(is_fallback),
        "gate_ok": bool(gate_ok),
        "gate_fails": gate_fails,
        "has_xg": bool(has_xg),
        "has_corners": bool(has_corners),
        "official_lineup": bool(official_lineup),
        "p_implied": round(p_implied, 4),
        "edge_prob": round(edge_prob, 4),
        "score_detail": {
            "phase": phase, "safety_bonus": safety_bonus,
            "odds_move": odds_move, "lineup_confirmed": lineup_confirmed,
            "lineup_shock": lineup_shock, "ht_clear": ht_clear,
            "risk_parts": risk_parts,
            "confidence": confidence,
            "maxima": {"S_prob": 45, "S_edge": 25, "S_market": 15,
                       "S_context": 15, "P_risk": 25},
        },
        "competition": competition,
        "domestic_cup_cap": confidence.get("domestic_cup_cap"),
        "cap_reason": confidence.get("cap_reason"),
        "mu_model": mu_model, "mu_market": mu_market,
        "mu_rel_deviation": round(rel_mu, 4),
        "uncertainty": round(uncertainty, 4),
        "consensus": round(consensus, 4),
        "consensus_known": bool(consensus_known),
        "alt_distance": alt_distance,
        "stale_sec": stale_sec,
        "stale_known": bool(stale_known),
    }



# ------------------------------------------------------- cổng Tài thẻ
def _is_over_cards(scored_or_cand):
    c = scored_or_cand.get("candidate", scored_or_cand) \
        if isinstance(scored_or_cand, dict) else {}
    fam = scored_or_cand.get("family") or market_family(c.get("market"))
    return fam == "Card" and _is_over(c)


def _ctx_num(ctx, cand, *names):
    for src in (cand or {}, ctx or {}):
        for name in names:
            if isinstance(src, dict) and src.get(name) is not None:
                try:
                    return float(src[name])
                except (TypeError, ValueError):
                    pass
    return None


def _elo_diff(ctx, cand=None):
    v = _ctx_num(ctx, cand, "elo_diff", "eloDiff")
    if v is not None:
        return v
    for src in (cand or {}, ctx or {}):
        if not isinstance(src, dict):
            continue
        elo = src.get("elo")
        if isinstance(elo, dict) and elo.get("home") is not None \
                and elo.get("away") is not None:
            return _f(elo["home"]) - _f(elo["away"])
        h = src.get("home_elo", (src.get("home") or {}).get("elo")
                    if isinstance(src.get("home"), dict) else None)
        a = src.get("away_elo", (src.get("away") or {}).get("elo")
                    if isinstance(src.get("away"), dict) else None)
        if h is not None and a is not None:
            return _f(h) - _f(a)
    return None


def _cards_h1(ctx, cand=None):
    v = _ctx_num(ctx, cand, "cards_h1", "h1_cards", "ht_cards",
                 "cards_ht")
    if v is not None:
        return v
    h = _ctx_num(ctx, cand, "ht_home_cards", "home_cards_h1")
    a = _ctx_num(ctx, cand, "ht_away_cards", "away_cards_h1")
    if h is not None and a is not None:
        return h + a
    return None


def _score_diff_ht(ctx, cand=None):
    v = _ctx_num(ctx, cand, "score_diff_ht", "ht_score_diff",
                 "score_diff")
    if v is not None:
        return abs(v)
    h = _ctx_num(ctx, cand, "ht_home_score", "home_score_ht",
                 "home_score")
    a = _ctx_num(ctx, cand, "ht_away_score", "away_score_ht",
                 "away_score")
    if h is not None and a is not None:
        return abs(h - a)
    return None


def cards_gate(scored, ctx):
    """(allowed, reasons) cho Tài thẻ; họ khác luôn allowed."""
    if not _is_over_cards(scored):
        return True, []
    cand = scored.get("candidate") or {}
    phase = str((ctx or {}).get("phase") or cand.get("phase")
                or "EARLY").upper()
    period = str(scored.get("period") or cand.get("period")
                 or "FT").upper()
    reasons = []
    if phase in ("EARLY", "LINEUP_CONFIRMED", "LINEUP"):
        if scored.get("is_fallback") or not scored.get(
                "label_gate_ok", True):
            reasons.append("L1/L2 cấm Tài thẻ fallback")
        if not scored.get("gate_ok", True):
            reasons.append("Tài thẻ trượt cổng chính: "
                           + "; ".join(scored.get("gate_fails") or []))
        if _f(scored.get("edge")) < 0.04:
            reasons.append("edge Tài thẻ %.3f < 4%% rõ"
                           % _f(scored.get("edge")))
        if _f(scored.get("score")) < 65.0:
            reasons.append("confidence Tài thẻ %.1f < 65"
                           % _f(scored.get("score")))
        elo = _elo_diff(ctx, cand)
        if elo is None:
            reasons.append("thiếu Elo diff, fail-closed Tài thẻ L1/L2")
        elif abs(elo) >= 200:
            reasons.append("|Elo diff| %.0f >= 200" % abs(elo))
    elif phase == "HALF_TIME" and period in ("H2", "FT"):
        cards = _cards_h1(ctx, cand)
        diff = _score_diff_ht(ctx, cand)
        if cards is None:
            reasons.append("thiếu thẻ H1 thật, fail-closed Tài thẻ H2")
        elif cards < 2:
            reasons.append("H1 %.0f điểm thẻ < 2, cấm Tài thẻ H2" % cards)
        if diff is None:
            elo = _elo_diff(ctx, cand)
            if elo is None or abs(elo) >= 200:
                reasons.append("không chứng minh giằng co HT "
                               "(thiếu tỉ số HT/Elo cân)")
        elif diff > 1:
            reasons.append("HT chênh %.0f bàn, không giằng co" % diff)
    return not reasons, reasons


def ht_under_priority(scored, ctx):
    """Ưu tiên mềm HT: H1 0 thẻ + một chiều -> Xỉu thẻ/bàn/góc."""
    cand = scored.get("candidate") or {}
    phase = str((ctx or {}).get("phase") or cand.get("phase")
                or "").upper()
    if phase != "HALF_TIME":
        return 0.0, None
    cards = _cards_h1(ctx, cand)
    if cards is None or cards > 0:
        return 0.0, None
    diff = _score_diff_ht(ctx, cand)
    elo = _elo_diff(ctx, cand)
    one_sided = (diff is not None and diff >= 2) or \
        (elo is not None and abs(elo) >= 200)
    if not one_sided:
        return 0.0, None
    fam = scored.get("family") or market_family(cand.get("market"))
    if fam in ("Card", "OU", "Corner"):
        if _is_under(cand):
            return 0.03, "HT 0 thẻ một chiều: ưu tiên Xỉu thẻ/bàn/góc"
        if _is_over(cand):
            return -0.03, "HT 0 thẻ một chiều: hạ Tài thẻ/bàn/góc"
    return 0.0, None

# ------------------------------------------------------- Conflict Filter
def pair_conflict(a, b, context=None):
    """Hai kèo có mâu thuẫn logic không? Trả lý do (str) hoặc None.

    Dùng cho kèo chính/phụ: không ghép hai kèo ngược kịch bản.
    a, b là candidate dict thô (hoặc dict đã chấm có khóa 'candidate').
    """
    ca = a.get("candidate", a) if isinstance(a, dict) else a
    cb = b.get("candidate", b) if isinstance(b, dict) else b
    fa, fb = market_family(ca.get("market")), market_family(cb.get("market"))
    script = str((context or {}).get("script_tag") or "")
    parts = _script_parts(script) | _script_parts(ca.get("script_tag")) \
        | _script_parts(cb.get("script_tag"))
    press = bool(parts & {"home_press", "away_press", "home_dominant",
                          "away_dominant", "open_game", "end_to_end",
                          "home_pressure", "away_pressure", "home_edge",
                          "away_edge", "high_total"})

    def line(c):
        return _f(c.get("line"))

    pair = {(fa, fb), (fb, fa)}
    # BTTS No + Tài bàn sâu: muốn nhiều bàn mà một đội tịt ngòi là ngược nhau.
    if ("BTTS", "OU") in pair:
        btts = ca if fa == "BTTS" else cb
        ou = cb if fa == "BTTS" else ca
        if _is_no(btts) and _is_over(ou) and line(ou) >= 3.5:
            return "BTTS No mâu thuẫn Tài bàn %.1f (nhiều bàn mà một đội tịt ngòi)" % line(ou)
        if _is_yes(btts) and _is_under(ou) and line(ou) <= 1.5:
            return "BTTS Yes mâu thuẫn Xỉu bàn %.1f (hai đội ghi bàn mà tổng <=1)" % line(ou)
    # Kịch bản ép sân: Tài bàn + Xỉu góc hiệp 1 là ngược dòng trận.
    if press and ("OU", "Corner") in pair:
        ou = ca if fa == "OU" else cb
        cor = cb if fa == "OU" else ca
        if _is_over(ou) and _is_under(cor) and str(cor.get("period") or "FT").upper() == "H1":
            return "Kịch bản ép sân: Tài bàn ngược Xỉu góc hiệp 1"
    # Đội cửa trên chấp sâu + đội dưới được chấp góc sâu khi cửa trên ép biên.
    if ("HDC", "Corner") in pair:
        hdc = ca if fa == "HDC" else cb
        cor = cb if fa == "HDC" else ca
        fav_home = _is_home(hdc) and line(hdc) <= -1.5
        fav_away = _is_away(hdc) and line(hdc) <= -1.5
        if fav_home and _is_away(cor) and line(cor) >= 1.5:
            return "Chủ chấp sâu (ép biên) ngược khách được chấp góc sâu"
        if fav_away and _is_home(cor) and line(cor) >= 1.5:
            return "Khách chấp sâu (ép biên) ngược chủ được chấp góc sâu"
    # 1X2 một đội + chấp ngược sâu cho đội kia.
    if ("1X2", "HDC") in pair:
        m1 = ca if fa == "1X2" else cb
        hdc = cb if fa == "1X2" else ca
        if _is_home(m1) and _is_away(hdc) and line(hdc) <= -1.0:
            return "1X2 chủ thắng ngược khách chấp sâu"
        if _is_away(m1) and _is_home(hdc) and line(hdc) <= -1.0:
            return "1X2 khách thắng ngược chủ chấp sâu"
    # Cùng họ, cùng hiệp, hai cửa đối đầu trực tiếp.
    if fa == fb and str(ca.get("period") or "FT").upper() == str(cb.get("period") or "FT").upper():
        if (_is_over(ca) and _is_under(cb)) or (_is_under(ca) and _is_over(cb)):
            return "Hai cửa Tài/Xỉu đối đầu cùng thị trường %s" % fa
        if (_is_yes(ca) and _is_no(cb)) or (_is_no(ca) and _is_yes(cb)):
            return "Hai cửa Yes/No đối đầu cùng thị trường %s" % fa
        if (_is_home(ca) and _is_away(cb)) or (_is_away(ca) and _is_home(cb)):
            if fa in ("1X2", "HDC", "Corner", "Card"):
                return "Hai cửa chủ/khách đối đầu cùng thị trường %s" % fa
    # conflict_tags hướng kèo đối nghịch (gồm HOME_MORE_CORNERS/CARDS).
    tags_a = set(ca.get("conflict_tags") or [])
    tags_b = set(cb.get("conflict_tags") or [])
    for t in tags_a:
        if _OPPOSITE_TAGS.get(t) in tags_b:
            return "Hướng kèo đối nghịch: %s vs %s" % (t, _OPPOSITE_TAGS[t])
    # script_tag đối nghịch nhau (từng thành phần tag thật của engine).
    for part in _script_parts(ca.get("script_tag")):
        opp = _OPPOSITE_SCRIPTS.get(part, set()) \
            & _script_parts(cb.get("script_tag"))
        if opp:
            return "Kịch bản đối nghịch: %s vs %s" % (part, sorted(opp)[0])
    return None


def script_conflict(candidate, context=None):
    """Candidate có ngược kịch bản trận đã suy không? Trả lý do hoặc None.

    script_tag của engine mô tả KỊCH BẢN (mu tổng/ép sân/trọng tài),
    không mô tả hướng kèo, nên lọc theo hướng kèo so với kịch bản của
    chính engine đó (lane D sửa filter chết, audit P1-3):
    - high_total/high_cards + Xỉu line <= mu_model: ngược kịch bản nhiều.
    - low_total/low_cards + Tài line >= mu_model: ngược kịch bản ít.
    - home_edge/home_pressure + cửa khách chấp/đồng banh (line<=0) hoặc
      1X2 khách: ngược ép sân chủ; away_* đối xứng.
    - strict_ref + Xỉu thẻ line <= mu; lenient_ref + Tài thẻ >= mu.
    Chỉ lọc khi line nằm phía sai của mu model: kèo Xỉu line cao hơn mu
    vẫn hợp kịch bản (ăn nhờ line, không nhờ hướng).
    """
    ctx = context or {}
    c = candidate.get("candidate", candidate) \
        if isinstance(candidate, dict) else candidate
    tag = str(c.get("script_tag") or "")
    parts = _script_parts(tag)
    match_parts = _script_parts(ctx.get("script_tag"))
    # Tag nguyên khối đối nghịch kịch bản trận (candidate ngoài hệ).
    for part in parts:
        if (_OPPOSITE_SCRIPTS.get(part, set()) & match_parts) or any(
                part in _OPPOSITE_SCRIPTS.get(mp, set())
                for mp in match_parts):
            # Chỉ áp khi cùng họ thị trường với kịch bản trận hoặc tag
            # không phải tag engine thật (tránh goals high_total lọc
            # corners low_total: hai đại lượng khác nhau).
            if part in ("open_game", "tight_game", "end_to_end",
                        "low_block", "cagey", "home_press", "away_press"):
                return ("Kèo theo kịch bản '%s' ngược kịch bản trận '%s'"
                        % (tag, ctx.get("script_tag")))
    if tag and tag in set(ctx.get("conflicting_script_tags") or []):
        return "Kèo theo kịch bản '%s' nằm trong danh sách kịch bản bị loại" % tag
    family = market_family(c.get("market"))
    line = c.get("line")
    line = _f(line) if line is not None else None
    mu = _f(c.get("mu_model"))
    if not mu and (c.get("mu_home") is not None or c.get("mu_away") is not None):
        mu = _f(c.get("mu_home")) + _f(c.get("mu_away"))
    total_high = bool(parts & {"high_total", "high_cards"})
    total_low = bool(parts & {"low_total", "low_cards"})
    if family in ("OU", "Corner", "Card") and line is not None and mu > 0:
        if total_high and _is_under(c) and line <= mu:
            return ("Kịch bản %s (mu %.2f) ngược Xỉu %.1f"
                    % (tag, mu, line))
        if total_low and _is_over(c) and line >= mu:
            return ("Kịch bản %s (mu %.2f) ngược Tài %.1f"
                    % (tag, mu, line))
        if "strict_ref" in parts and family == "Card" \
                and _is_under(c) and line <= mu:
            return "Trọng tài nghiêm (strict_ref, mu thẻ %.2f) ngược Xỉu thẻ %.1f" % (mu, line)
        if "lenient_ref" in parts and family == "Card" \
                and _is_over(c) and line >= mu:
            return "Trọng tài nhẹ tay (lenient_ref, mu thẻ %.2f) ngược Tài thẻ %.1f" % (mu, line)
    if family in ("1X2", "HDC", "Corner", "Card"):
        home_script = bool(parts & {"home_edge", "home_pressure"})
        away_script = bool(parts & {"away_edge", "away_pressure"})
        if home_script and _is_away(c) and (line is None or line <= 0):
            return "Kịch bản chủ ép sân (%s) ngược cửa khách" % tag
        if away_script and _is_home(c) and (line is None or line <= 0):
            return "Kịch bản khách ép sân (%s) ngược cửa chủ" % tag
    if family == "BTTS":
        if "low_total" in parts and _is_yes(c):
            return "Kịch bản ít bàn (%s) ngược BTTS Yes" % tag
        if "high_total" in parts and _is_no(c):
            return "Kịch bản nhiều bàn (%s) ngược BTTS No" % tag
    anchor = ctx.get("anchor")
    if anchor:
        reason = pair_conflict(anchor, c, ctx)
        if reason:
            return "Ngược kèo chính đã chốt: " + reason
    return None


# ------------------------------------------------------- đa dạng / slate
def _diversity_penalty(scored, selected, cfg, slate_total=None):
    """Phạt đa dạng khi xếp top-N / chọn pick slate.

    - Cùng họ thị trường đã chọn nhiều: phạt tăng dần, vượt soft cap
      (40% của top-N hoặc của slate) phạt nặng hơn.
    - Cùng họ + hiệp + cửa (trùng gần như nguyên kèo): phạt thêm.
    - Cùng engine chiếm áp đảo: phạt nhẹ để engine khác chen vào khi
      utility chênh nhỏ; utility chênh lớn rõ vẫn thắng (không quota cứng).
    """
    if not selected:
        return 0.0, []
    reasons = []
    fam = Counter(s["family"] for s in selected)
    eng = Counter(s["engine"] for s in selected)
    same_fam = fam.get(scored["family"], 0)
    same_engine = eng.get(scored["engine"], 0)
    total_ref = slate_total or max(len(selected) + 1, 10)
    soft_cap = max(2, math.ceil(cfg["concentration_limit"] * total_ref))

    penalty = 0.0
    if same_fam >= 2:
        p = 0.006 * (same_fam - 1)
        penalty += p
        reasons.append("cùng họ %s đã có %d kèo (-%.3f)" % (scored["family"], same_fam, p))
    if same_fam >= soft_cap:
        p = 0.02 * (same_fam - soft_cap + 1)
        penalty += p
        reasons.append("vượt soft cap họ %s (%d/%d) (-%.3f)"
                       % (scored["family"], same_fam, soft_cap, p))
    same_triple = sum(1 for s in selected
                      if s["family"] == scored["family"]
                      and s["period"] == scored["period"]
                      and str(s["side"]).lower() == str(scored["side"]).lower())
    if same_triple:
        p = 0.01 * same_triple
        penalty += p
        reasons.append("trùng họ/hiệp/cửa x%d (-%.3f)" % (same_triple, p))
    engine_share = same_engine / max(len(selected), 1)
    if same_engine >= 2 and engine_share >= 0.5:
        p = 0.008 * (same_engine - 1)
        penalty += p
        reasons.append("engine %s đang chiếm %.0f%% (-%.3f)"
                       % (scored["engine"], engine_share * 100, p))
    return round(penalty, 4), reasons


def slate_report(picks, config=None) -> dict:
    """Concentration check toàn slate + phân bố engine/họ thị trường."""
    cfg = _cfg(config)
    picks = [p for p in picks if p]
    n = len(picks)
    fam = Counter(p["family"] for p in picks)
    eng = Counter(p["engine"] for p in picks)
    warnings = []
    needs_rerun = False
    for family, count in fam.most_common():
        share = count / n if n else 0.0
        if n >= 5 and share > cfg["concentration_limit"]:
            needs_rerun = True
            warnings.append(
                "TẬP TRUNG QUÁ MỨC: %.0f%% pick (%d/%d) cùng họ %s — dấu hiệu "
                "lỗi model, phải rerun/rà lại engine %s trước khi chốt."
                % (share * 100, count, n, family,
                   _ENGINE_BY_FAMILY.get(family, family)))
    for engine, count in eng.most_common():
        share = count / n if n else 0.0
        if n >= 5 and share > cfg["engine_dominance_limit"]:
            warnings.append(
                "Engine %s chiếm %.0f%% pick (%d/%d) — slate thiếu đa dạng "
                "Engine, kiểm tra hai engine còn lại có đang bị bỏ đói dữ kiện không."
                % (engine, share * 100, count, n))
    missing_engines = [e for e in ENGINES if eng.get(e, 0) == 0] if n >= 6 else []
    if missing_engines:
        warnings.append("Slate không có pick nào từ engine: %s."
                        % ", ".join(missing_engines))
    return {
        "total_picks": n,
        "family_distribution": dict(fam),
        "engine_distribution": {e: eng.get(e, 0) for e in ENGINES},
        "family_share": {k: round(v / n, 3) if n else 0 for k, v in fam.items()},
        "engine_share": {e: round(eng.get(e, 0) / n, 3) if n else 0 for e in ENGINES},
        "concentration_warnings": warnings,
        "needs_rerun": needs_rerun,
        "exposure_note": ("Phơi nhiễm họ thị trường: " + ", ".join(
            "%s %d/%d (%.0f%%)" % (k, v, n, v / n * 100 if n else 0)
            for k, v in fam.most_common())) if n else "Slate trống.",
    }


# ------------------------------------------------------- cổng nhãn Mạnh
def _gate(scored, context, cfg):
    """Kiểm cổng dữ kiện cho trần nhãn. Trả (qua_cổng, [lý do]).

    HT/IN_PLAY: cổng chỉ hạ trần TÍN CAO xuống CÂN NHẮC (chuẩn cũ).
    EARLY/LINEUP: trượt cổng là fallback Tham khảo nhẹ (áp ở
    score_candidate/rank_*). Odd thấp không phải lỗi cổng trừ khi
    người dùng bật filter min_odd riêng. Missing chỉ tính trường
    liên quan nhãn (XI/xG/góc/live): thiếu thời tiết/trọng tài/elo/
    market phụ đã vào uncertainty/context, không chặn nhãn mạnh
    khi XI/xG/góc đã đủ (trace vẫn ghi đủ missing).
    """
    ctx = context or {}
    fails = []
    if cfg.get("min_odd_filter_enabled") \
            and scored["odd"] < cfg["min_odd"]:
        fails.append("odd %.2f < filter người dùng %.2f"
                     % (scored["odd"], cfg["min_odd"]))
    if scored["uncertainty"] > cfg["max_uncertainty"]:
        fails.append("bất định %.2f > %.2f" % (scored["uncertainty"], cfg["max_uncertainty"]))
    if scored.get("stale_known") and scored["stale_sec"] > cfg["max_stale_sec"]:
        fails.append("odds cũ %.0fs > %.0fs" % (scored["stale_sec"], cfg["max_stale_sec"]))
    if scored.get("consensus_known") and scored["consensus"] < cfg["min_consensus"]:
        fails.append("consensus %.2f < %.2f" % (scored["consensus"], cfg["min_consensus"]))
    cand = scored.get("candidate") or {}
    missing = list(ctx.get("missing_fields") or ctx.get("missing")
                   or []) + list(cand.get("missing_fields")
                                 or cand.get("missing") or [])
    relevant = []
    for item in missing:
        name = str(item)
        low = name.lower()
        if ("xg_layers" in low or low.endswith(".xg") or low == "xg"
                or low.endswith(".corners") or "corner_layers" in low
                or "start_xi" in low or "lineup" in low
                or low.startswith("live.")):
            if name not in relevant:
                relevant.append(name)
    if relevant and not ctx.get("data_complete"):
        fails.append("thiếu dữ kiện: %s" % ", ".join(relevant))
    return (not fails), fails


_BADGE_BY_LABEL = {"TÍN CAO": "🟢 TÍN CAO", "CÂN NHẮC": "🟡 CÂN NHẮC",
                   "THAM KHẢO": "⚪ THAM KHẢO"}
_TIER_BY_LABEL = {"TÍN CAO": "HIGH", "CÂN NHẮC": "MEDIUM",
                  "THAM KHẢO": "LOW"}


def _display_label(label, phase):
    if label == "TÍN CAO":
        return "Kèo nên vào"
    if label == "CÂN NHẮC":
        return "Cân nhắc"
    return ("Tham khảo nhẹ"
            if str(phase or "").upper()
            in ("EARLY", "LINEUP_CONFIRMED", "LINEUP")
            else "Tham khảo")


def _cap_pick_label(pick, phase, reasons):
    """Cap pick EARLY/LINEUP xuống THAM KHẢO/Tham khảo nhẹ, score
    <=59, đồng bộ badge/tier/confidence lồng nhau. Trả label."""
    pick["score"] = min(_f(pick.get("score")), 59.0)
    pick["confidence_label"] = "THAM KHẢO"
    pick["label"] = "THAM KHẢO"
    pick["display_label"] = "Tham khảo nhẹ"
    pick["label_capped"] = True
    pick["is_strong"] = False
    pick["is_fallback"] = True
    fails = list(pick.get("label_gate_fails") or [])
    for reason in reasons or []:
        if reason not in fails:
            fails.append(reason)
    pick["label_gate_fails"] = fails
    pick["label_gate_ok"] = False
    conf = ((pick.get("score_detail") or {}).get("confidence")
            if isinstance(pick.get("score_detail"), dict) else None)
    if isinstance(conf, dict):
        conf.update({"confidence_score": pick["score"], "tier": "LOW",
                     "badge": "⚪ THAM KHẢO",
                     "display_label": "Tham khảo nhẹ",
                     "label_gate_ok": False,
                     "label_gate_fails": fails,
                     "label_capped": True, "is_fallback": True})
    return "THAM KHẢO"


def _describe(scored):
    line = scored["line"]
    line_txt = (" %s" % line) if line not in (None, "") else ""
    return "%s %s%s %s @%.2f (%s, engine %s)" % (
        scored["family"], scored["side"], line_txt, scored["period"],
        scored["odd"], scored["bookmaker"] or "?", scored["engine"])


def _outcome_text(scored):
    fam, side, line = scored["family"], str(scored["side"]), scored["line"]
    period = "hiệp 1" if scored["period"] == "H1" else "cả trận"
    if fam == "OU":
        what = "tổng bàn thắng %s" % period
    elif fam == "Corner":
        what = "tổng phạt góc %s" % period
    elif fam == "Card":
        what = "tổng thẻ %s" % period
    elif fam == "BTTS":
        what = "hai đội cùng ghi bàn %s" % period
    elif fam == "HDC":
        what = "kết quả chấp châu Á %s" % period
    else:
        what = "kết quả 1X2 %s" % period
    return ("Thắng khi %s nghiêng về cửa %s%s; hòa tiền (push) khi chạm đúng "
            "line nguyên/hoàn kèo theo luật nhà cái; thua khi ngược lại."
            % (what, side, (" %s" % line) if line not in (None, "") else ""))


def _trace(pick, runner_up, context, cfg, gate_fails, filtered, ranking):
    ctx = context or {}
    pen = pick["penalties"]
    pen_txt = ", ".join("%s -%.3f" % (k, v) for k, v in pen.items() if v > 0) or "không khoản phạt đáng kể"
    if runner_up:
        why = (
            "Runner-up là %s: W %.1f%%, edge %+.1f%%, utility %.3f. Kèo chốt "
            "utility %.3f (chênh %+.3f) nhờ W %.1f%% và tổng phạt %.3f so với "
            "%.3f của runner-up. Edge không quyết định: thưởng edge bị cap ở "
            "+%.3f nên kèo edge cao mà W thấp/bất định cao không lật được."
            % (_describe(runner_up), runner_up["W"] * 100, runner_up["edge"] * 100,
               runner_up["utility"], pick["utility"],
               pick["utility"] - runner_up["utility"], pick["W"] * 100,
               pick["penalty_total"], runner_up["penalty_total"], pick["edge_bonus"]))
    else:
        why = "Không có runner-up hợp lệ sau Conflict Filter; đây là kèo duy nhất còn lại."
    missing = ctx.get("missing_fields") or ctx.get("missing") or \
        (pick.get("candidate") or {}).get("missing") or []
    eng_dist = Counter(r["engine"] for r in ranking)
    fam_dist = Counter(r["family"] for r in ranking)
    return {
        "kich_ban_so": (
            "Kịch bản trận: %s (script_tag=%s). Mu model %.2f%s. Xác suất "
            "nội suy từ toàn bộ thông số: thắng thuần %.1f%%, hòa tiền "
            "%.1f%%, thua %.1f%% -> W = p_win + 0.5*p_push = %.1f%% "
            "(W không phải tỷ lệ thắng thuần)."
            % (ctx.get("script") or "theo thông số hai đội và thị trường",
               ctx.get("script_tag") or pick["script_tag"] or "n/a",
               pick["mu_model"],
               (" so với mu thị trường %.2f (lệch tương đối %.1f%%)"
                % (pick["mu_market"], pick["mu_rel_deviation"] * 100))
               if pick["mu_market"] else
               " (chưa có mu thị trường thật để so, không ghi 0.00)",
               pick["p_win"] * 100, pick["p_push"] * 100, pick["p_lose"] * 100,
               pick["W"] * 100)
            + " Calibration: %s%s. Chấm điểm/nhãn dùng p_cal, không dùng p_raw."
              % ("p_raw %.3f -> alpha %.3f -> p_cal %.3f -> score %.1f -> %s"
                 % (pick.get("p_raw", 0), pick.get("alpha", 1),
                    pick.get("p_cal", 0), pick["score"],
                    pick.get("confidence_label")),
                 "" if pick.get("calibrated") else " (engine chưa calibration)")),
        "ung_ho": (
            "Ủng hộ: thắng thuần %.1f%%, hòa tiền %.1f%%, W %.1f%% ở odd "
            "%.2f, %s, edge EV %+.1f%% (chỉ tính thưởng phụ có cap "
            "+%.3f, utility xếp theo W_rank %.1f%% đã shrink chống "
            "winner's curse). Score %.1f/100 (%s) = "
            "S_prob %.1f + S_edge %.1f + S_market %.1f + S_context %.1f "
            "- P_risk %.1f; utility %.3f. Score không phải xác suất thắng "
            "và không phải W."
            % (pick["p_win"] * 100, pick["p_push"] * 100,
               pick["W"] * 100, pick["odd"],
               ("consensus %.2f" % pick["consensus"])
               if pick.get("consensus_known") else
               "consensus chưa rõ (nguồn không cấp, không giả vờ 0.50)",
               pick["edge"] * 100, pick["edge_bonus"],
               pick.get("W_rank", pick["W"]) * 100, pick["score"],
               pick.get("confidence_label"),
               pick["score_breakdown"]["S_prob"],
               pick["score_breakdown"]["S_edge"],
               pick["score_breakdown"]["S_market"],
               pick["score_breakdown"]["S_context"],
               pick["score_breakdown"]["P_risk"], pick["utility"])),
        "phan_bien": (
            "Phản biện: tổng phạt %.3f (%s). Bất định %.2f, %s, "
            "alt-line cách %.2f bước. %s"
            % (pick["penalty_total"], pen_txt, pick["uncertainty"],
               ("odds cũ %.0fs" % pick["stale_sec"])
               if pick.get("stale_known") else
               "tuổi odds chưa rõ (nguồn không cấp age_sec)",
               pick["alt_distance"],
               ("Trượt cổng dữ kiện (hạ trần nhãn): " + "; ".join(gate_fails) + ".")
               if gate_fails else "Qua đủ cổng dữ kiện.")),
        "vi_sao_thang_runner_up": why,
        "thang_hoa_thua_va_thieu": (
            "%s Tỷ lệ ăn: thắng %.1f%% / hòa tiền %.1f%% / thua %.1f%%. "
            "Dữ kiện thiếu: %s. Kèo bị Conflict Filter loại: %d. Phân bố "
            "top-%d theo engine %s, theo họ thị trường %s."
            % (_outcome_text(pick), pick["p_win"] * 100, pick["p_push"] * 100,
               pick["p_lose"] * 100,
               ", ".join(map(str, missing)) if missing else "không ghi nhận thiếu",
               len(filtered), len(ranking), dict(eng_dist), dict(fam_dist))),
    }


def shadow_log_entries(scored_list, context=None, pick=None):
    """Shadow log để chấm calibration sau: mọi candidate đã chấm, outcome
    để trống chờ kết quả thật. Ghi p_raw/alpha/p_cal/score/nhãn/engine."""
    ctx = context or {}
    entries = []
    for s in scored_list:
        entries.append({
            "match_id": s["match_id"], "phase": ctx.get("phase"),
            "engine": s["engine"], "market": s["market"],
            "family": s["family"], "period": s["period"],
            "side": s["side"], "line": s["line"], "odd": s["odd"],
            "bookmaker": s["bookmaker"],
            "p_raw": s["p_raw"], "alpha": s["alpha"], "p_cal": s["p_cal"],
            "p_market": (s.get("candidate") or {}).get("p_market"),
            "round_id": ctx.get("round_id"),
            "calibrated": s["calibrated"],
            "p_win": s["p_win"], "p_push": s["p_push"], "p_lose": s["p_lose"],
            "W": s["W"], "score": s["score"],
            "confidence_label": s["confidence_label"],
            "display_label": s.get("display_label"),
            "is_fallback": bool(s.get("is_fallback")),
            "label_gate_fails": s.get("label_gate_fails", []),
            "is_pick": bool(pick is not None and s is pick),
            "outcome": None,  # win/push/lose điền khi có kết quả thật
        })
    return entries


def append_shadow_log(path, entries):
    """Ghi nối shadow log dạng JSONL (tạo thư mục nếu cần). Trả số dòng."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return len(entries)


# ------------------------------------------------------- xếp hạng 1 trận
def _period_closed_reason(scored, ctx):
    """Period đã chốt theo pha/phút: H1 khi HT hoặc phút>=43, mọi period
    khi FULL_TIME. Candidate H1 đã chốt bị loại cứng, không fallback
    (lane C P0-1: pick kèo H1 đã chốt với W bịa 0.92)."""
    phase = str(ctx.get("phase") or scored["candidate"].get("phase")
                or "").upper()
    minute = ctx.get("minute")
    if minute is None:
        minute = scored["candidate"].get("minute")
    try:
        minute = int(minute) if minute is not None else None
    except (TypeError, ValueError):
        minute = None
    period = scored["period"]
    if phase in ("FULL_TIME", "FT", "FINISHED"):
        return "trận đã kết thúc (FULL_TIME), period %s đã chốt" % period
    if period == "H1" and phase == "HALF_TIME":
        return "period H1 đã chốt ở HALF_TIME"
    if period == "H1" and minute is not None and minute >= 43:
        return "period H1 sắp chốt (phút %d >= 43)" % minute
    if period == "H2" and phase in ("EARLY", "LINEUP_CONFIRMED"):
        return None  # kèo H2 trước trận là hợp lệ nếu nhà cái mở
    return None


def _universe(candidates, eligible, cfg, ctx):
    target = int(cfg.get("candidates_target") or 50)
    n = len(candidates)
    preferred_odd_count = sum(
        1 for c in candidates
        if isinstance(c, dict)
        and _f(c.get("odd", c.get("odds"))) >= cfg["preferred_odd"])
    warning = None
    if n < target:
        warning = ("Candidate universe hụt: %d/%d candidate/trận "
                   "(pool sau filter: %d; odd ưu tiên >=%.2f: %d). "
                   "Snapshot/payload hiện tại chỉ có từng này line thật; "
                   "không bịa alt-line. Cần ladder alt-line thật từ "
                   "backend để đạt ~%d."
                   % (n, target, len(eligible), cfg["preferred_odd"],
                      preferred_odd_count, target))
    from collections import Counter as _Counter
    by_market = dict(_Counter(
        "%s.%s" % (str(c.get("market_group") or c.get("market")
                       or "?").upper(),
                   str(c.get("period") or "FT").upper())
        for c in candidates if isinstance(c, dict)))
    return {"candidate_count": n, "eligible_count": len(eligible),
            "candidates_by_market_period": by_market, "capped": False,
            "preferred_odd": cfg["preferred_odd"],
            "preferred_odd_count": preferred_odd_count,
            "min_odd_filter_enabled": cfg["min_odd_filter_enabled"],
            "min_odd": cfg["min_odd"],
            "candidates_target": target,
            "shortfall": max(0, target - n), "warning": warning}


def _fail_result(ctx, cfg, candidates, filtered, reason, shadow=None):
    return {"match_id": ctx.get("match_id"), "phase": ctx.get("phase"),
            "pick": None, "top_picks": [], "runner_up": None,
            "ranking": [], "filtered": filtered,
            "label": "THAM KHẢO", "confidence_label": "THAM KHẢO",
            "display_label": _display_label("THAM KHẢO",
                                            ctx.get("phase")),
            "label_gate_ok": False, "label_gate_fails": [reason],
            "score": None, "is_strong": False, "is_fallback": True,
            "fail_closed": True, "gate_fails": [reason],
            "trace": None, "error": reason,
            "shadow_log": shadow or [],
            "candidate_universe": _universe(candidates, [], cfg, ctx)}


def _top_picks_from_ranking(ranking, ctx, max_picks=2):
    """Top 1-2 từ ranking utility: kèo 2 không xung đột kèo 1
    (pair_conflict) và khác họ thị trường+period. Không max-score."""
    picks = []
    for entry in ranking:
        if len(picks) >= max_picks:
            break
        if any(entry["family"] == p["family"]
               and entry["period"] == p["period"] for p in picks):
            continue
        if any(pair_conflict(p["candidate"], entry["candidate"], ctx)
               for p in picks):
            continue
        pick = deepcopy(entry)
        pick["rank"] = len(picks) + 1
        picks.append(pick)
    return picks


def rank_candidates(candidates, context=None, config=None, top_n=None) -> dict:
    """Xếp hạng candidate của 1 trận/1 pha, xuất đúng 1 pick chính.

    Luật hiện hành:
    - odd >= 1.8 là điểm cộng ưu tiên trong S_market, không chặn cứng;
      mọi cửa ngon odd thấp hơn vẫn vào pool. Chỉ khi người dùng bật
      filter min_odd riêng mà không cửa nào qua mới pick=None kèm lý do.
    - Period H1 đã chốt (HT/phút>=43) bị loại cứng.
    - Chọn theo utility có selection shrinkage, không max-edge/max-score.
    - Candidate universe hụt so với target 50 thì cảnh báo rõ.
    """
    cfg = _cfg(config)
    ctx = context or {}
    top_n = int(top_n or cfg["top_n"])
    candidates = list(candidates or [])
    if not candidates:
        return _fail_result(ctx, cfg, candidates, [],
                            "no_candidates: engine chưa trả kèo nào "
                            "cho trận này (thiếu dữ kiện/odds, không bịa)")

    scored_all = [score_candidate(c, ctx, cfg) for c in candidates]
    kept, filtered = [], []
    for s in scored_all:
        closed = _period_closed_reason(s, ctx)
        if closed:
            filtered.append({"candidate": s["candidate"], "reason": closed,
                             "family": s["family"], "engine": s["engine"],
                             "filter": "period_closed"})
            continue
        reason = script_conflict(s["candidate"], ctx)
        if reason:
            filtered.append({"candidate": s["candidate"], "reason": reason,
                             "family": s["family"], "engine": s["engine"],
                             "filter": "conflict"})
        else:
            kept.append(s)
    conflict_fallback = False
    if not kept:
        # Chỉ lấy lại candidate bị lọc xung đột kịch bản; period đã chốt
        # không bao giờ được hồi sinh.
        kept = [s for s in scored_all
                if not _period_closed_reason(s, ctx)]
        conflict_fallback = bool(kept)
    if not kept:
        return _fail_result(
            ctx, cfg, candidates, filtered,
            "fail_closed: mọi candidate thuộc period đã chốt "
            "(H1 ở HT/phút>=43 hoặc trận đã kết thúc)",
            shadow=shadow_log_entries(scored_all, ctx))

    if cfg["min_odd_filter_enabled"]:
        eligible = [s for s in kept if s["odd"] >= cfg["min_odd"]]
    else:
        eligible = list(kept)
    if not eligible:
        return _fail_result(
            ctx, cfg, candidates, filtered,
            "user_filter: không candidate nào odd>=%.2f (cao nhất %.2f); "
            "filter min_odd do người dùng bật riêng, tắt filter để xét "
            "mọi cửa hoặc giữ kèo cũ SWR nếu có"
            % (cfg["min_odd"], max(s["odd"] for s in kept)),
            shadow=shadow_log_entries(scored_all, ctx))
    # Cổng Tài thẻ: loại khỏi pool (không chỉ cap nhãn) khi trượt;
    # ghi filtered để trace/shadow nói rõ, không hồi sinh fallback.
    gated = []
    for s in eligible:
        allowed, reasons = cards_gate(s, ctx)
        if allowed:
            gated.append(s)
        else:
            filtered.append({"candidate": s["candidate"],
                             "reason": "; ".join(reasons),
                             "family": s["family"],
                             "engine": s["engine"],
                             "filter": "cards_gate"})
    if eligible and not gated:
        return _fail_result(
            ctx, cfg, candidates, filtered,
            "cards_gate: mọi candidate là Tài thẻ trượt cổng "
            "(L1/L2 fallback/edge/confidence/Elo hoặc HT H1<2 thẻ/"
            "không giằng co); giữ kèo cũ SWR, không pick fallback",
            shadow=shadow_log_entries(scored_all, ctx))
    eligible = gated
    # Chặn pick phi lý: EV > +60%/đơn vị ở thị trường thanh khoản là
    # dấu hiệu dữ liệu/calibration hỏng (Villa -1 H1 edge +797%),
    # không phải lợi thế thật. Loại cứng, ghi filtered, không hồi sinh.
    sane = []
    for s in eligible:
        if _f(s.get("edge")) > 0.60:
            filtered.append({"candidate": s["candidate"],
                             "reason": "edge EV %.1f%% phi lý (>60%%), "
                             "nghi calibration/devig hỏng"
                             % (_f(s.get("edge")) * 100),
                             "family": s["family"],
                             "engine": s["engine"],
                             "filter": "implausible_edge"})
        else:
            sane.append(s)
    if eligible and not sane:
        return _fail_result(
            ctx, cfg, candidates, filtered,
            "implausible_edge: mọi candidate có EV phi lý >60%; "
            "giữ kèo cũ SWR, không pick",
            shadow=shadow_log_entries(scored_all, ctx))
    eligible = sane
    pool = eligible

    ranking, remaining = [], list(pool)
    while remaining and len(ranking) < top_n:
        best, best_adj, best_pen, best_reasons = None, None, 0.0, []
        for s in remaining:
            pen, reasons = _diversity_penalty(s, ranking, cfg, slate_total=top_n)
            ht_adj, ht_reason = ht_under_priority(s, ctx)
            adj = s["utility"] - pen + ht_adj
            if best_adj is None or adj > best_adj:
                best, best_adj, best_pen, best_reasons = s, adj, pen, reasons
        entry = deepcopy(best)
        _ht_adj, _ht_reason = ht_under_priority(best, ctx)
        entry["ht_under_priority"] = _ht_adj
        if _ht_reason:
            entry["ht_under_priority_reason"] = _ht_reason
        entry["diversity_penalty"] = best_pen
        entry["diversity_reasons"] = best_reasons
        entry["adjusted_utility"] = round(best_adj, 4)
        entry["rank"] = len(ranking) + 1
        ranking.append(entry)
        remaining.remove(best)

    pick = ranking[0]
    runner_up = ranking[1] if len(ranking) > 1 else None
    gate_ok, gate_fails = _gate(pick, ctx, cfg)
    phase = str(ctx.get("phase")
                or (pick.get("candidate") or {}).get("phase")
                or "").upper()
    pre_label = phase in ("EARLY", "LINEUP_CONFIRMED", "LINEUP")
    is_fallback = bool(conflict_fallback or not gate_ok
                       or (pre_label and pick.get("is_fallback")))
    label = pick.get("confidence_label") or confidence_label(pick["score"])
    label_capped = bool(pick.get("label_capped"))
    if pre_label and (conflict_fallback or not gate_ok
                      or pick.get("is_fallback")
                      or not pick.get("label_gate_ok", True)):
        # Fallback/trượt cổng/thiếu XI-xG-góc ở L1/L2: Tham khảo
        # nhẹ luôn, kể cả khi score gốc đủ CÂN NHẮC/TÍN CAO.
        reasons = (["kèo fallback xung đột kịch bản"]
                   if conflict_fallback else []) + [
                       "trượt cổng: " + f for f in gate_fails]
        label = _cap_pick_label(pick, phase, reasons)
        label_capped = True
        is_fallback = True
    elif label == "TÍN CAO" and (not gate_ok or conflict_fallback):
        # HT/IN_PLAY giữ chuẩn cũ: chỉ hạ trần xuống CÂN NHẮC.
        label = "CÂN NHẮC"
        label_capped = True
        pick["confidence_label"] = label
        pick["label"] = label
        pick["display_label"] = _display_label(label, phase)
    is_strong = label == "TÍN CAO"
    pick["confidence_label"] = label
    pick["label_capped"] = label_capped
    pick["label"] = label
    pick["display_label"] = pick.get("display_label") \
        or _display_label(label, phase)
    pick["is_strong"] = is_strong
    pick["is_fallback"] = is_fallback
    pick["description"] = _describe(pick)
    ranking[0] = pick
    top_picks = _top_picks_from_ranking(ranking, ctx, max_picks=2)
    if top_picks:
        top_picks[0] = pick
    if pre_label and conflict_fallback:
        for extra in top_picks[1:]:
            _cap_pick_label(extra, phase,
                            ["kèo fallback xung đột kịch bản"])
    shadow = shadow_log_entries(scored_all, ctx)
    for entry in shadow:
        if (entry["family"], entry["period"], str(entry["side"]), entry["line"],
                entry["odd"]) == (pick["family"], pick["period"],
                                  str(pick["side"]), pick["line"], pick["odd"]):
            entry["is_pick"] = True
            entry["confidence_label"] = label
            break
    universe = _universe(candidates, eligible, cfg, ctx)

    return {
        "match_id": ctx.get("match_id") or pick["match_id"],
        "phase": ctx.get("phase"),
        "pick": pick,
        "top_picks": top_picks,
        "runner_up": runner_up,
        "ranking": ranking,
        "filtered": filtered,
        "label": label,
        "confidence_label": label,
        "display_label": pick.get("display_label"),
        "label_gate_ok": pick.get("label_gate_ok", True),
        "label_gate_fails": pick.get("label_gate_fails", []),
        "score": pick["score"],
        "is_strong": is_strong,
        "is_fallback": is_fallback,
        "fail_closed": False,
        "gate_fails": gate_fails,
        "trace": _trace(pick, runner_up, ctx, cfg, gate_fails, filtered, ranking),
        "shadow_log": shadow,
        "candidate_universe": universe,
        "warnings": [universe["warning"]] if universe["warning"] else [],
        "engine_distribution_top": dict(Counter(r["engine"] for r in ranking)),
        "family_distribution_top": dict(Counter(r["family"] for r in ranking)),
    }


def select_top_picks(candidates, max_picks=2, min_odd=None, phase=None,
                     minute=None, context=None, config=None):
    """Top 1-2 từ BetCandidate qua ranker utility duy nhất.

    Mặc định không lọc odd. Truyền min_odd là bật filter riêng của
    người dùng. p_calibrated của BetCandidate là p_win ĐÃ calibration
    (không phải W); p_push tách riêng. Trả dict tương thích
    calculate_confidence_score (badge/confidence_score/model_prob/
    edge...) cộng p_win/p_push/p_lose/W/utility/engine.
    """
    cfg = _cfg(config)
    if min_odd is not None:
        cfg["min_odd"] = float(min_odd)
        cfg["min_odd_filter_enabled"] = True
    ctx = dict(context or {})
    if phase:
        ctx.setdefault("phase", phase)
    if minute is not None:
        ctx.setdefault("minute", minute)
    dicts = []
    for c in candidates or []:
        if isinstance(c, dict):
            dicts.append(c)
            continue
        family = {"CORNERS": "Corner", "CARDS": "Card"}.get(
            str(c.market_group).upper().split("_")[0],
            str(c.market_group).upper().split("_")[0])
        p_win = _clamp(_f(c.p_calibrated), 0.001, 0.999)
        p_push = _clamp(_f(getattr(c, "p_push", 0.0)), 0.0, 1.0 - p_win)
        dicts.append({
            "market": family, "market_group": c.market_group,
            "period": c.period, "selection": c.selection,
            "side": getattr(c, "side", None) or c.selection,
            "line": getattr(c, "line", None), "odd": c.odds,
            "p_win": p_win, "p_push": p_push,
            "p_lose": max(0.0, 1.0 - p_win - p_push),
            "p_cal": p_win, "alpha": 1.0,
            "p_market": None,
            "opposite_odds": list(c.opposite_odds or []),
            "opening_odd": c.opening_odds,
            "p_secondary_model": c.p_secondary_model,
            "phase": c.phase, "lineup_confirmed": c.has_lineup,
            "official_lineup": bool(
                getattr(c, "official_lineup", False) or c.has_lineup),
            "has_xg": bool(getattr(c, "has_xg", False)),
            "has_corners": bool(getattr(c, "has_corners", False)),
            "is_fallback": bool(getattr(c, "is_fallback", False)),
            "competition_kind": getattr(c, "competition_kind", None),
            "lineup_shock": c.lineup_shock,
            "context_matched": c.context_matched,
            "conflict_tags": list(c.conflict_tags or []),
            "engine": getattr(c, "engine", None),
            "script_tag": getattr(c, "script_tag", None),
            "mu_model": getattr(c, "mu_model", None),
            "uncertainty": getattr(c, "uncertainty", 0.30),
            "consensus_known": False, "stale_known": False,
        })
        # p_market devig thật từ opposite_odds để shrinkage/edge đúng.
        from .confidence_scorer import devig_odds
        dicts[-1]["p_market"] = devig_odds(c.odds, list(c.opposite_odds or [])) \
            if not isinstance(c, dict) else None
        dicts[-1]["p_implied"] = dicts[-1]["p_market"]
    if dicts and not ctx.get("phase"):
        ctx["phase"] = dicts[0].get("phase") or "EARLY"
    result = rank_candidates(dicts, ctx, cfg)
    out = []
    for pick in result.get("top_picks", [])[:max_picks]:
        conf = pick["score_detail"]["confidence"]
        item = dict(conf)
        item.update({
            "rank": pick["rank"],
            "market_group": (pick["candidate"].get("market_group")
                             or pick["family"]),
            "period": pick["period"], "selection": pick["selection"],
            "odds": pick["odd"], "engine": pick["engine"],
            "p_win": pick["p_win"], "p_push": pick["p_push"],
            "p_lose": pick["p_lose"], "W": pick["W"],
            "W_definition": pick["W_definition"],
            "p_cal": pick["p_cal"], "utility": pick["utility"],
            "confidence_label": pick["confidence_label"],
            "confidence_score": pick["score"],
            "display_label": pick.get("display_label"),
            "label_gate_ok": pick.get("label_gate_ok", True),
            "label_gate_fails": pick.get("label_gate_fails", []),
            "is_fallback": bool(pick.get("is_fallback")),
            "tier": _TIER_BY_LABEL.get(pick["confidence_label"],
                                       conf.get("tier")),
            "badge": _BADGE_BY_LABEL.get(pick["confidence_label"],
                                         conf.get("badge")),
            "conflict_tags": list(
                pick["candidate"].get("conflict_tags") or []),
        })
        out.append(item)
    return out


# ------------------------------------------------------- xếp hạng toàn slate
def rank_slate(matches, config=None) -> dict:
    """Xếp pick cho nhiều trận cùng pha, có concentration + đa dạng Engine.

    Cùng đường rank_candidates cho từng trận (odd>=1.8 điểm cộng ưu
    tiên, filter min_odd chỉ khi bật riêng, period đã chốt, conflict,
    utility shrinkage); phạt đa dạng slate chỉ lật kèo
    khi chênh utility nhỏ. Trận fail-closed giữ pick=None + lý do,
    không bịa kèo thay thế.
    """
    cfg = _cfg(config)
    if isinstance(matches, dict):
        items = [{"context": dict(v.get("context") or {}, match_id=k),
                  "candidates": v.get("candidates") or []}
                 for k, v in matches.items()]
    else:
        items = list(matches or [])

    prepared = []
    for item in items:
        ctx = item.get("context") or {}
        cands = item.get("candidates") or []
        scored = [score_candidate(c, ctx, cfg) for c in cands]
        kept = [s for s in scored
                if not _period_closed_reason(s, ctx)
                and not script_conflict(s["candidate"], ctx)]
        conflict_fallback = False
        if not kept:
            kept = [s for s in scored if not _period_closed_reason(s, ctx)]
            conflict_fallback = bool(kept)
        eligible = ([s for s in kept if s["odd"] >= cfg["min_odd"]]
                    if cfg["min_odd_filter_enabled"] else list(kept))
        best_util = max((s["utility"] for s in eligible), default=-9)
        prepared.append({"context": ctx, "candidates": cands,
                         "eligible": eligible, "best_util": best_util,
                         "conflict_fallback": conflict_fallback})
    prepared.sort(key=lambda x: x["best_util"], reverse=True)

    results, chosen = [], []
    for item in prepared:
        ctx = item["context"]
        full = rank_candidates(item["candidates"], ctx, cfg)
        if not item["eligible"] or not full.get("pick"):
            results.append({
                "match_id": ctx.get("match_id"), "phase": ctx.get("phase"),
                "pick": None, "top_picks": [], "fail_closed": True,
                "error": full.get("error") or "no_candidates",
                "gate_fails": full.get("gate_fails", []),
                "filtered": full.get("filtered", []),
                "candidate_universe": full.get("candidate_universe"),
                "warnings": full.get("warnings", []),
                "shadow_log": full.get("shadow_log", [])})
            continue
        best, best_adj, best_pen, best_reasons = None, None, 0.0, []
        for s in item["eligible"]:
            pen, reasons = _diversity_penalty(
                s, chosen, cfg, slate_total=max(len(prepared), 5))
            adj = s["utility"] - pen
            if best_adj is None or adj > best_adj:
                best, best_adj, best_pen, best_reasons = s, adj, pen, reasons
        pick = deepcopy(best)
        pick["diversity_penalty"] = best_pen
        pick["diversity_reasons"] = best_reasons
        pick["adjusted_utility"] = round(best_adj, 4)
        gate_ok, gate_fails = _gate(pick, ctx, cfg)
        phase = str(ctx.get("phase")
                    or (pick.get("candidate") or {}).get("phase")
                    or "").upper()
        pre_label = phase in ("EARLY", "LINEUP_CONFIRMED", "LINEUP")
        conflict_fallback = bool(item.get("conflict_fallback"))
        label = pick.get("confidence_label") or confidence_label(pick["score"])
        if pre_label and (conflict_fallback or not gate_ok
                          or pick.get("is_fallback")
                          or not pick.get("label_gate_ok", True)):
            reasons = (["kèo fallback xung đột kịch bản"]
                       if conflict_fallback else []) + [
                           "trượt cổng: " + f for f in gate_fails]
            label = _cap_pick_label(pick, phase, reasons)
        elif label == "TÍN CAO" and (not gate_ok or conflict_fallback):
            label = "CÂN NHẮC"
            pick["label_capped"] = True
            pick["display_label"] = _display_label(label, phase)
        pick["confidence_label"] = label
        pick["label"] = label
        pick["display_label"] = pick.get("display_label") \
            or _display_label(label, phase)
        pick["is_strong"] = label == "TÍN CAO"
        pick["is_fallback"] = bool(
            conflict_fallback or not gate_ok
            or (pre_label and pick.get("is_fallback")))
        pick["description"] = _describe(pick)
        chosen.append(pick)
        others = [s for s in item["eligible"] if s is not best]
        runner = max(others, key=lambda s: s["utility"]) if others else None
        # Top2 không mâu thuẫn với pick slate cuối (không phải pick
        # từng trận trước phạt đa dạng).
        top_picks = [pick]
        for entry in full.get("ranking", []):
            if len(top_picks) >= 2:
                break
            if entry["family"] == pick["family"] \
                    and entry["period"] == pick["period"]:
                continue
            if pair_conflict(pick["candidate"], entry["candidate"], ctx):
                continue
            second = deepcopy(entry)
            second["rank"] = 2
            if pre_label and conflict_fallback:
                _cap_pick_label(second, phase,
                                ["kèo fallback xung đột kịch bản"])
            top_picks.append(second)
        pick["rank"] = 1
        # Shadow is_pick phải là pick slate cuối, không phải pick lẻ.
        shadow = full.get("shadow_log", [])
        for entry in shadow:
            entry["is_pick"] = bool(
                (entry["family"], entry["period"], str(entry["side"]),
                 entry["line"], entry["odd"])
                == (pick["family"], pick["period"], str(pick["side"]),
                    pick["line"], pick["odd"]))
            if entry["is_pick"]:
                entry["confidence_label"] = label
        results.append({
            "match_id": ctx.get("match_id") or pick["match_id"],
            "phase": ctx.get("phase"),
            "pick": pick, "top_picks": top_picks,
            "runner_up": runner,
            "label": pick["label"],
            "confidence_label": pick["confidence_label"],
            "display_label": pick.get("display_label"),
            "label_gate_ok": pick.get("label_gate_ok", True),
            "label_gate_fails": pick.get("label_gate_fails", []),
            "score": pick["score"],
            "is_strong": pick["is_strong"],
            "is_fallback": pick["is_fallback"],
            "fail_closed": False,
            "gate_fails": gate_fails,
            "filtered": full["filtered"],
            "trace": _trace(pick, runner, ctx, cfg, gate_fails,
                            full["filtered"], full["ranking"]),
            "candidate_universe": full.get("candidate_universe"),
            "warnings": full.get("warnings", []),
            "shadow_log": shadow,
        })

    report = slate_report(chosen, cfg)
    universe_warnings = [r["candidate_universe"]["warning"]
                         for r in results
                         if (r.get("candidate_universe") or {}).get("warning")]
    return {"results": results, "picks": chosen, "slate": report,
            "shadow_log": [e for r in results for e in r.get("shadow_log", [])],
            "concentration_warnings": report["concentration_warnings"],
            "candidate_universe_warnings": universe_warnings,
            "needs_rerun": report["needs_rerun"]}
