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
2. Mỗi trận mỗi pha đúng 1 kèo odd >= 1.8, không bỏ trận: không kèo nào
   qua cổng vẫn xuất kèo tốt nhất hiện có, gắn nhãn fallback.
3. Confidence Score theo BetCandidate code Sếp gửi 22:48 01/01/2027
   (src/core/confidence_scorer.py là nguồn chuẩn duy nhất):
   Score = clamp(S_prob + S_edge + S_market + S_context - P_risk, 0, 100),
   S_prob<=45, S_edge<=25, S_market<=15, S_context<=15, P_risk<=25.
   Nhãn TÍN CAO 75-100 (kèm P_cal>=65%, Edge>=4%, đã có XI/HT rõ nét),
   CÂN NHẮC 60-74 (P_cal>=58%, không phạt rủi ro nặng), THAM KHẢO <60.
   Score != xác suất thắng; tỷ lệ ăn thắng/hòa/thua luôn đi kèm riêng.
4. ~50 kèo xếp hạng: không cùng thị trường (diversity penalty + soft cap
   theo họ thị trường trong top-N), không mâu thuẫn logic (Conflict Filter
   theo kịch bản trận), đa dạng Engine (goals/corners/cards — phạt khi một
   engine chiếm áp đảo mà utility chênh nhỏ, báo phân bố engine).
5. Concentration check toàn slate: >40% pick cùng một họ thị trường là dấu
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
    {min_odd, min_score, strong_min_w, max_uncertainty, max_stale_sec,
     min_consensus, concentration_limit, ...} — mọi khóa đều có mặc định.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from copy import deepcopy

from .confidence_scorer import BetCandidate, calculate_confidence_score

# ---------------------------------------------------------------- mặc định
DEFAULT_CONFIG = {
    "min_odd": 1.8,               # mỗi trận mỗi pha đúng 1 kèo odd >= 1.8
    "strong_min_w": 0.57,         # sàn W tham chiếu (TÍN CAO tự nó đã cao hơn)
    "min_score": 75.0,            # ngưỡng TÍN CAO
    "max_uncertainty": 0.45,      # cổng bất định (thang 0..1)
    "max_stale_sec": 900,         # odds cũ hơn 15 phút không gọi Mạnh
    "min_consensus": 0.45,        # consensus (0..1, cao = thị trường đồng thuận)
    "edge_bonus_weight": 0.30,    # edge chỉ là thành phần phụ...
    "edge_bonus_cap": 0.05,       # ...và bị cap ở edge 5 điểm %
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

# Cặp script_tag đối nghịch: candidate mang tag trái kịch bản trận bị lọc.
_OPPOSITE_SCRIPTS = {
    "home_press": {"away_press", "home_sit_back", "away_dominant", "tight_game"},
    "away_press": {"home_press", "away_sit_back", "home_dominant", "tight_game"},
    "home_dominant": {"away_dominant", "away_press", "home_sit_back"},
    "away_dominant": {"home_dominant", "home_press", "away_sit_back"},
    "open_game": {"tight_game", "low_block", "cagey"},
    "tight_game": {"open_game", "end_to_end", "shootout"},
    "end_to_end": {"tight_game", "low_block", "cagey"},
    "low_block": {"open_game", "end_to_end"},
}


def _cfg(config):
    cfg = dict(DEFAULT_CONFIG)
    if config:
        flat = dict(config)
        # Chấp nhận settings.yaml lồng nhau (lane A): engine.min_odd,
        # engine.concentration.max_same_market_share...
        engine_cfg = flat.pop("engine", None) or {}
        if isinstance(engine_cfg, dict):
            conc = engine_cfg.pop("concentration", None) or {}
            flat.update(engine_cfg)
            if isinstance(conc, dict) and conc.get("max_same_market_share"):
                flat.setdefault("concentration_limit",
                                conc["max_same_market_share"])
        cfg.update({k: v for k, v in flat.items()
                    if v is not None and k in DEFAULT_CONFIG})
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
    if p_cal_in is not None:
        p_cal = _clamp(_f(p_cal_in), 0.001, 0.999)
        calibrated = True
    elif candidate.get("alpha") is not None:
        # Calibration kéo về thị trường devig (p_market) nếu có, không chỉ
        # về 0.5: logit(p_cal) = alpha*logit(p_raw) + (1-alpha)*logit(p_mkt).
        # Alpha prematch 0.18 = model chỉ giữ 18% trọng số (backtest vòng 18).
        p_mkt = candidate.get("p_market")
        p_mkt = _clamp(_f(p_mkt), 0.001, 0.999) if p_mkt is not None else 0.5
        logit = (alpha * math.log(p_raw / (1.0 - p_raw))
                 + (1.0 - alpha) * math.log(p_mkt / (1.0 - p_mkt)))
        p_cal = 1.0 / (1.0 + math.exp(-logit))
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
    consensus = _f(c.get("consensus"), 0.5)
    if consensus > 1.0:
        consensus /= 100.0
    consensus = _clamp(consensus, 0.0, 1.0)
    alt_distance = abs(_f(c.get("alt_distance")))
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
    # Hòa tiền: vốn nằm chết, mất cơ hội — phạt nhẹ theo p_push.
    push_penalty = 0.10 * p_push
    # Bất định của model (thiếu dữ kiện / mẫu nhỏ / biến động đội hình).
    uncertainty_penalty = 0.25 * uncertainty
    # Alt-line xa line chính của thị trường: thanh khoản/định giá kém tin.
    alt_penalty = min(0.06, 0.02 * alt_distance)
    # Consensus xấu: các nhà cái không đồng thuận quanh line này.
    consensus_penalty = 0.08 * (1.0 - consensus)
    # Stale: odds cũ/khóa, giá có thể đã chạy.
    stale_penalty = min(0.06, (stale_sec / 3600.0) * 0.02)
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
    # Edge chỉ là thành phần phụ, có cap cứng.
    edge_bonus = cfg["edge_bonus_weight"] * min(max(edge, 0.0), cfg["edge_bonus_cap"])
    utility = w - sum(penalties.values()) + edge_bonus
    # Confidence Score: dùng nguyên BetCandidate/calculate_confidence_score
    # trong confidence_scorer.py (code Sếp gửi 22:48), không giữ công thức song song.
    ctx = context or {}
    phase = str(c.get("phase") or ctx.get("phase") or "EARLY").upper()
    p_cal = cal["p_cal"]
    p_implied_in = c.get("p_implied", c.get("p_market", c.get("fair_prob")))
    p_implied = (_clamp(_f(p_implied_in), 0.001, 0.999)
                 if p_implied_in is not None
                 else (1.0 / odd if odd > 0 else 0.5))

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
        lineup_confirmed = phase in ("LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME")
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
    if p_secondary is None:
        model_gap = _num("model_disagreement", "model_gap",
                         "poisson_lightgbm_gap", "submodel_gap")
        if model_gap is not None:
            if abs(model_gap) > 1.0:
                model_gap = abs(model_gap) / 100.0
            p_secondary = p_cal - abs(model_gap)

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
        is_quarter_line=quarter_line,
        conflict_tags=list(c.get("conflict_tags") or []),
    )
    confidence = calculate_confidence_score(bet)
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
        "edge": round(edge, 4), "edge_raw": round(edge_raw, 4),
        "edge_bonus": round(edge_bonus, 4),
        "penalties": penalties,
        "penalty_total": round(sum(penalties.values()), 4),
        "utility": round(utility, 4),
        "score": score,
        "score_breakdown": score_parts,
        "score_formula": "Score=clamp(S_prob+S_edge+S_market+S_context-P_risk,0,100)",
        "confidence_label": label,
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
        "mu_model": mu_model, "mu_market": mu_market,
        "mu_rel_deviation": round(rel_mu, 4),
        "uncertainty": round(uncertainty, 4),
        "consensus": round(consensus, 4),
        "alt_distance": alt_distance,
        "stale_sec": stale_sec,
    }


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
    press = script in ("home_press", "away_press", "home_dominant",
                       "away_dominant", "open_game", "end_to_end")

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
    # script_tag đối nghịch nhau.
    ta, tb = str(ca.get("script_tag") or ""), str(cb.get("script_tag") or "")
    if ta and tb and tb in _OPPOSITE_SCRIPTS.get(ta, set()):
        return "Kịch bản đối nghịch: %s vs %s" % (ta, tb)
    return None


def script_conflict(candidate, context=None):
    """Candidate có ngược kịch bản trận đã suy không? Trả lý do hoặc None."""
    ctx = context or {}
    tag = str(candidate.get("script_tag") or "")
    match_script = str(ctx.get("script_tag") or "")
    if tag and match_script:
        if tag in _OPPOSITE_SCRIPTS.get(match_script, set()):
            return "Kèo theo kịch bản '%s' ngược kịch bản trận '%s'" % (tag, match_script)
    if tag and tag in set(ctx.get("conflicting_script_tags") or []):
        return "Kèo theo kịch bản '%s' nằm trong danh sách kịch bản bị loại" % tag
    anchor = ctx.get("anchor")
    if anchor:
        reason = pair_conflict(anchor, candidate, ctx)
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
    """Kiểm cổng dữ kiện cho trần nhãn TÍN CAO. Trả (qua_cổng, [lý do]).

    Score tự quyết nhãn phân tầng; cổng này chỉ hạ trần TÍN CAO xuống
    CÂN NHẮC khi dữ kiện không đáng tin (odd thấp, stale, thiếu dữ kiện).
    """
    ctx = context or {}
    fails = []
    if scored["odd"] < cfg["min_odd"]:
        fails.append("odd %.2f < %.2f" % (scored["odd"], cfg["min_odd"]))
    if scored["uncertainty"] > cfg["max_uncertainty"]:
        fails.append("bất định %.2f > %.2f" % (scored["uncertainty"], cfg["max_uncertainty"]))
    if scored["stale_sec"] > cfg["max_stale_sec"]:
        fails.append("odds cũ %.0fs > %.0fs" % (scored["stale_sec"], cfg["max_stale_sec"]))
    if scored["consensus"] < cfg["min_consensus"]:
        fails.append("consensus %.2f < %.2f" % (scored["consensus"], cfg["min_consensus"]))
    if ctx.get("missing_fields") and not ctx.get("data_complete"):
        fails.append("thiếu dữ kiện: %s" % ", ".join(map(str, ctx["missing_fields"])))
    return (not fails), fails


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
    missing = ctx.get("missing_fields") or []
    eng_dist = Counter(r["engine"] for r in ranking)
    fam_dist = Counter(r["family"] for r in ranking)
    return {
        "kich_ban_so": (
            "Kịch bản trận: %s (script_tag=%s). Mu model %.2f so với mu thị "
            "trường %.2f (lệch tương đối %.1f%%). Xác suất nội suy từ toàn bộ "
            "thông số: thắng %.1f%%, hòa tiền %.1f%%, thua %.1f%% -> W hiệu "
            "dụng %.1f%%."
            % (ctx.get("script") or "theo thông số hai đội và thị trường",
               ctx.get("script_tag") or pick["script_tag"] or "n/a",
               pick["mu_model"], pick["mu_market"],
               pick["mu_rel_deviation"] * 100,
               pick["p_win"] * 100, pick["p_push"] * 100, pick["p_lose"] * 100,
               pick["W"] * 100)
            + " Calibration: %s%s. Chấm điểm/nhãn dùng p_cal, không dùng p_raw."
              % ("p_raw %.3f -> alpha %.3f -> p_cal %.3f -> score %.1f -> %s"
                 % (pick.get("p_raw", 0), pick.get("alpha", 1),
                    pick.get("p_cal", 0), pick["score"],
                    pick.get("confidence_label")),
                 "" if pick.get("calibrated") else " (engine chưa calibration)")),
        "ung_ho": (
            "Ủng hộ: W %.1f%% ở odd %.2f, consensus %.2f, edge %+.1f%% "
            "(chỉ tính thưởng phụ có cap +%.3f). Score %.1f/100 (%s) = "
            "S_prob %.1f + S_edge %.1f + S_market %.1f + S_context %.1f "
            "- P_risk %.1f; utility %.3f. Score không phải xác suất thắng."
            % (pick["W"] * 100, pick["odd"], pick["consensus"],
               pick["edge"] * 100, pick["edge_bonus"], pick["score"],
               pick.get("confidence_label"),
               pick["score_breakdown"]["S_prob"],
               pick["score_breakdown"]["S_edge"],
               pick["score_breakdown"]["S_market"],
               pick["score_breakdown"]["S_context"],
               pick["score_breakdown"]["P_risk"], pick["utility"])),
        "phan_bien": (
            "Phản biện: tổng phạt %.3f (%s). Bất định %.2f, odds cũ %.0fs, "
            "alt-line cách %.2f bước. %s"
            % (pick["penalty_total"], pen_txt, pick["uncertainty"],
               pick["stale_sec"], pick["alt_distance"],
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
            "calibrated": s["calibrated"],
            "p_win": s["p_win"], "p_push": s["p_push"], "p_lose": s["p_lose"],
            "W": s["W"], "score": s["score"],
            "confidence_label": s["confidence_label"],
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
def rank_candidates(candidates, context=None, config=None, top_n=None) -> dict:
    """Xếp hạng ~50 kèo của 1 trận/1 pha, xuất đúng 1 pick.

    Trả: {pick, runner_up, ranking (top-N đã phạt đa dạng), filtered,
          label, is_strong, is_fallback, gate_fails, trace, slate_hint}
    Không bao giờ bỏ trận khi còn candidate: không kèo nào odd>=1.8 thì
    vẫn pick kèo utility cao nhất và gắn fallback.
    """
    cfg = _cfg(config)
    ctx = context or {}
    top_n = int(top_n or cfg["top_n"])
    candidates = list(candidates or [])
    if not candidates:
        return {"pick": None, "runner_up": None, "ranking": [], "filtered": [],
                "label": "THAM KHẢO", "confidence_label": "THAM KHẢO",
                "is_strong": False,
                "is_fallback": True, "gate_fails": ["không có candidate"],
                "trace": None,
                "error": "no_candidates: engine chưa trả kèo nào cho trận này"}

    scored_all = [score_candidate(c, ctx, cfg) for c in candidates]
    kept, filtered = [], []
    for s in scored_all:
        reason = script_conflict(s["candidate"], ctx)
        if reason:
            filtered.append({"candidate": s["candidate"], "reason": reason,
                             "family": s["family"], "engine": s["engine"]})
        else:
            kept.append(s)
    conflict_fallback = False
    if not kept:  # lọc hết thì không bỏ trận: lấy lại kèo tốt nhất, gắn cờ
        kept = scored_all
        conflict_fallback = True

    # Pool đủ odd tối thiểu; không có thì fallback toàn pool (không bỏ trận).
    eligible = [s for s in kept if s["odd"] >= cfg["min_odd"]]
    odd_fallback = not eligible
    pool = eligible if eligible else kept

    # Xếp hạng top-N kiểu greedy có phạt đa dạng (không cùng thị trường,
    # đa dạng Engine): mỗi bước chọn kèo adjusted-utility cao nhất còn lại.
    ranking, remaining = [], list(pool)
    while remaining and len(ranking) < top_n:
        best, best_adj, best_pen, best_reasons = None, None, 0.0, []
        for s in remaining:
            pen, reasons = _diversity_penalty(s, ranking, cfg, slate_total=top_n)
            adj = s["utility"] - pen
            if best_adj is None or adj > best_adj:
                best, best_adj, best_pen, best_reasons = s, adj, pen, reasons
        entry = deepcopy(best)
        entry["diversity_penalty"] = best_pen
        entry["diversity_reasons"] = best_reasons
        entry["adjusted_utility"] = round(best_adj, 4)
        entry["rank"] = len(ranking) + 1
        ranking.append(entry)
        remaining.remove(best)

    pick = ranking[0]
    runner_up = ranking[1] if len(ranking) > 1 else None
    gate_ok, gate_fails = _gate(pick, ctx, cfg)
    is_fallback = bool(odd_fallback or conflict_fallback or not gate_ok)
    # Nhãn duy nhất: phân tầng theo score thật. Fallback giữ nhãn theo điểm
    # (THAM KHẢO/CÂN NHẮC), không tự nâng; trượt cổng dữ kiện thì hạ trần
    # TÍN CAO -> CÂN NHẮC.
    label = pick.get("confidence_label") or confidence_label(pick["score"])
    label_capped = False
    if label == "TÍN CAO" and (not gate_ok or odd_fallback or conflict_fallback):
        label = "CÂN NHẮC"
        label_capped = True
    is_strong = label == "TÍN CAO"
    pick["confidence_label"] = label
    pick["label_capped"] = label_capped
    pick["label"] = label
    pick["is_strong"] = is_strong
    pick["is_fallback"] = is_fallback
    pick["description"] = _describe(pick)
    shadow = shadow_log_entries(scored_all, ctx)
    for entry in shadow:
        if (entry["family"], entry["period"], str(entry["side"]), entry["line"],
                entry["odd"]) == (pick["family"], pick["period"],
                                  str(pick["side"]), pick["line"], pick["odd"]):
            entry["is_pick"] = True
            entry["confidence_label"] = label
            break

    return {
        "match_id": ctx.get("match_id") or pick["match_id"],
        "phase": ctx.get("phase"),
        "pick": pick,
        "runner_up": runner_up,
        "ranking": ranking,
        "filtered": filtered,
        "label": label,
        "confidence_label": label,
        "score": pick["score"],
        "is_strong": is_strong,
        "is_fallback": is_fallback,
        "gate_fails": gate_fails,
        "trace": _trace(pick, runner_up, ctx, cfg, gate_fails, filtered, ranking),
        "shadow_log": shadow,
        "engine_distribution_top": dict(Counter(r["engine"] for r in ranking)),
        "family_distribution_top": dict(Counter(r["family"] for r in ranking)),
    }


# ------------------------------------------------------- xếp hạng toàn slate
def rank_slate(matches, config=None) -> dict:
    """Xếp pick cho nhiều trận cùng pha, có concentration + đa dạng Engine.

    matches: [{context, candidates}, ...] hoặc {match_id: {context, candidates}}.
    Thứ tự xử lý: trận có kèo tốt nhất (utility) trước. Khi chọn pick cho
    từng trận, phạt đa dạng theo pick đã chốt của slate được trừ vào
    utility — chỉ lật kèo khi chênh utility nhỏ; chênh lớn rõ thì giữ kèo
    tốt nhất và để concentration check cảnh báo (không quota cứng mù).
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
        kept = [s for s in scored if not script_conflict(s["candidate"], ctx)] or scored
        eligible = [s for s in kept if s["odd"] >= cfg["min_odd"]] or kept
        best_util = max((s["utility"] for s in eligible), default=-9)
        prepared.append({"context": ctx, "candidates": cands,
                         "eligible": eligible, "best_util": best_util})
    prepared.sort(key=lambda x: x["best_util"], reverse=True)

    results, chosen = [], []
    for item in prepared:
        ctx = item["context"]
        if not item["eligible"]:
            results.append({"match_id": ctx.get("match_id"), "pick": None,
                            "error": "no_candidates"})
            continue
        # Chọn pick có phạt đa dạng slate; ghi rõ phạt vào pick để trace được.
        best, best_adj, best_pen, best_reasons = None, None, 0.0, []
        for s in item["eligible"]:
            pen, reasons = _diversity_penalty(
                s, chosen, cfg, slate_total=max(len(prepared), 5))
            adj = s["utility"] - pen
            if best_adj is None or adj > best_adj:
                best, best_adj, best_pen, best_reasons = s, adj, pen, reasons
        # Trace đầy đủ từ rank_candidates, nhưng pick cuối là pick slate.
        full = rank_candidates(item["candidates"], ctx, cfg)
        pick = deepcopy(best)
        pick["diversity_penalty"] = best_pen
        pick["diversity_reasons"] = best_reasons
        pick["adjusted_utility"] = round(best_adj, 4)
        gate_ok, gate_fails = _gate(pick, ctx, cfg)
        label = pick.get("confidence_label") or confidence_label(pick["score"])
        pick["label_capped"] = bool(label == "TÍN CAO" and not gate_ok)
        if pick["label_capped"]:
            label = "CÂN NHẮC"
        pick["confidence_label"] = label
        pick["label"] = label
        pick["is_strong"] = label == "TÍN CAO"
        pick["is_fallback"] = bool(not gate_ok or pick["odd"] < cfg["min_odd"])
        pick["description"] = _describe(pick)
        chosen.append(pick)
        runner = None
        others = [s for s in item["eligible"] if s is not best]
        if others:
            runner = max(others, key=lambda s: s["utility"])
        results.append({
            "match_id": ctx.get("match_id") or pick["match_id"],
            "phase": ctx.get("phase"),
            "pick": pick,
            "runner_up": runner,
            "label": pick["label"],
            "confidence_label": pick["confidence_label"],
            "score": pick["score"],
            "is_strong": pick["is_strong"],
            "is_fallback": pick["is_fallback"],
            "gate_fails": gate_fails,
            "filtered": full["filtered"],
            "trace": _trace(pick, runner, ctx, cfg, gate_fails,
                            full["filtered"], full["ranking"]),
            "shadow_log": full.get("shadow_log", []),
        })

    report = slate_report(chosen, cfg)
    return {"results": results, "picks": chosen, "slate": report,
            "shadow_log": [e for r in results for e in r.get("shadow_log", [])],
            "concentration_warnings": report["concentration_warnings"],
            "needs_rerun": report["needs_rerun"]}
