"""BetCandidate + Confidence Score — code Sếp gửi 22:48 01/01/2027.

Đã sửa smart quotes thành quotes Python chuẩn và nối phase của hệ thống
(EARLY / LINEUP_CONFIRMED / IN_PLAY / HALF_TIME) với phase trong code gốc
(EARLY / LINEUP / HT). Thiếu opening odds hoặc model đối chiếu thì để None:
không tự bịa odds ổn định và không tự phạt lệch model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class BetCandidate:
    market_group: str          # '1X2', 'HDC', 'OU', 'BTTS', 'CORNERS', 'CARDS'
    period: str                # 'H1' hoặc 'FT'
    selection: str             # VD: 'Tài Góc 9.5 Cả Trận', 'Norwich -0.25 H1'
    odds: float                # Tỷ lệ cược cửa đang xét (Decimal odds)
    opposite_odds: List[float] # Tỷ lệ các cửa còn lại của cùng thị trường (để khử biên)
    opening_odds: Optional[float]  # Tỷ lệ mở kèo; None nếu nguồn không có
    p_calibrated: float        # Xác suất thực đã hiệu chỉnh từ model chính (0.0 -> 1.0)
    p_secondary_model: Optional[float]  # Xác suất model đối chiếu; None nếu chưa có
    phase: str                 # 'EARLY', 'LINEUP', 'HT' (nhận cả tên phase hệ thống)
    has_lineup: bool = False
    lineup_shock: float = 0.0  # Độ sụt giảm sức mạnh đội hình (0.0 -> 1.0)
    context_matched: bool = False # Dữ liệu chuyên biệt ủng hộ (thời tiết, trọng tài, xG H1)
    is_quarter_line: bool = False # Kèo chấp/tài xỉu có hoàn nửa tiền (-0.25, +0.25, 2.25…)
    conflict_tags: List[str] = field(default_factory=list)


def clamp(val: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(val, max_val))


def _phase(phase: str) -> str:
    phase = str(phase or "EARLY").upper()
    return {
        "LINEUP_CONFIRMED": "LINEUP",
        "IN_PLAY": "LINEUP",
        "HALF_TIME": "HT",
    }.get(phase, phase)


def devig_odds(target_odds: float, other_odds: List[float]) -> float:
    """Khử biên lợi nhuận nhà cái (Multiplicative Devigging)."""
    if target_odds <= 1.0:
        return 1.0

    all_odds = [target_odds] + [o for o in other_odds if o > 1.0]
    raw_probs = [1.0 / o for o in all_odds]
    overround = sum(raw_probs)

    if overround <= 0:
        return 1.0 / target_odds

    return (1.0 / target_odds) / overround


def calculate_confidence_score(bet: BetCandidate) -> Dict:
    """Tính Confidence Score (0-100) và gắn nhãn TÍN CAO/CÂN NHẮC/THAM KHẢO."""
    phase = _phase(bet.phase)

    # 1. Xác suất ngầm của nhà cái & Value Edge
    p_implied = devig_odds(bet.odds, bet.opposite_odds)
    edge = bet.p_calibrated - p_implied

    # 2. Điểm Xác Suất Thực - S_prob (tối đa 45)
    s_prob = 45.0 * clamp((bet.p_calibrated - 0.45) / 0.40, 0.0, 1.0)
    if bet.is_quarter_line:
        s_prob = min(45.0, s_prob + 3.0)

    # 3. Điểm Lợi Thế Giá - S_edge (tối đa 25)
    s_edge = 25.0 * clamp(edge / 0.12, 0.0, 1.0)

    # 4. Điểm Đồng Thuận Thị Trường - S_market (tối đa 15)
    if bet.opening_odds and bet.opening_odds > 0:
        odds_change_ratio = (bet.odds - bet.opening_odds) / bet.opening_odds
    else:
        odds_change_ratio = None
    if odds_change_ratio is not None and odds_change_ratio <= -0.03 \
            and 1.70 <= bet.odds <= 2.25:
        s_market = 15.0
    elif odds_change_ratio is not None and abs(odds_change_ratio) < 0.03:
        s_market = 8.0
    else:
        s_market = 0.0

    # 5. Điểm Ngữ Cảnh & Dữ Liệu - S_context (tối đa 15)
    s_context = 0.0
    if phase == "EARLY":
        s_context = 10.0 if bet.context_matched else 5.0
    elif phase in ("LINEUP", "HT"):
        if bet.has_lineup and bet.lineup_shock < 0.05:
            s_context += 10.0
        if bet.context_matched:
            s_context += 5.0
    s_context = min(15.0, s_context)

    # 6. Điểm Phạt Rủi Ro - P_risk (trừ tối đa 25)
    risk_parts: Dict[str, float] = {}
    if not bet.has_lineup and phase != "HT":
        risk_parts["no_lineup"] = 8.0
    if bet.lineup_shock >= 0.10:
        risk_parts["lineup_shock"] = 10.0
    if bet.p_secondary_model is not None and \
            abs(bet.p_calibrated - bet.p_secondary_model) > 0.10:
        risk_parts["model_disagreement"] = 12.0
    if odds_change_ratio is not None and odds_change_ratio >= 0.08:
        risk_parts["odds_move_opposite"] = 12.0
    if bet.market_group == "1X2" and bet.period == "FT":
        risk_parts["draw_risk"] = 4.0
    p_risk = clamp(sum(risk_parts.values()), 0.0, 25.0)

    # 7. Tổng điểm cuối cùng (0-100)
    raw_score = s_prob + s_edge + s_market + s_context - p_risk
    final_score = round(clamp(raw_score, 0.0, 100.0), 1)

    # 8. Phân tầng nhãn hiển thị
    if (
        final_score >= 75.0
        and bet.p_calibrated >= 0.65
        and edge >= 0.04
        and (bet.has_lineup or phase == "HT")
    ):
        tier = "HIGH"
        badge = "🟢 TÍN CAO"
    elif final_score >= 60.0 and bet.p_calibrated >= 0.58 and p_risk <= 10.0:
        tier = "MEDIUM"
        badge = "🟡 CÂN NHẮC"
    else:
        tier = "LOW"
        badge = "⚪ THAM KHẢO"

    return {
        "market_group": bet.market_group,
        "period": bet.period,
        "selection": bet.selection,
        "odds": bet.odds,
        "model_prob": round(bet.p_calibrated, 3),
        "implied_prob": round(p_implied, 3),
        "edge": round(edge, 3),
        "confidence_score": final_score,
        "tier": tier,
        "badge": badge,
        "breakdown": {
            "s_prob": round(s_prob, 1),
            "s_edge": round(s_edge, 1),
            "s_market": round(s_market, 1),
            "s_context": round(s_context, 1),
            "p_risk": round(p_risk, 1),
        },
        "risk_parts": risk_parts,
        "odds_change_ratio": odds_change_ratio,
        "conflict_tags": list(bet.conflict_tags or []),
    }


def select_top_picks(candidates: List[BetCandidate],
                     max_picks: int = 2) -> List[Dict]:
    """Chấm ~50 kèo ứng viên, trả Top 1-2 kèo không xung đột nhau."""
    if not candidates:
        return []

    scored = [calculate_confidence_score(c) for c in candidates]
    scored.sort(key=lambda x: x["confidence_score"], reverse=True)

    opposite_tags = {
        "OVER_GOALS": "UNDER_GOALS",
        "UNDER_GOALS": "OVER_GOALS",
        "HOME_WIN": "AWAY_WIN",
        "AWAY_WIN": "HOME_WIN",
        "BTTS_YES": "BTTS_NO",
        "BTTS_NO": "BTTS_YES",
        "OVER_CORNERS": "UNDER_CORNERS",
        "UNDER_CORNERS": "OVER_CORNERS",
        "OVER_CARDS": "UNDER_CARDS",
        "UNDER_CARDS": "OVER_CARDS",
    }

    selected: List[Dict] = []
    used_markets = set()
    used_tags = set()

    for item in scored:
        if len(selected) >= max_picks:
            break

        market_key = f"{item['market_group']}_{item['period']}"
        if market_key in used_markets:
            continue

        item_tags = set(item["conflict_tags"])
        if any(opposite_tags.get(t) in used_tags for t in item_tags):
            continue

        item["rank"] = len(selected) + 1
        selected.append(item)
        used_markets.add(market_key)
        used_tags.update(item_tags)

    return selected


def norwich_sample_candidates() -> List[BetCandidate]:
    """Ví dụ Norwich vs Lincoln nguyên văn code Sếp gửi."""
    return [
        BetCandidate(
            market_group="CORNERS",
            period="FT",
            selection="Tài Góc 9.5 Cả Trận",
            odds=1.88,
            opposite_odds=[1.92],
            opening_odds=1.95,
            p_calibrated=0.71,
            p_secondary_model=0.69,
            phase="LINEUP",
            has_lineup=True,
            lineup_shock=0.01,
            context_matched=True,
            is_quarter_line=False,
            conflict_tags=["OVER_CORNERS"],
        ),
        BetCandidate(
            market_group="HDC",
            period="H1",
            selection="Norwich -0.25 Hiệp 1",
            odds=1.95,
            opposite_odds=[1.85],
            opening_odds=1.95,
            p_calibrated=0.64,
            p_secondary_model=0.61,
            phase="LINEUP",
            has_lineup=True,
            lineup_shock=0.01,
            context_matched=True,
            is_quarter_line=True,
            conflict_tags=["HOME_WIN"],
        ),
        BetCandidate(
            market_group="1X2",
            period="FT",
            selection="Norwich Thắng Cả Trận",
            odds=1.95,
            opposite_odds=[3.40, 3.80],
            opening_odds=1.90,
            p_calibrated=0.56,
            p_secondary_model=0.53,
            phase="LINEUP",
            has_lineup=True,
            lineup_shock=0.01,
            context_matched=False,
            conflict_tags=["HOME_WIN"],
        ),
    ]


if __name__ == "__main__":
    top_2 = select_top_picks(norwich_sample_candidates(), max_picks=2)
    for pick in top_2:
        print(
            f"#{pick['rank']} [{pick['badge']}] {pick['selection']} "
            f"@ {pick['odds']} | Score: {pick['confidence_score']} | "
            f"Prob: {pick['model_prob'] * 100:.1f}% | "
            f"Edge: +{pick['edge'] * 100:.1f}%"
        )
