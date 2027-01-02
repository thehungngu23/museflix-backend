"""BetCandidate + Confidence Score — code Sếp gửi 22:48 01/01/2027.

Đã sửa smart quotes thành quotes Python chuẩn và nối phase của hệ thống
(EARLY / LINEUP_CONFIRMED / IN_PLAY / HALF_TIME) với phase trong code gốc
(EARLY / LINEUP / HT). Thiếu opening odds hoặc model đối chiếu thì để None:
không tự bịa odds ổn định và không tự phạt lệch model.

Lane D hiệu chuẩn lại thang điểm (01/01/2027, audit lane C P0-2): giữ
nguyên maxima 45/25/15/15, P_risk<=25, ngưỡng nhãn 75/60 và cổng
p_cal>=0.65/0.58 của Sếp, nhưng đổi độ dốc S_prob/S_edge cho khớp
p_cal ĐÃ shrink về thị trường (alpha EARLY 0.40). Thang cũ
S_prob=45*(p-0.45)/0.40 + S_edge=25*edge/0.12 thiết kế cho p chưa
shrink kiểu Norwich 0.71/edge 20%: với p_cal thật của slate
(0.50-0.58, edge 0-6%) score sập 0-20, 30/30 THAM KHẢO, nhãn không
phân biệt được pick. Thang mới: S_prob=45*(p-0.40)/0.35 (p=0.55 ->
19.3, 0.65 -> 32.1, 0.75 -> 45), S_edge=25*edge/0.10 (edge 4% ->
10, 10% -> 25). Score vẫn KHÔNG phải xác suất thắng và không phải W.
Thiếu opening odds: phần biến động của S_market=1 trung tính-thấp
(thiếu dữ kiện không phải biến động ngược). S_market tối đa 15 gồm
phần biến động tối đa 12 + điểm cộng ưu tiên 3 khi odd>=1.8; odd<1.8
không bị chặn cứng, chỉ không nhận điểm cộng này. EARLY chưa XI là
trạng thái bình thường của lượt 1 nên P_risk no_lineup=4, pha LINEUP
mà chưa XI mới phạt 8.
Lọc đa giải (Sếp 19:27 02/01/2027): cúp quốc nội (FA/Carabao/Copa)
Lượt 1 (EARLY, chưa XI chính thức) luôn THAM KHẢO — score cap 59,
tier LOW bất kể p/edge, vì đội hình xoay tua chưa biết. Chỉ Lượt 2
(pha LINEUP/HT + has_lineup chính thức) mới nâng tin cậy bình
thường. Cap chỉ nhãn/score, không loại kèo khỏi rank.
Lane nhãn L1/L2 (02/01/2027): EARLY/LINEUP chỉ được TÍN CAO
("Kèo nên vào")/CÂN NHẮC khi đủ XI chính thức + xG thật hai đội +
dữ kiện góc hai đội + không phải kèo fallback; thiếu một trong các
điều kiện đó (kể cả caller không khai báo = chưa chứng minh đủ)
thì luôn THAM KHẢO ("Tham khảo nhẹ"), score cap 59. Cổng ranker
(bất định/stale/consensus) áp thêm ở ranker. HT giữ chuẩn cũ,
không áp cap L1/L2 này.
Phân vai duy nhất (gộp bản thừa 23:12 01/01/2027): file này CHỈ chấm
điểm (BetCandidate + calculate_confidence_score). Chọn kèo Top 1-2 là
của src/core/ranker.py select_top_picks (utility duy nhất, shrinkage,
Conflict Filter) — bản select_top_picks ủy quyền từng nằm ở đây đã xóa
để không còn hai cửa chọn kèo; pipeline import thẳng từ ranker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Sếp chốt 23:12 01/01/2027: odd>=1.8 là điểm cộng ưu tiên trong
# S_market, không phải sàn chặn cứng. Filter min_odd chỉ chạy khi
# người dùng chủ động bật riêng ở ranker/API.
PREFERRED_ODD = 1.8
S_MARKET_PREFERRED_ODD_BONUS = 3.0
S_MARKET_MAX = 15.0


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
    # Lane D: trường phụ để ranker.select_top_picks chọn kèo.
    # p_push tách khỏi p_calibrated (=p_win đã calibration): W =
    # p_win + 0.5*p_push không bao giờ gán vào p_calibrated.
    p_push: float = 0.0
    # Lọc đa giải: cúp quốc nội + XI chính thức hay chưa (Lượt 2).
    competition_kind: Optional[str] = None
    official_lineup: bool = False
    # Lane nhãn L1/L2: đủ dữ kiện để được nhãn mạnh ở EARLY/LINEUP.
    # Mặc định False = chưa chứng minh đủ (fail-closed), pipeline/
    # ranker phải khai báo True từ dữ kiện thật hai đội.
    has_xg: bool = False       # xG thật (không estimated) cả hai đội
    has_corners: bool = False  # cf/ca góc thật cả hai đội
    is_fallback: bool = False  # kèo dự phòng (gate/conflict/SWR)
    engine: Optional[str] = None
    side: Optional[str] = None
    line: Optional[float] = None
    uncertainty: float = 0.30
    script_tag: Optional[str] = None
    mu_model: Optional[float] = None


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

    others = [o for o in (other_odds or []) if o > 1.0]
    if not others:
        # Alt-line một phía (Villa -1 H1 @9.5, 02/01/2027): không có
        # cửa đối ứng thì KHÔNG devig được. Chuẩn hoá một mình cho
        # p_market=1.0, blend kéo p_raw 10% lên 94%, edge 797%.
        # Trả implied thô 1/odd (hơi cao hơn devig thật, an toàn).
        return 1.0 / target_odds
    raw_probs = [1.0 / o for o in [target_odds] + others]
    overround = sum(raw_probs)

    if overround < 0.90:
        # Cặp thiếu cửa (overround thật >= ~0.95 kể cả giá tốt nhất
        # nhiều nhà cái): coi như một phía, không chuẩn hoá phồng.
        return 1.0 / target_odds

    return (1.0 / target_odds) / overround


def calculate_confidence_score(
        bet: BetCandidate,
        preferred_odd: float = PREFERRED_ODD) -> Dict:
    """Tính Confidence Score (0-100) và gắn nhãn TÍN CAO/CÂN NHẮC/THAM KHẢO."""
    phase = _phase(bet.phase)

    # 1. Xác suất ngầm của nhà cái & Value Edge
    p_implied = devig_odds(bet.odds, bet.opposite_odds)
    edge = bet.p_calibrated - p_implied

    # 2. Điểm Xác Suất Thực - S_prob (tối đa 45, thang lane D)
    s_prob = 45.0 * clamp((bet.p_calibrated - 0.40) / 0.35, 0.0, 1.0)
    if bet.is_quarter_line:
        s_prob = min(45.0, s_prob + 3.0)

    # 3. Điểm Lợi Thế Giá - S_edge (tối đa 25, thang lane D)
    s_edge = 25.0 * clamp(edge / 0.10, 0.0, 1.0)

    # 4. Điểm Đồng Thuận Thị Trường - S_market (tối đa 15):
    # phần biến động tối đa 12 + điểm cộng ưu tiên odd>=1.8 là 3.
    # Odd thấp hơn vẫn được chấm/chọn bình thường, chỉ thiếu điểm cộng.
    if bet.opening_odds and bet.opening_odds > 0:
        odds_change_ratio = (bet.odds - bet.opening_odds) / bet.opening_odds
    else:
        odds_change_ratio = None
    if odds_change_ratio is not None and odds_change_ratio <= -0.03 \
            and 1.70 <= bet.odds <= 2.25:
        s_market_base = 12.0
    elif odds_change_ratio is not None and abs(odds_change_ratio) < 0.03:
        s_market_base = 5.0
    elif odds_change_ratio is None:
        # Thiếu opening thật: trung tính-thấp, không phạt như biến
        # động ngược và không cộng như odds ổn định đã đo.
        s_market_base = 1.0
    else:
        s_market_base = 0.0
    s_market_odds_bonus = (
        S_MARKET_PREFERRED_ODD_BONUS
        if bet.odds >= preferred_odd else 0.0)
    s_market = min(S_MARKET_MAX, s_market_base + s_market_odds_bonus)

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
        # EARLY chưa XI là bình thường (lượt 1 trước đội hình): phạt
        # nhẹ bất định. Tới pha LINEUP mà vẫn chưa XI mới phạt nặng.
        risk_parts["no_lineup"] = 4.0 if phase == "EARLY" else 8.0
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

    # 7b. Cap cúp quốc nội Lượt 1: chưa XI chính thức thì luôn
    # THAM KHẢO (score <=59 để mọi nhãn theo score khớp tier LOW).
    cup_cap = bet.competition_kind == "domestic_cup" and not (
        phase in ("LINEUP", "HT")
        and (bet.official_lineup or bet.has_lineup))
    if cup_cap:
        risk_parts["domestic_cup_luot1_cap"] = round(
            max(0.0, final_score - 59.0), 1)
        final_score = min(final_score, 59.0)

    # 7c. Lane nhãn L1/L2: EARLY/LINEUP chỉ TÍN CAO/CÂN NHẮC khi
    # đủ XI + xG + góc + non-fallback. Thiếu/không khai báo đủ thì
    # Tham khảo nhẹ (THAM KHẢO, score <=59). HT giữ chuẩn cũ.
    label_gate_fails: List[str] = []
    # IN_PLAY map nội bộ thành LINEUP cho S_context, nhưng lane
    # nhãn chỉ áp EARLY/LINEUP_CONFIRMED thật, không áp live/HT.
    raw_phase = str(bet.phase or "EARLY").upper()
    pre_label_phase = raw_phase in ("EARLY", "LINEUP",
                                    "LINEUP_CONFIRMED")
    if pre_label_phase:
        if not (bet.official_lineup or bet.has_lineup):
            label_gate_fails.append("chưa đủ XI chính thức")
        if not bet.has_xg:
            label_gate_fails.append("chưa đủ xG thật hai đội")
        if not bet.has_corners:
            label_gate_fails.append("chưa đủ dữ kiện góc hai đội")
        if bet.is_fallback:
            label_gate_fails.append("kèo fallback/dự phòng")
    label_cap = bool(label_gate_fails)
    if label_cap and not cup_cap:
        if final_score > 59.0:
            risk_parts["label_gate_cap"] = round(final_score - 59.0, 1)
        final_score = min(final_score, 59.0)

    # 8. Phân tầng nhãn hiển thị
    if cup_cap or label_cap:
        tier = "LOW"
        badge = "⚪ THAM KHẢO"
    elif (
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

    # Nhãn hiển thị cho web: TÍN CAO = Kèo nên vào, THAM KHẢO ở
    # EARLY/LINEUP = Tham khảo nhẹ (HT giữ "Tham khảo" chuẩn cũ).
    display_label = {
        "HIGH": "Kèo nên vào",
        "MEDIUM": "Cân nhắc",
    }.get(tier, "Tham khảo nhẹ" if pre_label_phase else "Tham khảo")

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
        "display_label": display_label,
        "label_gate_ok": not label_gate_fails,
        "label_gate_fails": label_gate_fails,
        "label_capped": label_cap,
        "is_fallback": bool(bet.is_fallback),
        "has_xg": bool(bet.has_xg),
        "has_corners": bool(bet.has_corners),
        "official_lineup": bool(bet.official_lineup or bet.has_lineup),
        "breakdown": {
            "s_prob": round(s_prob, 1),
            "s_edge": round(s_edge, 1),
            "s_market": round(s_market, 1),
            "s_market_base": round(s_market_base, 1),
            "s_market_odds_bonus": round(s_market_odds_bonus, 1),
            "s_context": round(s_context, 1),
            "p_risk": round(p_risk, 1),
        },
        "risk_parts": risk_parts,
        "competition_kind": bet.competition_kind,
        "domestic_cup_cap": cup_cap,
        "cap_reason": ("cup quoc noi Luot 1 chua XI chinh thuc: "
                       "luon Tham khao, chi nang tin cay Luot 2 sau "
                       "XI chinh thuc" if cup_cap else None),
        "odds_change_ratio": odds_change_ratio,
        "conflict_tags": list(bet.conflict_tags or []),
    }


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
            has_lineup=True, official_lineup=True,
            has_xg=True, has_corners=True,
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
            has_lineup=True, official_lineup=True,
            has_xg=True, has_corners=True,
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
            has_lineup=True, official_lineup=True,
            has_xg=True, has_corners=True,
            lineup_shock=0.01,
            context_matched=False,
            conflict_tags=["HOME_WIN"],
        ),
    ]


if __name__ == "__main__":
    from .ranker import select_top_picks
    top_2 = select_top_picks(norwich_sample_candidates(), max_picks=2)
    for pick in top_2:
        print(
            f"#{pick['rank']} [{pick['badge']}] {pick['selection']} "
            f"@ {pick['odds']} | Score: {pick['confidence_score']} | "
            f"Prob: {pick['model_prob'] * 100:.1f}% | "
            f"Edge: +{pick['edge'] * 100:.1f}%"
        )
