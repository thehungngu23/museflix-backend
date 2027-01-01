"""Adapter mapping raw Museflix match & odds payloads into Engine contracts.

Bản Sếp gửi 23:04 01/01/2027, áp vào muse-prediction-engine. Sửa khi
nối hệ (ghi rõ, không đổi lõi Sếp):
- Smart quotes -> quotes Python chuẩn; bổ sung import Optional (bản gốc
  dùng Optional nhưng chưa import, chạy là NameError).
- opening_odds thiếu/không hợp lệ để None (bản gốc lấy odds hiện tại
  làm opening -> bịa odds ổn định, S_market +8 oan như pipeline đã sửa).
- Không bịa mặc định đội: elo/possession/ppda/att_shock/def_shock/
  xi_corner_boost/xi_card_risk/referee/importance chỉ truyền khi nguồn
  có số thật (kể cả 0.0). Thiếu thì vắng khóa, 3 engine tự ghi notes
  thiếu dữ kiện và dùng prior giải, không khẳng định Elo 1500 hay
  đội hình nguyên vẹn shock=0. Trung bình giải giữ mặc định prior của
  Sếp khi nguồn không cấp.
- Odds item thiếu market_group/side/selection_name/odds hợp lệ thì bỏ
  qua thay vì KeyError làm sập cả feed; opposite_odds lọc > 1.01.
- Weather nhận thêm alias collector windKmh/rainChance và giữ condition
  cho corners/goals engine đọc trực tiếp.
"""
from typing import Any, Dict, List, Optional, Tuple

_TEAM_NUM_FIELDS = ("elo", "possession", "ppda", "att_shock", "def_shock",
                    "xi_corner_boost", "xi_card_risk")


def _num(value: Any) -> Optional[float]:
    """Số thật hoặc None; bool/str rác/None đều là thiếu dữ kiện."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any, default: int = 0) -> int:
    num = _num(value)
    return int(num) if num is not None else default


def detect_match_phase(raw_match: Dict[str, Any]) -> str:
    """Tự động nhận diện pha hiện tại của trận đấu."""
    raw_match = raw_match or {}
    status = str(raw_match.get("status", "NS")).upper()
    minute = _int(raw_match.get("minute"))
    has_lineup = bool(raw_match.get("has_lineup", False))

    if status in ("HT", "HALF_TIME") or (
            status == "LIVE" and minute == 45
            and raw_match.get("is_halftime")):
        return "HALF_TIME"
    if status in ("LIVE", "IN_PLAY", "1H", "2H", "ET") or minute > 0:
        return "IN_PLAY"
    if has_lineup:
        return "LINEUP_CONFIRMED"
    return "EARLY"


def _team_ctx(raw: Dict[str, Any]) -> Dict[str, Any]:
    raw = raw or {}
    team: Dict[str, Any] = {
        "season": raw.get("season") or {},
        "venue": raw.get("venue") or {},
        "recent": raw.get("recent") or {},
    }
    for field in _TEAM_NUM_FIELDS:
        value = _num(raw.get(field))
        if value is not None:
            team[field] = value
    return team


def build_engine_inputs(
    raw_match: Dict[str, Any],
    raw_odds: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], bool]:
    """
    Chuyển dữ liệu JSON thô của trận đấu sang:
      1. ``ctx``: Input contract cho Goals / Corners / Cards engines
      2. ``odds_feed``: Danh sách kèo đã chuẩn hóa
      3. ``is_odds_suspended``: Cờ báo nhà cái đang tạm khóa bảng kèo live
    """
    raw_match = raw_match or {}
    phase = detect_match_phase(raw_match)
    stats = raw_match.get("stats") or {}
    weather_raw = raw_match.get("weather") or {}
    league_raw = raw_match.get("league") or {}

    # Phân tích thời tiết (VD: mưa phùn, gió 17km/h từ dữ liệu sân & thời tiết)
    wind_kmh = _num(weather_raw.get("wind_kmh",
                                    weather_raw.get("windKmh"))) or 0.0
    rain_prob = _num(weather_raw.get("rain_prob",
                                     weather_raw.get("rainChance"))) or 0.0
    desc = str(weather_raw.get("condition", "")).lower()
    is_rain = bool(weather_raw.get("rain", False)) or ("mưa" in desc) \
        or ("rain" in desc) or rain_prob >= 60.0
    is_heavy_rain = bool(weather_raw.get("heavy_rain", False)) \
        or ("mưa to" in desc) or ("heavy" in desc) or rain_prob >= 85.0

    def _league(key: str, default: float) -> float:
        value = _num(league_raw.get(key))
        return value if value is not None else default

    ctx: Dict[str, Any] = {
        "phase": phase,
        "league": {
            "home_goals": _league("avg_home_goals", 1.50),
            "away_goals": _league("avg_away_goals", 1.20),
            "home_corners": _league("avg_home_corners", 5.3),
            "away_corners": _league("avg_away_corners", 4.5),
            "crosses": _league("avg_crosses", 17.5),
            "shots_blocked": _league("avg_shots_blocked", 3.2),
            "home_cards": _league("avg_home_cards", 1.85),
            "away_cards": _league("avg_away_cards", 2.05),
            "fouls": _league("avg_fouls_team", 11.0),
        },
        "home": _team_ctx(raw_match.get("home") or {}),
        "away": _team_ctx(raw_match.get("away") or {}),
        # Thiếu trọng tài thì {} để cards engine ghi notes thiếu, không
        # bịa avg_cards 4.0 như số thật.
        "referee": raw_match.get("referee") or {},
        "derby": bool(raw_match.get("derby", False)),
        "h2h": raw_match.get("h2h") or {"n": 0},
        "weather": {
            "rain": is_rain,
            "heavy_rain": is_heavy_rain,
            "wind_kmh": wind_kmh,
            "bad_weather": is_rain or wind_kmh >= 20.0,
            "condition": weather_raw.get("condition", ""),
        },
        "market": raw_match.get("market_lines") or {},
        "live": {
            "minute": _int(raw_match.get("minute")),
            "home_score": _int(raw_match.get("home_score")),
            "away_score": _int(raw_match.get("away_score")),
            "ht_home_score": _int(raw_match.get(
                "ht_home_score", raw_match.get("home_score"))),
            "ht_away_score": _int(raw_match.get(
                "ht_away_score", raw_match.get("away_score"))),
            "h1_home_xg": _num(stats.get("h1_home_xg")) or 0.0,
            "h1_away_xg": _num(stats.get("h1_away_xg")) or 0.0,
            "home_corners": _int(stats.get("home_corners")),
            "away_corners": _int(stats.get("away_corners")),
            "ht_home_corners": _int(stats.get(
                "ht_home_corners", stats.get("home_corners"))),
            "ht_away_corners": _int(stats.get(
                "ht_away_corners", stats.get("away_corners"))),
            "home_cards": _int(stats.get("home_cards")),
            "away_cards": _int(stats.get("away_cards")),
            "ht_home_cards": _int(stats.get(
                "ht_home_cards", stats.get("home_cards"))),
            "ht_away_cards": _int(stats.get(
                "ht_away_cards", stats.get("away_cards"))),
            "home_red_cards": _int(stats.get("home_red_cards")),
            "away_red_cards": _int(stats.get("away_red_cards")),
            "home_fouls": _int(stats.get("home_fouls")),
            "away_fouls": _int(stats.get("away_fouls")),
        },
    }
    importance = _num(raw_match.get("importance"))
    if importance is not None:
        ctx["importance"] = importance

    # Chuẩn hóa bảng kèo và lọc các cửa đang bị tạm khóa (suspended)
    normalized_odds: List[Dict[str, Any]] = []
    suspended_count = 0
    raw_list = raw_odds or []

    for item in raw_list:
        if not isinstance(item, dict):
            suspended_count += 1
            continue
        odds = _num(item.get("odds"))
        if item.get("suspended", False) or odds is None or odds <= 1.01 \
                or not item.get("market_group") or not item.get("side") \
                or not item.get("selection_name"):
            suspended_count += 1
            continue
        opening = _num(item.get("opening_odds"))
        normalized_odds.append({
            "market_group": str(item["market_group"]).upper(),
            "sub_type": str(item.get("sub_type",
                                     item["market_group"])).upper(),
            "period": str(item.get("period", "FT")).upper(),
            "side": str(item["side"]).upper(),
            "line": _num(item.get("line")) or 0.0,
            "selection_name": item["selection_name"],
            "odds": odds,
            "opposite_odds": [o for o in
                              (_num(x) for x in
                               item.get("opposite_odds", []) or [])
                              if o is not None and o > 1.01],
            # Thiếu opening thật thì None, không lấy odds hiện tại thay.
            "opening_odds": opening if opening is not None
            and opening > 1.01 else None,
        })

    is_odds_suspended = (len(raw_list) == 0) or (
        len(normalized_odds) == 0 and suspended_count > 0)
    return ctx, normalized_odds, is_odds_suspended
