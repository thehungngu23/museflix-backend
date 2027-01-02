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
import re
import unicodedata
from dataclasses import is_dataclass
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


def _live_ctx(raw_match: Dict[str, Any], stats: Dict[str, Any],
              phase: str) -> Dict[str, Any]:
    """Live dict chỉ chứa số thật có mặt trong payload."""
    live: Dict[str, Any] = {}
    minute = _num(raw_match.get("minute"))
    if minute is not None:
        live["minute"] = int(minute)
    elif phase == "HALF_TIME":
        live["minute"] = 45
    pairs = (
        ("home_score", raw_match.get("home_score")),
        ("away_score", raw_match.get("away_score")),
        ("ht_home_score", raw_match.get("ht_home_score")),
        ("ht_away_score", raw_match.get("ht_away_score")),
        ("home_corners", stats.get("home_corners")),
        ("away_corners", stats.get("away_corners")),
        ("ht_home_corners", stats.get("ht_home_corners")),
        ("ht_away_corners", stats.get("ht_away_corners")),
        ("home_cards", stats.get("home_cards")),
        ("away_cards", stats.get("away_cards")),
        ("ht_home_cards", stats.get("ht_home_cards")),
        ("ht_away_cards", stats.get("ht_away_cards")),
        ("home_red_cards", stats.get("home_red_cards")),
        ("away_red_cards", stats.get("away_red_cards")),
        ("home_fouls", stats.get("home_fouls")),
        ("away_fouls", stats.get("away_fouls")),
    )
    for key, value in pairs:
        num = _num(value)
        if num is not None:
            live[key] = int(num)
    for key in ("h1_home_xg", "h1_away_xg"):
        num = _num(stats.get(key))
        if num is not None:
            live[key] = num
    return live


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
    # Nguồn cron gắn league là mã chuỗi ("eng.1"), weather/stats/referee
    # có thể lệch shape: chỉ dict mới đọc .get, còn lại coi như thiếu
    # (02/01/2027 league chuỗi làm evaluate 422 AttributeError).
    stats = raw_match.get("stats") if isinstance(raw_match.get("stats"), dict) else {}
    weather_raw = raw_match.get("weather") if isinstance(raw_match.get("weather"), dict) else {}
    league_raw = raw_match.get("league") if isinstance(raw_match.get("league"), dict) else {}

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
        "referee": raw_match.get("referee") if isinstance(raw_match.get("referee"), dict) else {},
        "derby": bool(raw_match.get("derby", False)),
        "h2h": raw_match.get("h2h") if isinstance(raw_match.get("h2h"), dict) else {"n": 0},
        "weather": {
            "rain": is_rain,
            "heavy_rain": is_heavy_rain,
            "wind_kmh": wind_kmh,
            "bad_weather": is_rain or wind_kmh >= 20.0,
            "condition": weather_raw.get("condition", ""),
        },
        "market": raw_match.get("market_lines") if isinstance(raw_match.get("market_lines"), dict) else {},
        # Live presence-aware (lane D P0-1): chỉ truyền field nguồn cấp
        # thật. Thiếu tỷ số/góc/thẻ HT thì VẮNG khóa để engine
        # fail-closed, tuyệt đối không _int mặc định 0 bịa HT 0-0.
        "live": _live_ctx(raw_match, stats, phase),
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


# ---------------------------------------------------------------------------
# Market map + selection normalization (tách từ pipeline 23:20 01/01/2027).
# Pipeline chỉ điều phối engine/ranker/SWR; adapter chịu trách nhiệm dịch
# tên market/selection của nhà cái sang contract nội bộ.
# ---------------------------------------------------------------------------

MARKET_MAP = {
    "1x2": ("goals", "1X2", "FT"), "1x2-first-half": ("goals", "1X2", "H1"),
    "1x2-second-half": ("goals", "1X2", "H2"),
    "asian-handicap": ("goals", "HDC", "FT"),
    "asian-handicap-first-half": ("goals", "HDC", "H1"),
    "asian-handicap-second-half": ("goals", "HDC", "H2"),
    "over-under": ("goals", "OU", "FT"),
    "over-under-first-half": ("goals", "OU", "H1"),
    "over-under-second-half": ("goals", "OU", "H2"),
    "both-teams-to-score": ("goals", "BTTS", "FT"),
    "both-teams-to-score-first-half": ("goals", "BTTS", "H1"),
    "both-teams-to-score-second-half": ("goals", "BTTS", "H2"),
    "double-chance": ("goals", "DC", "FT"),
    "double-chance-first-half": ("goals", "DC", "H1"),
    "double-chance-second-half": ("goals", "DC", "H2"),
    "total-corners": ("corners", "CORNER_OU", "FT"),
    "corners-first-half": ("corners", "CORNER_OU", "H1"),
    "corners-second-half": ("corners", "CORNER_OU", "H2"),
    "corners-spread": ("corners", "CORNER_HDC", "FT"),
    "corners-spread-first-half": ("corners", "CORNER_HDC", "H1"),
    "corners-spread-second-half": ("corners", "CORNER_HDC", "H2"),
    "total-cards": ("cards", "CARD_OU", "FT"),
    "cards-first-half": ("cards", "CARD_OU", "H1"),
    "cards-second-half": ("cards", "CARD_OU", "H2"),
}

# Alias nhà cái -> tên canonical đã chuẩn hóa token. Chỉ alias không mơ hồ;
# tên trùng giữa hai đội trong cùng trận sẽ bị normalize_selection trả None.
TEAM_ALIASES = {
    "man utd": "manchester united", "man united": "manchester united",
    "man city": "manchester city", "wolves": "wolverhampton wanderers",
    "nottm forest": "nottingham forest", "forest": "nottingham forest",
    "psg": "paris saint germain", "paris sg": "paris saint germain",
    "spurs": "tottenham hotspur", "tottenham": "tottenham hotspur",
    "brighton": "brighton hove albion",
    "bournemouth": "afc bournemouth", "newcastle": "newcastle united",
    "west ham": "west ham united", "leeds": "leeds united",
    "sheff utd": "sheffield united", "sheff wed": "sheffield wednesday",
    "qpr": "queens park rangers", "inter": "inter milan",
    "ac milan": "milan", "atletico": "atletico madrid",
    "athletic": "athletic bilbao", "betis": "real betis",
    "sociedad": "real sociedad", "bayern": "bayern munich",
    "dortmund": "borussia dortmund", "bvb": "borussia dortmund",
    "leverkusen": "bayer leverkusen", "gladbach": "borussia monchengladbach",
}
_TOKEN_ALIASES = {"utd": "united", "st": "saint", "nottm": "nottingham",
                  "sheff": "sheffield", "wolves": "wolverhampton wanderers"}
_DROP_TOKENS = {"fc", "afc", "cf", "sc", "the"}


def normalize_team_name(value: Any) -> str:
    """Chuẩn hóa tên đội: bỏ dấu, dấu câu, hậu tố FC/AFC, viết tắt token."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("&", " and ")
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text):
        token = _TOKEN_ALIASES.get(token, token)
        tokens.extend(token.split())
    normalized = " ".join(t for t in tokens if t not in _DROP_TOKENS)
    # Thay alias cả khi nằm trong selection dài, vd double-chance
    # "Man Utd hoặc Hòa" -> "manchester united hoac hoa".
    for alias, canonical in sorted(TEAM_ALIASES.items(),
                                   key=lambda kv: -len(kv[0])):
        normalized = re.sub(r"\b" + re.escape(alias) + r"\b",
                            canonical, normalized)
    return normalized


def _get(obj: Any, *keys: str) -> Any:
    for key in keys:
        if isinstance(obj, dict):
            if obj.get(key) is not None:
                return obj[key]
        elif obj is not None and getattr(obj, key, None) is not None:
            return getattr(obj, key)
    return None


def _team_names(ctx: Any, side: str) -> List[str]:
    """Tên đội từ MatchContext dataclass, dict API, hoặc object lồng nhau.

    Hỗ trợ ctx.home_name, ctx.home='...', ctx['home']['name'],
    ctx.home.name và standing shortName/name. Không gọi .lower() lên dict.
    """
    names: List[str] = []
    direct = _get(ctx, side + "_name", side + "Name")
    if isinstance(direct, str):
        names.append(direct)
    team = _get(ctx, side)
    if isinstance(team, str):
        names.append(team)
    elif team is not None:
        for key in ("name", "team_name", "teamName", "short_name",
                    "shortName", "display_name", "displayName"):
            value = _get(team, key)
            if isinstance(value, str):
                names.append(value)
    teams = _get(ctx, "teams") or {}
    side_team = _get(teams, side) or {}
    standing = _get(side_team, "standing") or {}
    for source in (side_team, standing):
        for key in ("name", "team_name", "teamName", "short_name",
                    "shortName", "display_name", "displayName"):
            value = _get(source, key)
            if isinstance(value, str):
                names.append(value)
    # Giữ thứ tự, bỏ trùng sau chuẩn hóa.
    out, seen = [], set()
    for name in names:
        norm = normalize_team_name(name)
        if norm and norm not in seen:
            seen.add(norm); out.append(name)
    return out


def _matches_team(selection_norm: str, ctx: Any, side: str) -> bool:
    for name in _team_names(ctx, side):
        norm = normalize_team_name(name)
        if not norm:
            continue
        if selection_norm == norm:
            return True
        # Tên ngắn là tiền tố token đầy đủ, vd Brighton -> Brighton...
        if norm.startswith(selection_norm + " "):
            return True
        # Selection chứa trọn tên/alias, dùng cho double-chance.
        if (" " + norm + " ") in (" " + selection_norm + " "):
            return True
    return False


def normalize_selection(ctx: Any, market_id: Any, selection: Any):
    """Dịch selection nhà cái -> home/away/draw/over/under/yes/no/DC."""
    raw = str(selection or "").strip()
    market = str(market_id or "").lower()
    # Bỏ line ở cuối selection đội, vd 'Man Utd -0.5'.
    name_part = re.sub(r"[+-]?\d+(?:\.\d+)?\s*$", "", raw).strip()
    norm = normalize_team_name(name_part)
    low = raw.lower()
    if "double-chance" in market:
        compact = re.sub(r"[^12x]", "", low)
        if compact in ("1x", "x1"):
            return "home_draw"
        if compact in ("x2", "2x"):
            return "draw_away"
        if compact == "12":
            return "home_away"
        has_home = _matches_team(norm, ctx, "home")
        has_away = _matches_team(norm, ctx, "away")
        has_draw = bool(re.search(r"\b(hoa|draw)\b", norm))
        if has_home and has_draw and not has_away:
            return "home_draw"
        if has_away and has_draw and not has_home:
            return "draw_away"
        if has_home and has_away and not has_draw:
            return "home_away"
        return None
    # Chỉ nhận diện theo loại market để tên đội bắt đầu Tai/Xiu/Co
    # không bị dịch nhầm thành Tài/Xỉu/BTTS.
    if norm in ("hoa", "draw", "x") and (not market or "1x2" in market):
        return "draw"
    ou_market = not market or any(k in market for k in (
        "over-under", "total-", "corners", "cards"))
    if ou_market and (norm.startswith("tai") or norm == "over"):
        return "over"
    if ou_market and (norm.startswith("xiu") or norm == "under"):
        return "under"
    if norm in ("co", "yes") and (not market or "both-teams" in market):
        return "yes"
    if norm in ("khong", "no") and (not market or "both-teams" in market):
        return "no"
    matched = [side for side in ("home", "away")
               if _matches_team(norm, ctx, side)]
    # Mơ hồ (alias khớp cả hai đội) thì loại candidate, không đoán.
    return matched[0] if len(matched) == 1 else None
