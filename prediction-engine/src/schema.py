"""Contract dùng chung cho mọi lane của muse-prediction-engine. ĐỌC TRƯỚC KHI CODE LANE KHÁC.

Nguyên tắc: collectors chuẩn hoá snapshot/backend thành MatchContext GIỮ HẾT
thông số gốc (raw_*), engines/ranker/state/api chỉ đọc contract này, không đọc
snapshot thô. Thiếu dữ kiện = None/rỗng + ghi trong inventory['missing'],
TUYỆT ĐỐI không bịa số.

JSON chuẩn hoá (MatchContext.to_dict()):
{
  "fixture_id": str, "league": str|None, "league_name": str|None,
  "kickoff_ms": int|None, "kickoff_iso": str|None, "venue": str|None,
  "home": str, "away": str, "state": "EARLY|LINEUP_CONFIRMED|IN_PLAY|HALF_TIME",
  "score": {"home": int|None, "away": int|None, "clock": str|None, "period": ...},
  "fetched_at": str|None,
  "teams": {"home": TeamContext, "away": TeamContext},
  "h2h": [dict...],            # nguyên văn info.h2h (date/home/away/scores/cardPoints nếu có)
  "referee": {"name": str|None, "stats": dict|None},   # stats: matches/avgYellow/avgRed/avgCardPoints...
  "weather": dict|None,        # tempC/condition/windKmh/humidity/cloudCover/rainChance
  "elo": dict|None,            # snapshot thật hiện null -> missing, không bịa
  "lineup": {"predicted": bool|None, "official": bool,
             "home": {"formation","coach","start_xi":[Player],"bench":[Player],
                      "unavailable":[Player],"doubtful":[Player]},
             "away": {...}, "inference": dict|None},
  "injuries": {"home": [dict có name/status/reason/chance], "away": [...]},
  "player_heat": dict|None,    # thẻ/phạm lỗi từng cầu thủ (playerHeat/fotmobHeat nếu có)
  "live": {"stats": dict|None, "football_live": dict|None},
  "odds": {"available": bool, "bookmaker": str|None, "source": str|None,
           "fetched_at": str|None, "age_sec": int|None, "status": str|None,
           "stale_reason": str|None, "markets": [OddsMarket]},
  "odds_movement": dict,       # oddsMoveObserved nguyên văn nếu có (from/to/at theo market)
  "inventory": {"used": [str], "missing": [str]},  # từng thông số: có dùng được / thiếu
  "raw_fixture": dict, "raw_info": dict, "raw_odds": dict   # giữ hết, không mất thông số
}
TeamContext = {"name","team": dict gốc homeTeam/awayTeam, "standing": dict|None (BXH),
  "form": [W/D/L], "last_five": [dict], "last_ten": [dict],
  "venue_form": [W/D/L], "venue_last_five": [dict],
  "stats": TeamStatsLayers, "featured": [dict], "manager": str|None}
TeamStatsLayers = {"flat": dict gốc teamStats.home/away (avgCorners/avgFouls/ppda/...),
  "layers": dict|None (season/seasonHome/seasonAway/recent10... mỗi metric {n,sum,avg}),
  "xg_layers": dict|None, "season_coverage": dict|None, "source": str|None}
OddsMarket = {"id": str (id thật vd "asian-handicap"), "group": "1X2|HDC|OU|BTTS|Corner|Card",
  "period": "FT|H1", "name": str, "bookmaker","provider","source","fetched_at",
  "age_sec","status","unit": str|None,
  "lines": [OddsLine]}   # alt-line ladder: MỌI values[] giữ hết, không chỉ line chính
OddsLine = {"selection": str (vd "Sunderland -0.5", "Tài 2.5", "Hòa"),
  "odd": float, "line": float|None (số line parse từ selection: -0.5 / 2.5),
  "opening_odd": float|None, "previous_odd": float|None}  # biến động kèo nếu nguồn có
Candidate (engine -> ranker): {"market_id","group","period","selection","line","odd",
  "model_prob": float 0..1, "fair_prob": float|None (devig), "edge": float|None,
  "score": float|None 0..100, "reasons": [str], "missing": [str], "scenario": str|None}
Pick (ranker -> api/state): Candidate + {"round": 1|2|3, "state": str,
  "win_prob_pct": float (tỷ lệ ăn, không thổi), "why": str (vì sao, tiếng Việt dễ hiểu),
  "sanity_vs_book": str, "concentration_note": str|None}
Luật Sếp áp ở ranker/state: đúng 1 Pick chính/trận/lượt cho sổ (UI Top
1-2), odd>=1.8 là điểm cộng ưu tiên trong S_market không chặn cứng,
không bỏ trận, không max-edge, xét mọi market cùng kịch bản, trận chưa
bóng lăn lúc capture lượt 1 mới vào sổ, trận đã vào sổ đi đủ 4 pha.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

STATES = ("EARLY", "LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME")
MARKET_GROUPS = ("1X2", "HDC", "OU", "BTTS", "Corner", "Card", "DC")

# id market thật (odds.markets[].id) -> (group, period). Verify từ snapshot thật.
MARKET_MAP = {
    "1x2": ("1X2", "FT"), "asian-handicap": ("HDC", "FT"),
    "over-under": ("OU", "FT"), "both-teams-to-score": ("BTTS", "FT"),
    "total-corners": ("Corner", "FT"), "corners-spread": ("Corner", "FT"),
    "total-cards": ("Card", "FT"),
    "1x2-first-half": ("1X2", "H1"), "asian-handicap-first-half": ("HDC", "H1"),
    "over-under-first-half": ("OU", "H1"),
    "corners-first-half": ("Corner", "H1"),
    "corners-spread-first-half": ("Corner", "H1"),
    "cards-first-half": ("Card", "H1"),
    # BTTS H1: snapshot cũ không có; backend local (sports.js lane B
    # 01/01/2027) đã request period=h1 both_teams_to_score -> map sẵn,
    # payload không có thì inventory ghi missing, không bịa kèo.
    "both-teams-to-score-first-half": ("BTTS", "H1"),
    # H2 (lượt 3 sau HT): id thật verify trong snapshot Championship
    # lượt 3 (1x2/OU/BTTS/corners second-half + alt-line OU/góc H2).
    # Id chưa thấy trong payload chỉ kích hoạt khi payload thật có.
    "1x2-second-half": ("1X2", "H2"),
    "asian-handicap-second-half": ("HDC", "H2"),
    "over-under-second-half": ("OU", "H2"),
    "both-teams-to-score-second-half": ("BTTS", "H2"),
    "corners-second-half": ("Corner", "H2"),
    "corners-spread-second-half": ("Corner", "H2"),
    "cards-second-half": ("Card", "H2"),
    "cards-spread": ("Card", "FT"),
    "cards-spread-first-half": ("Card", "H1"),
    "cards-spread-second-half": ("Card", "H2"),
    # Double-chance: SharpAPI supplement backend local; snapshot cũ 0.
    "double-chance": ("DC", "FT"),
    "double-chance-first-half": ("DC", "H1"),
    "double-chance-second-half": ("DC", "H2"),
}


@dataclass
class OddsLine:
    selection: str
    odd: float
    line: Optional[float] = None
    opening_odd: Optional[float] = None
    previous_odd: Optional[float] = None
    # Alt-line ladder (backend lines[]): nhà cái từng line, mốc chính,
    # khoảng cách tới mốc chính, overround của cặp line đó.
    bookmaker: Optional[str] = None
    is_main: Optional[bool] = None
    dist_from_main: Optional[float] = None
    overround: Optional[float] = None
    opening_line: Optional[float] = None
    previous_line: Optional[float] = None
    price_changed_at: Optional[str] = None
    price_seen_at: Optional[str] = None


@dataclass
class OddsMarket:
    id: str
    group: str
    period: str
    name: str = ""
    bookmaker: Optional[str] = None
    provider: Optional[str] = None
    source: Optional[str] = None
    fetched_at: Optional[str] = None
    age_sec: Optional[float] = None
    status: Optional[str] = None
    unit: Optional[str] = None
    lines: list = field(default_factory=list)  # list[OddsLine] — alt-line ladder
    main_line: Optional[float] = None
    consensus: Optional[dict] = None  # {booksAvailable, bestAltOdd[...]}


@dataclass
class TeamStatsLayers:
    flat: dict = field(default_factory=dict)
    layers: Optional[dict] = None
    xg_layers: Optional[dict] = None
    season_coverage: Optional[dict] = None
    source: Optional[str] = None


@dataclass
class Candidate:
    market_id: str
    group: str
    period: str
    selection: str
    odd: float
    model_prob: float
    line: Optional[float] = None
    fair_prob: Optional[float] = None
    edge: Optional[float] = None
    score: Optional[float] = None
    reasons: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    scenario: Optional[str] = None


@dataclass
class Pick(Candidate):
    round: int = 1
    state: str = "EARLY"
    win_prob_pct: float = 0.0
    why: str = ""
    sanity_vs_book: str = ""
    concentration_note: Optional[str] = None


@dataclass
class MatchContext:
    fixture_id: str
    home: str
    away: str
    league: Optional[str] = None
    league_name: Optional[str] = None
    kickoff_ms: Optional[int] = None
    kickoff_iso: Optional[str] = None
    venue: Optional[str] = None
    state: str = "EARLY"
    score: dict = field(default_factory=dict)
    fetched_at: Optional[str] = None
    teams: dict = field(default_factory=dict)
    h2h: list = field(default_factory=list)
    referee: dict = field(default_factory=dict)
    weather: Optional[dict] = None
    elo: Optional[dict] = None
    lineup: dict = field(default_factory=dict)
    injuries: dict = field(default_factory=dict)
    player_heat: Optional[dict] = None
    live: dict = field(default_factory=dict)
    odds: dict = field(default_factory=dict)  # odds["markets"]: list[OddsMarket]
    odds_movement: dict = field(default_factory=dict)
    inventory: dict = field(default_factory=lambda: {"used": [], "missing": []})
    derived: dict = field(default_factory=dict)  # collectors.derived: elo/h2h/shock...
    raw_fixture: dict = field(default_factory=dict)
    raw_info: dict = field(default_factory=dict)
    raw_odds: dict = field(default_factory=dict)

    def markets(self) -> list:
        return self.odds.get("markets") or []

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def candidate_to_dict(c: Candidate) -> dict:
    return asdict(c)
