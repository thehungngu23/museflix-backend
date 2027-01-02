"""Phân loại giải đấu cho lọc đa giải (Sếp chốt 19:27 02/01/2027).

Luật:
- Elo/xG (seed, prior, cập nhật FINISHED, mẫu lastTen/venue) CHỈ lấy
  từ Domestic League + UCL/UEL/UECL. Carabao/FA Cup vòng sớm/Copa/
  giao hữu không được đè sức mạnh giải chính: trận cúp vẫn DÙNG Elo
  giải chính của đội để dự đoán, nhưng kết quả cúp không cập nhật
  Elo và mẫu cúp không vào prior/xG.
- rest_days ngược lại đếm MỌI giải (mệt là mệt bất kể cúp hay giải).
- FA/Carabao/Copa (cúp quốc nội) Lượt 1 luôn THAM KHẢO; chỉ Lượt 2
  sau XI chính thức mới nâng tin cậy (confidence cap ở scorer).

Nhận diện từ slug ESPN thật trong snapshot (eng.1, eng.2, ksa.1,
eng.league_cup, uefa.champions, uefa.europa, uefa.europa.conf,
afc.champions) + tên giải khi payload chỉ cấp tên. Không nhận diện
được -> kind='unknown', elo_xg_eligible=False (fail-closed cho
Elo/xG), nhưng KHÔNG cap Tham khảo (cap chỉ cúp quốc nội nhận diện
được, tránh cap oan giải lạ).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Optional

UEFA_SLUGS = {
    "uefa.champions": "UCL",
    "uefa.europa": "UEL",
    "uefa.europa.conf": "UECL",
    "uefa.conference": "UECL",
}

CUP_SLUGS = {
    "eng.fa", "eng.league_cup", "esp.copa_del_rey", "ita.coppa_italia",
    "ger.dfb_pokal", "fra.coupe_de_france", "fra.coupe_de_la_ligue",
    "ned.knvb_cup", "por.taca_de_portugal", "sco.scottish_cup",
    "sco.league_cup", "tur.turkish_cup", "bel.belgian_cup",
}

FRIENDLY_SLUGS = {
    "fifa.friendly", "club.friendly", "friendly", "intl.friendly",
}

# Tên giải quốc nội hay gặp khi payload không cấp slug.
DOMESTIC_LEAGUE_NAMES = {
    "premier league", "english premier league", "championship",
    "english league championship", "league one", "league two",
    "la liga", "laliga", "segunda division", "serie a", "serie b",
    "bundesliga", "2 bundesliga", "ligue 1", "ligue 2", "eredivisie",
    "primeira liga", "scottish premiership", "saudi pro league",
    "v league 1", "v league", "j1 league", "k league 1",
    "super lig", "belgian pro league", "a league", "mls",
    "major league soccer", "brasileirao", "liga mx",
}

UEFA_NAMES = {
    "uefa champions league": "UCL", "champions league": "UCL",
    "ucl": "UCL", "uefa europa league": "UEL", "europa league": "UEL",
    "uel": "UEL", "uefa conference league": "UECL",
    "uefa europa conference league": "UECL",
    "conference league": "UECL", "uecl": "UECL",
}

CUP_NAME_HINTS = (
    "fa cup", "carabao", "efl cup", "league cup", "copa del rey",
    "copa de la liga", "coppa italia", "dfb pokal", "coupe de france",
    "coupe de la ligue", "knvb cup", "taca de portugal",
    "scottish cup", "turkish cup", "belgian cup", "copa do brasil",
    "copa argentina", "domestic cup",
)

FRIENDLY_HINTS = ("friendly", "giao huu", "pre season", "preseason",
                  "club friendly", "international friendly")

# Slug giải quốc nội ESPN: mã nước 3 chữ + hạng số (eng.1, esp.2,
# ksa.1, vie.1...). Cúp châu lục khác (afc.champions) không khớp và
# cũng không thuộc UCL/UEL/UECL nên bị loại khỏi Elo/xG theo luật.
_DOMESTIC_SLUG = re.compile(r"^[a-z]{3}\.\d+$")


def _fold(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def classify_competition(league: Any = None,
                         league_name: Any = None) -> Dict[str, Any]:
    """Phân loại 1 giải từ slug và/hoặc tên.

    Trả {kind, label, elo_xg_eligible, confidence_cap_tham_khao,
    reason}. kind: domestic_league|uefa_club|domestic_cup|friendly|
    other|unknown.
    """
    slug = str(league or "").strip().lower()
    name = _fold(league_name) or _fold(league)

    def out(kind, label, eligible, cap, reason):
        return {"kind": kind, "label": label,
                "elo_xg_eligible": eligible,
                "confidence_cap_tham_khao": cap, "reason": reason}

    if slug in UEFA_SLUGS:
        return out("uefa_club", UEFA_SLUGS[slug], True, False,
                   "UCL/UEL/UECL duoc vao Elo/xG")
    if slug in CUP_SLUGS:
        return out("domestic_cup", slug, False, True,
                   "cup quoc noi: khong cap nhat Elo/xG, Luot 1 "
                   "luon Tham khao")
    if slug in FRIENDLY_SLUGS:
        return out("friendly", slug, False, False,
                   "giao huu: khong vao Elo/xG")
    if _DOMESTIC_SLUG.match(slug):
        return out("domestic_league", slug, True, False,
                   "domestic league duoc vao Elo/xG")
    if name in UEFA_NAMES:
        return out("uefa_club", UEFA_NAMES[name], True, False,
                   "UCL/UEL/UECL duoc vao Elo/xG")
    if any(hint in name for hint in FRIENDLY_HINTS):
        return out("friendly", name, False, False,
                   "giao huu: khong vao Elo/xG")
    if any(hint in name for hint in CUP_NAME_HINTS):
        return out("domestic_cup", name, False, True,
                   "cup quoc noi: khong cap nhat Elo/xG, Luot 1 "
                   "luon Tham khao")
    if name in DOMESTIC_LEAGUE_NAMES:
        return out("domestic_league", name, True, False,
                   "domestic league duoc vao Elo/xG")
    if slug:
        # Slug có cấu trúc nhưng không thuộc nhóm được phép (vd
        # afc.champions, uefa.super_cup): loại khỏi Elo/xG, không cap.
        return out("other", slug, False, False,
                   "ngoai Domestic+UCL/UEL/UECL: khong vao Elo/xG")
    return out("unknown", name or None, False, False,
               "khong nhan dien duoc giai: fail-closed Elo/xG")


def elo_xg_eligible(league: Any = None,
                    league_name: Any = None) -> bool:
    return classify_competition(league, league_name)["elo_xg_eligible"]


def is_domestic_cup(league: Any = None,
                    league_name: Any = None) -> bool:
    return classify_competition(
        league, league_name)["kind"] == "domestic_cup"


def entry_eligible(entry: Any, ctx_league: Any = None,
                   ctx_league_name: Any = None) -> bool:
    """1 trận trong lastTen/venueLastFive có vào mẫu Elo/xG không.

    Entry cấp leagueSlug/league thật -> phân loại theo chính nó
    (Carabao lẫn trong lastTen bị loại dù trận sắp đá là giải chính).
    Entry thiếu slug (snapshot cũ/synthetic) -> thừa hưởng giải của
    trận sắp đá, ghi rõ giả định này ở nơi gọi.
    """
    if not isinstance(entry, dict):
        return False
    slug = entry.get("leagueSlug") or entry.get("league_slug") \
        or entry.get("league")
    name = entry.get("leagueName") or entry.get("league_name")
    if slug or name:
        return elo_xg_eligible(slug, name)
    return elo_xg_eligible(ctx_league, ctx_league_name)


def filter_eligible_entries(entries, ctx_league: Any = None,
                            ctx_league_name: Any = None) -> list:
    return [e for e in entries or []
            if entry_eligible(e, ctx_league, ctx_league_name)]


__all__ = ["classify_competition", "elo_xg_eligible",
           "is_domestic_cup", "entry_eligible",
           "filter_eligible_entries"]
