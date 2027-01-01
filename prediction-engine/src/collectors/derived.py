"""Dữ kiện suy ra (derived) từ dữ liệu THẬT đã có trong snapshot — lane B
01/01/2027. Mỗi hàm ghi rõ nguồn + mẫu n; thiếu dữ kiện trả None/rỗng,
TUYỆT ĐỐI không bịa số. Đây là lớp bổ sung cho các field snapshot không
cấp trực tiếp:

- Elo: snapshot `elo=null` mọi giải -> tự tính từ kết quả lastTen thật
  (đồ thị trận: đội trong slate + đối thủ của họ, dedupe theo ngày/cặp,
  chạy Elo theo thứ tự thời gian, prior 1500, lợi thế sân nhà 60,
  K=20 có hệ số chênh bàn). Nhãn trung thực: "elo-tu-tinh-last10",
  KHÔNG phải Elo chính thức; mẫu mỗi đội ~10 trận nên engine chỉ dùng
  hệ số co sẵn của nó. Đội <5 trận trong đồ thị -> None (fail-closed).
- H2H: từ info.h2h (tỉ số; cardPoints chỉ một số trận EPL; góc/phạm lỗi
  chỉ khi backend mới gắn cornersHome/foulsHome...). Trọng số decay
  tuổi trận (half-life 3 năm) + ưu tiên đúng sân hiện tại nhẹ.
- Lineup Shock / missing quality: featured (bàn+kiến tạo) vắng mặt khỏi
  XI dự kiến/chính thức và nằm trong injuries/unavailable -> phần sản
  lượng tấn công mất; doubtful tính một nửa. Không có nguồn chấn thương
  (injuriesMeta.available=False) và không có XI -> None, không coi 0.
- xi_card_risk: playerHeat/fotmobHeat thật (thẻ/phạm lỗi từng người)
  khớp tên XI; xi_corner_boost: tỉ lệ cầu thủ biên trong XI (posDetail).
- League averages: standings.full thật (GF/GA/played) thay mặc định cứng.
- Odds history: opening = giá đầu tiên quan sát, previous = giá liền
  trước trong file lịch sử thật (semantics first-observed, không phải
  giá mở cửa nhà cái).
- merge_missing: referee/weather/injuries mất giữa lượt (cache race) ->
  lấp từ snapshot cũ hơn CÙNG trận, ghi nguồn + thời điểm, không bịa.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ELO_PRIOR = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 60.0
ELO_MIN_MATCHES = 5


def _norm_name(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _parse_date(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


# ---------------------------------------------------------------- Elo
def elo_from_last_ten(ctxs) -> dict:
    """Elo tự tính từ lastTen của mọi ctx trong slate. Trả
    {team_name: {"elo": float, "n": int}} chỉ đội đủ mẫu."""
    matches = {}
    for ctx in ctxs:
        for side in ("home", "away"):
            team = ctx.teams.get(side) or {}
            name = ctx.home if side == "home" else ctx.away
            for m in team.get("last_ten") or []:
                opp, gf, ga = m.get("opponent"), m.get("gf"), m.get("ga")
                if not opp or gf is None or ga is None:
                    continue
                home_team = name if m.get("homeAway") == "home" else opp
                away_team = opp if m.get("homeAway") == "home" else name
                hg = gf if m.get("homeAway") == "home" else ga
                ag = ga if m.get("homeAway") == "home" else gf
                key = (str(m.get("date") or ""), home_team, away_team)
                matches[key] = (str(m.get("date") or ""), home_team,
                                away_team, float(hg), float(ag))
    ratings, counts = {}, {}
    for date, home, away, hg, ag in sorted(matches.values()):
        rh = ratings.get(home, ELO_PRIOR)
        ra = ratings.get(away, ELO_PRIOR)
        exp_h = 1.0 / (1.0 + 10.0 ** (-((rh + ELO_HOME_ADV) - ra) / 400.0))
        score_h = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        margin = 1.0 + 0.25 * min(3.0, abs(hg - ag) - 1.0) if hg != ag else 1.0
        delta = ELO_K * margin * (score_h - exp_h)
        ratings[home], ratings[away] = rh + delta, ra - delta
        counts[home] = counts.get(home, 0) + 1
        counts[away] = counts.get(away, 0) + 1
    return {t: {"elo": round(r, 1), "n": counts[t]}
            for t, r in ratings.items() if counts[t] >= ELO_MIN_MATCHES}


def apply_elo(ctxs) -> dict:
    """Gắn ctx.elo khi snapshot null mà tính được; giữ nguyên Elo nguồn
    thật nếu backend sau này cấp. Trả bảng Elo đã tính (để báo cáo)."""
    table = elo_from_last_ten(ctxs)
    for ctx in ctxs:
        if ctx.elo:
            continue
        h, a = table.get(ctx.home), table.get(ctx.away)
        if h and a:
            ctx.elo = {"home": h["elo"], "away": a["elo"],
                       "source": "elo-tu-tinh-last10",
                       "n_home": h["n"], "n_away": a["n"],
                       "note": "Elo tu tinh tu ket qua last10 that, "
                               "prior 1500 K=20 san nha +60; khong phai "
                               "Elo chinh thuc"}
    return table


# ---------------------------------------------------------------- H2H
def h2h_summary(ctx, now=None) -> dict:
    """Tổng hợp H2H có decay tuổi; định hướng theo đội nhà/khách HIỆN TẠI.
    goals luôn có khi có tỉ số; cards/corners/fouls chỉ khi dòng H2H có
    field thật, kèm n riêng từng loại."""
    now = now or _parse_date(ctx.fetched_at) or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    acc = {k: [0.0, 0.0] for k in
           ("home_gf", "away_gf", "home_cf", "away_cf",
            "home_corners", "away_corners", "home_fouls", "away_fouls")}
    n = {"goals": 0, "cards": 0, "corners": 0, "fouls": 0}
    for m in ctx.h2h or []:
        hs, as_ = m.get("homeScore"), m.get("awayScore")
        if hs is None or as_ is None:
            continue
        same_venue = _norm_name(m.get("home")) == _norm_name(ctx.home)
        d = _parse_date(m.get("date"))
        age_years = max(0.0, (now - d).total_seconds() / 31557600.0) \
            if d else 3.0
        w = 0.5 ** (age_years / 3.0) * (1.0 if same_venue else 0.85)
        pairs = [("home_gf", hs if same_venue else as_),
                 ("away_gf", as_ if same_venue else hs)]
        n["goals"] += 1
        hc = m.get("homeCardPoints", m.get("cardPointsHome"))
        ac = m.get("awayCardPoints", m.get("cardPointsAway"))
        if hc is not None and ac is not None:
            pairs += [("home_cf", hc if same_venue else ac),
                      ("away_cf", ac if same_venue else hc)]
            n["cards"] += 1
        for key, hk, ak in (("corners", "cornersHome", "cornersAway"),
                            ("fouls", "foulsHome", "foulsAway")):
            hv, av = m.get(hk), m.get(ak)
            if hv is not None and av is not None:
                pairs += [(f"home_{key}", hv if same_venue else av),
                          (f"away_{key}", av if same_venue else hv)]
                n[key] += 1
        for key, val in pairs:
            acc[key][0] += w * float(val)
            acc[key][1] += w
    out = {"n": n["goals"], "n_cards": n["cards"],
           "n_corners": n["corners"], "n_fouls": n["fouls"],
           "source": "info.h2h decay half-life 3 nam, cung san x1.0 "
                     "dao san x0.85"}
    for key, (num, den) in acc.items():
        if den > 0:
            out[key] = round(num / den, 3)
    return out


# ------------------------------------------------- Lineup shock / XI
def _featured_share(team) -> list:
    feat = team.get("featured") or []
    total = sum((f.get("goals") or 0) + (f.get("assists") or 0)
                for f in feat)
    return [(f.get("name"),
             ((f.get("goals") or 0) + (f.get("assists") or 0)) / total
             if total else 0.0) for f in feat if f.get("name")]


def lineup_shock(ctx, side: str):
    """(attack_missing_quality, defence_missing_quality, chi tiết) hoặc
    (None, None, lý do) khi không nguồn. Chỉ featured vắng mặt mới tính
    nặng; unavailable không featured tính nhỏ; doubtful featured tính
    một nửa. Trần 0.45 — featured chỉ top-2, không suy toàn đội."""
    team = ctx.teams.get(side) or {}
    lu = (ctx.lineup or {}).get(side) or {}
    xi = {_norm_name(p.get("name")) for p in lu.get("start_xi") or []}
    unavailable = {_norm_name(p.get("name"))
                   for p in lu.get("unavailable") or []}
    doubtful = {_norm_name(p.get("name")) for p in lu.get("doubtful") or []}
    injuries = ctx.injuries.get(side) if isinstance(ctx.injuries, dict) \
        else None
    inj_names = {_norm_name(i.get("name")) for i in injuries or []
                 if isinstance(i, dict)}
    meta = (ctx.raw_info or {}).get("injuriesMeta") or {}
    has_source = bool(xi) or bool(unavailable) or \
        meta.get("available") is True
    if not has_source:
        return None, None, "khong nguon XI/chan thuong (injuriesMeta " \
                           "available!=True va khong XI)"
    att = 0.0
    absent_featured = []
    for name, share in _featured_share(team):
        key = _norm_name(name)
        if xi and key in xi:
            continue
        if key in unavailable or key in inj_names:
            att += 0.55 * share
            absent_featured.append(name)
        elif key in doubtful:
            att += 0.28 * share
            absent_featured.append(name + " (doubtful)")
        elif xi:
            # featured không có trong XI dự kiến nhưng không rõ lý do:
            # tính nhẹ, ghi rõ là suy luận từ XI dự kiến
            att += 0.20 * share
            absent_featured.append(name + " (vang XI du kien)")
    extra_out = len([u for u in unavailable
                     if u not in {_norm_name(n) for n, _ in
                                  _featured_share(team)}])
    att = min(0.45, att + min(0.06, 0.015 * extra_out))
    # Phòng ngự: featured là số liệu tấn công; unavailable vị trí thủ
    # chỉ biết khi lineup ghi pos — thiếu thì để None từng phía.
    def_out = [p for p in lu.get("unavailable") or []
               if str(p.get("pos") or "").upper() in ("D", "G", "GK", "DF")]
    defence = min(0.30, 0.06 * len(def_out)) if def_out else \
        (0.0 if unavailable or meta.get("available") is True else None)
    detail = {"absent_featured": absent_featured,
              "unavailable_n": len(unavailable),
              "injuries_n": len(inj_names),
              "xi_named": len(xi),
              "source": "featured(g+a share) x injuries/unavailable/XI"}
    return round(att, 3), (round(defence, 3) if defence is not None
                           else None), detail


_WIDE_POS = ("LB", "RB", "LWB", "RWB", "LW", "RW", "LM", "RM",
             "CD-L", "CD-R")


def xi_corner_boost(ctx, side: str):
    """0..1 từ tỉ lệ cầu thủ biên trong XI thật; None khi không XI.
    Tín hiệu yếu — engine đã co trọng số theo pha."""
    xi = ((ctx.lineup or {}).get(side) or {}).get("start_xi") or []
    if len(xi) < 8:
        return None
    wide = sum(1 for p in xi
               if str(p.get("pos_detail") or "").upper().startswith(
                   _WIDE_POS))
    return round(min(1.0, max(0.0, wide / 6.0)), 3)


def xi_card_risk(ctx, side: str):
    """0..1 từ playerHeat thật khớp tên XI: thẻ điểm/90 + phạm lỗi/90.
    None khi không heat hoặc khớp <6 người (không bịa)."""
    heat = ctx.player_heat or {}
    rows = heat.get(side) if isinstance(heat, dict) else None
    xi = ((ctx.lineup or {}).get(side) or {}).get("start_xi") or []
    if not rows:
        return None
    by_name = {_norm_name(r.get("name")): r for r in rows
               if isinstance(r, dict)}
    # Không XI (4/10 trận EPL snapshot) nhưng heat đủ ~11 người/trận:
    # dùng chính heat rows (danh sách cầu thủ nguồn đã chọn).
    names = [p.get("name") for p in xi] or [r.get("name") for r in rows]
    vals = []
    for name in names:
        r = by_name.get(_norm_name(name))
        if not r:
            continue
        minutes = r.get("minutes") or 0
        card_pts = (r.get("yellowCards") or 0) + 2 * (r.get("redCards")
                                                      or 0)
        per90 = card_pts * 90.0 / minutes if minutes else 0.0
        fouls = r.get("foulsPer90") or 0.0
        vals.append(min(1.0, per90 / 0.45 * 0.6 + fouls / 2.5 * 0.4))
    if len(vals) < 6:
        return None
    return round(sum(vals) / len(vals), 3)


# ------------------------------------------------------- League / rest
def league_averages(ctx) -> dict:
    """Trung bình giải từ standings.full thật; thiếu -> {} (engine dùng
    mặc định và ghi notes). home/away tách khi có homeRecord dạng W-D-L
    kèm GF/GA sân — snapshot hiện không có nên chỉ tổng."""
    full = ((ctx.raw_info or {}).get("standings") or {}).get("full") or []
    played = sum(r.get("played") or 0 for r in full)
    gf = sum(r.get("goalsFor") or 0 for r in full)
    if not full or not played:
        return {}
    per_team_match = gf / played  # mỗi trận 2 đội: GF/played = bàn/đội/trận
    return {"home_goals": round(per_team_match * 1.12, 3),
            "away_goals": round(per_team_match * 0.88, 3),
            "source": "standings.full GF/played, tach san nha/khach "
                      "1.12/0.88 (gia dinh ghi ro)",
            "teams": len(full), "played_rows": played}


def rest_days(ctx, side: str):
    team = ctx.teams.get(side) or {}
    dates = [d for d in (_parse_date(m.get("date"))
                         for m in team.get("last_ten") or []) if d]
    kickoff = None
    if ctx.kickoff_ms:
        kickoff = datetime.fromtimestamp(ctx.kickoff_ms / 1000,
                                         tz=timezone.utc)
    if not dates or not kickoff:
        return None
    return round((kickoff - max(dates)).total_seconds() / 86400.0, 1)


def goals_layer_fallback(ctx, side: str) -> dict:
    """Layer bàn thắng khi teamStats.layers vắng (EPL flat last10):
    season từ standings đội, venue từ venueLastFive, recent từ lastTen.
    xG chỉ khi xgLayers/flat avgXg thật có số."""
    team = ctx.teams.get(side) or {}
    out = {}
    st = team.get("standing") or {}
    if st.get("played"):
        out["season"] = {"gf": round(st["goalsFor"] / st["played"], 3),
                         "ga": round(st["goalsAgainst"] / st["played"], 3),
                         "n": st["played"],
                         "source": "standings GF/GA/played"}
    for key, rows in (("venue", team.get("venue_last_five")),
                      ("recent", team.get("last_ten"))):
        rows = [r for r in rows or []
                if r.get("gf") is not None and r.get("ga") is not None]
        if rows:
            out[key] = {"gf": round(sum(r["gf"] for r in rows) / len(rows), 3),
                        "ga": round(sum(r["ga"] for r in rows) / len(rows), 3),
                        "n": len(rows),
                        "source": "venueLastFive" if key == "venue"
                        else "lastTen"}
    stats = team.get("stats")
    flat = getattr(stats, "flat", {}) or {}
    xg = getattr(stats, "xg_layers", None) or {}
    xgf = xga = None
    if isinstance(xg.get("recent5For"), (int, float)):
        xgf, xga = xg.get("recent5For"), xg.get("recent5Against")
    elif flat.get("avgXg") is not None:
        xgf, xga = flat.get("avgXg"), flat.get("avgXgAgainst")
    if xgf is not None and "recent" in out:
        out["recent"]["xgf"] = xgf
        if xga is not None:
            out["recent"]["xga"] = xga
        out["recent"]["xg_source"] = "xgLayers.recent5/flat avgXg that"
    return out


# ---------------------------------------------- Odds history / merge
def apply_odds_history(ctxs, history_path) -> dict:
    """Opening/previous first-observed từ odds-history.jsonl thật.
    Chỉ gắn khi selection+market khớp; trả số line đã gắn."""
    rows = []
    for line in Path(history_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    by_fixture = {}
    for r in rows:
        by_fixture.setdefault(str(r.get("fixtureId") or ""), []).append(r)
    attached = 0
    for ctx in ctxs:
        hist = by_fixture.get(ctx.fixture_id) or \
            by_fixture.get("espn:" + ctx.fixture_id) or []
        if len(hist) < 1:
            continue
        hist = sorted(hist, key=lambda r: r.get("fetchedAt") or "")
        series = {}
        for r in hist:
            for m in ((r.get("odds") or {}).get("markets") or []):
                for v in m.get("values") or []:
                    series.setdefault((m.get("id"), v.get("value")),
                                      []).append(v.get("odd"))
        for market in ctx.markets():
            for ln in market.lines:
                seq = [o for o in series.get((market.id, ln.selection), [])
                       if o]
                if not seq:
                    continue
                if ln.opening_odd is None and seq[0] != ln.odd:
                    ln.opening_odd = float(seq[0])
                    attached += 1
                prev = [o for o in seq if o != ln.odd]
                if ln.previous_odd is None and prev:
                    ln.previous_odd = float(prev[-1])
    return {"fixtures_with_history": sum(1 for c in ctxs
                                         if by_fixture.get(c.fixture_id)
                                         or by_fixture.get(
                                             "espn:" + c.fixture_id)),
            "opening_attached": attached,
            "semantics": "first-observed trong odds-history, khong phai "
                         "gia mo cua nha cai"}


def merge_missing(primary, older) -> list:
    """Lấp referee/weather/injuries/player_heat mất giữa lượt từ
    snapshot cũ hơn cùng trận. Trả danh sách field đã lấp + nguồn."""
    filled = []
    if not (primary.referee or {}).get("stats") and \
            (older.referee or {}).get("stats"):
        primary.referee = dict(older.referee)
        filled.append(f"referee_stats<-snapshot cu {older.fetched_at}")
    if not primary.weather and older.weather:
        primary.weather = older.weather
        filled.append(f"weather<-snapshot cu {older.fetched_at}")
    meta = (primary.raw_info or {}).get("injuriesMeta") or {}
    old_meta = (older.raw_info or {}).get("injuriesMeta") or {}
    if meta.get("available") is not True and \
            old_meta.get("available") is True:
        primary.injuries = older.injuries
        primary.raw_info["injuriesMeta"] = old_meta
        filled.append(f"injuries<-snapshot cu {older.fetched_at}")
    if not primary.player_heat and older.player_heat:
        primary.player_heat = older.player_heat
        filled.append(f"player_heat<-snapshot cu {older.fetched_at}")
    return filled


def enrich_context(ctx) -> dict:
    """Tính mọi derived cho 1 ctx, lưu ctx.derived, cập nhật inventory."""
    h2h = h2h_summary(ctx)
    shock = {}
    for side in ("home", "away"):
        att, dfn, detail = lineup_shock(ctx, side)
        shock[side] = {"attack_missing_quality": att,
                       "defence_missing_quality": dfn, "detail": detail,
                       "xi_card_risk": xi_card_risk(ctx, side),
                       "xi_corner_boost": xi_corner_boost(ctx, side),
                       "rest_days": rest_days(ctx, side)}
    derived = {"h2h": h2h, "lineup_shock": shock,
               "league": league_averages(ctx),
               "goals_layers_fallback": {
                   s: goals_layer_fallback(ctx, s)
                   for s in ("home", "away")}}
    ctx.derived = derived
    used, missing = ctx.inventory.setdefault("used", []), \
        ctx.inventory.setdefault("missing", [])

    def mark(name, ok):
        for lst in (used, missing):
            if name in lst:
                lst.remove(name)
        (used if ok else missing).append(name)

    mark("elo", bool(ctx.elo))
    mark("h2h_goals", h2h["n"] >= 3)
    mark("h2h_cards", h2h["n_cards"] >= 3)
    mark("h2h_corners", h2h["n_corners"] >= 3)
    mark("h2h_fouls", h2h["n_fouls"] >= 3)
    for side in ("home", "away"):
        mark(f"{side}.lineup_shock",
             shock[side]["attack_missing_quality"] is not None)
        mark(f"{side}.xi_card_risk", shock[side]["xi_card_risk"] is not None)
        mark(f"{side}.xi_corner_boost",
             shock[side]["xi_corner_boost"] is not None)
        mark(f"{side}.rest_days", shock[side]["rest_days"] is not None)
    mark("league_averages_standings", bool(derived["league"]))
    lines = [ln for m in ctx.markets() for ln in m.lines]
    mark("odds_opening_first_observed",
         any(ln.opening_odd for ln in lines))
    mark("odds_previous", any(ln.previous_odd for ln in lines))
    mark("alt_line_ladder", any(
        len({round(abs(ln.line), 2) for ln in m.lines
             if ln.line is not None}) > 1 for m in ctx.markets()))
    return derived


def enrich_slate(ctxs) -> dict:
    table = apply_elo(ctxs)
    for ctx in ctxs:
        enrich_context(ctx)
    return {"elo_table": table}
