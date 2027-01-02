"""Dữ kiện suy ra (derived) từ dữ liệu THẬT đã có trong snapshot — lane B
01/01/2027. Mỗi hàm ghi rõ nguồn + mẫu n; thiếu dữ kiện trả None/rỗng,
TUYỆT ĐỐI không bịa số. Đây là lớp bổ sung cho các field snapshot không
cấp trực tiếp:

- Elo: snapshot `elo=null` mọi giải. Có rating_store (team_ratings,
  02/01/2027) -> Elo ĐỘNG bền: seed BXH/phong độ, blend prior tối đa
  10 trận cuối mùa trước khi mùa mới <5 trận, cập nhật FINISHED qua
  DataBooster; nhãn "elo-dong-team-ratings". Không có store (hoặc đội
  chưa seed được) -> fallback cũ tự tính từ lastTen thật (đồ thị
  trận slate + đối thủ, dedupe ngày/cặp, prior 1500, sân nhà 60,
  K=20 hệ số chênh bàn), nhãn "elo-tu-tinh-last10", đội <5 trận ->
  None (fail-closed). Cả hai đều KHÔNG phải Elo chính thức.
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
- Lọc đa giải (Sếp 19:27 02/01/2027, src/competitions.py): mẫu
  Elo/prior/form/venue/recent/xG chỉ Domestic League + UCL/UEL/UECL
  (entry leagueSlug Carabao/FA/Copa/giao hữu bị loại khỏi mẫu, không
  đè giải chính); trận cúp dự đoán bằng Elo giải chính. Ngược lại
  rest_days đếm MỌI giải, nghỉ <=3 ngày gắn fatigue_factor giảm nhẹ
  cho goals engine. xG teamStats chỉ dùng khi seasonCoverage xác
  nhận scope giải đủ điều kiện, hoặc trận sắp đá thuộc giải đủ điều
  kiện (scope mặc định theo giải đó); trận cúp mà coverage không
  xác nhận scope giải chính thì bỏ xG fail-closed.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

try:
    from ..competitions import (classify_competition, entry_eligible,
                                filter_eligible_entries)
    from ..team_ratings import (ELO_HOME_ADV, ELO_K, ELO_PRIOR,
                                PRIOR_LAST_N, PRIOR_MIN_N, elo_delta,
                                norm_key as _rating_key,
                                parse_season_label, season_start_year)
except ImportError:  # import thẳng module (không qua package src)
    from competitions import (classify_competition,  # type: ignore
                              entry_eligible,
                              filter_eligible_entries)
    from team_ratings import (ELO_HOME_ADV, ELO_K, ELO_PRIOR,  # type: ignore
                              PRIOR_LAST_N, PRIOR_MIN_N, elo_delta,
                              norm_key as _rating_key,
                              parse_season_label, season_start_year)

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
def elo_from_last_ten(ctxs, before: str = None,
                      min_matches: int = ELO_MIN_MATCHES) -> dict:
    """Elo tự tính từ lastTen của mọi ctx trong slate. Trả
    {team_name: {"elo": float, "n": int}} chỉ đội đủ mẫu.
    ``before`` (ISO date): chỉ trận đá trước mốc này — dùng tính
    prior cuối mùa trước từ phần lastTen thuộc mùa cũ."""
    matches = {}
    for ctx in ctxs:
        for side in ("home", "away"):
            team = ctx.teams.get(side) or {}
            name = ctx.home if side == "home" else ctx.away
            for m in team.get("last_ten") or []:
                # Lọc đa giải: Carabao/FA/Copa/giao hữu trong lastTen
                # không vào đồ thị Elo/prior.
                if not entry_eligible(m, ctx.league, ctx.league_name):
                    continue
                opp, gf, ga = m.get("opponent"), m.get("gf"), m.get("ga")
                if not opp or gf is None or ga is None:
                    continue
                home_team = name if m.get("homeAway") == "home" else opp
                away_team = opp if m.get("homeAway") == "home" else name
                hg = gf if m.get("homeAway") == "home" else ga
                ag = ga if m.get("homeAway") == "home" else gf
                date = str(m.get("date") or "")
                if before and (not date or date >= before):
                    continue
                key = (date, home_team, away_team)
                matches[key] = (date, home_team, away_team,
                                float(hg), float(ag))
    ratings, counts = {}, {}
    for date, home, away, hg, ag in sorted(matches.values()):
        rh = ratings.get(home, ELO_PRIOR)
        ra = ratings.get(away, ELO_PRIOR)
        delta = elo_delta(rh, ra, hg, ag)
        ratings[home], ratings[away] = rh + delta, ra - delta
        counts[home] = counts.get(home, 0) + 1
        counts[away] = counts.get(away, 0) + 1
    return {t: {"elo": round(r, 1), "n": counts[t]}
            for t, r in ratings.items() if counts[t] >= min_matches}


def _prior_last10(ctxs, season) -> dict:
    """Prior từ tối đa 10 trận cuối mùa trước trong lastTen của slate.

    Chỉ khi nhận diện được nhãn mùa (standings group '2026-27 ...'):
    trận lastTen đá trước 01/07 năm bắt đầu mùa thuộc mùa trước.
    Đồ thị Elo chạy riêng trên các trận đó (đối thủ cũng từ 1500),
    đội cần >=PRIOR_MIN_N trận mùa trước mới có prior; n ghi thật
    (lastTen trộn mùa mới nên n có thể <10 khi mùa mới đã đá vài
    trận). Không nhãn mùa -> {} (không đoán mốc mùa).
    """
    year = season_start_year(season)
    if not year:
        return {}
    table = elo_from_last_ten(ctxs, before="%d-07-01" % year,
                              min_matches=PRIOR_MIN_N)
    prev = "%d-%02d" % (year - 1, year % 100)
    return {name: {"elo": v["elo"], "n": min(v["n"], PRIOR_LAST_N),
                   "season": prev,
                   "source": "last10-mua-truoc (do thi slate)"}
            for name, v in table.items()}


def _seed_slate_ratings(ctxs, store) -> dict:
    """Seed/rollover rating cho mọi giải trong slate từ BXH+phong độ.

    standings.full của ctx đầu tiên mỗi giải seed toàn bảng; form/
    lastTen/prior chỉ hai đội trong từng trận. as_of = kickoff trận
    sớm nhất của giải (kết quả trước mốc đó đã nằm trong BXH seed,
    DataBooster không áp delta trùng). Trả {(league, team): rating}.
    """
    by_league = {}
    for ctx in ctxs:
        by_league.setdefault(ctx.league, []).append(ctx)
    out = {}
    for league, group in by_league.items():
        if not classify_competition(
                league, group[0].league_name)["elo_xg_eligible"]:
            # Trận cúp/giao hữu: không seed bucket riêng; apply_elo
            # mượn rating giải chính qua get_for_match.
            continue
        season = None
        full = []
        for ctx in group:
            standings = (ctx.raw_info or {}).get("standings") or {}
            if standings.get("full") and not full:
                full = standings["full"]
            for side in ("home", "away"):
                standing = (ctx.teams.get(side) or {}).get("standing")
                if standing and not season:
                    season = parse_season_label(
                        standing.get("group"))
            if full and season:
                break
        if not season and full:
            season = parse_season_label(full[0].get("group"))
        form_by, last10_by = {}, {}
        for ctx in group:
            for side, name in (("home", ctx.home), ("away", ctx.away)):
                team = ctx.teams.get(side) or {}
                if team.get("form"):
                    form_by[name] = team["form"]
                if team.get("last_ten"):
                    # Phong độ seed chỉ từ trận Domestic+UEFA.
                    last10_by[name] = filter_eligible_entries(
                        team["last_ten"], league,
                        group[0].league_name)
        kickoffs = [c.kickoff_iso for c in group if c.kickoff_iso]
        as_of = min(kickoffs) if kickoffs else None
        prior_by = _prior_last10(group, season)
        seeded = store.seed_league(
            league, full, form_by_team=form_by,
            last_ten_by_team=last10_by, season=season, as_of=as_of,
            prior_by_team=prior_by)
        for key, rating in seeded.items():
            out[(_rating_key(league), key)] = rating
        # Đội trong trận không nằm trong standings.full (cúp/giao hữu/
        # bảng thiếu): seed riêng từ standing/form của chính trận.
        for ctx in group:
            for side, name in (("home", ctx.home), ("away", ctx.away)):
                key = (_rating_key(league), _rating_key(name))
                if key in out:
                    continue
                team = ctx.teams.get(side) or {}
                rating = store.ensure_team(
                    league, name, standing=team.get("standing"),
                    form=team.get("form"),
                    last_ten=filter_eligible_entries(
                        team.get("last_ten"), league,
                        ctx.league_name),
                    season=season,
                    as_of=ctx.kickoff_iso,
                    prior=prior_by.get(name))
                if rating:
                    out[key] = rating
    return out


def apply_elo(ctxs, rating_store=None) -> dict:
    """Gắn ctx.elo khi snapshot null mà tính được; giữ nguyên Elo nguồn
    thật nếu backend sau này cấp. Trả bảng Elo đã dùng (để báo cáo).

    rating_store có mặt -> Elo động team_ratings (seed BXH/phong độ +
    prior mùa trước khi played<5 + delta FINISHED đã áp); trận nào
    store thiếu một đội thì fallback elo-tu-tinh-last10 cho trận đó.
    """
    dynamic = {}
    if rating_store is not None:
        dynamic = _seed_slate_ratings(ctxs, rating_store)
    table = elo_from_last_ten(ctxs)
    used = {}
    for ctx in ctxs:
        if ctx.elo:
            continue
        h = dynamic.get((_rating_key(ctx.league),
                         _rating_key(ctx.home)))
        a = dynamic.get((_rating_key(ctx.league),
                         _rating_key(ctx.away)))
        if rating_store is not None and (not h or not a):
            # Trận cúp/giao hữu (hoặc đội chưa seed ở giải này): mượn
            # rating giải chính, không tạo bucket cúp.
            h = h or rating_store.get_for_match(
                ctx.league, ctx.home, ctx.league_name)
            a = a or rating_store.get_for_match(
                ctx.league, ctx.away, ctx.league_name)
        if h and a:
            ctx.elo = {
                "home": h["elo"], "away": a["elo"],
                "source": "elo-dong-team-ratings",
                "n_home": h["matches"], "n_away": a["matches"],
                "season_played_home": h.get("season_played"),
                "season_played_away": a.get("season_played"),
                "prior_weight_home": h.get("prior_weight"),
                "prior_weight_away": a.get("prior_weight"),
                "seed_source_home": h.get("seed_source"),
                "seed_source_away": a.get("seed_source"),
                "note": "Elo dong team_ratings: seed BXH/phong do, "
                        "prior 10 tran cuoi mua truoc khi mua moi "
                        "<5 tran, cap nhat FINISHED qua DataBooster "
                        "K=20 san nha +60; khong phai Elo chinh thuc"}
            used[ctx.home] = {"elo": h["elo"], "n": h["matches"],
                              "source": "elo-dong-team-ratings"}
            used[ctx.away] = {"elo": a["elo"], "n": a["matches"],
                              "source": "elo-dong-team-ratings"}
            continue
        h, a = table.get(ctx.home), table.get(ctx.away)
        if h and a:
            ctx.elo = {"home": h["elo"], "away": a["elo"],
                       "source": "elo-tu-tinh-last10",
                       "n_home": h["n"], "n_away": a["n"],
                       "note": "Elo tu tinh tu ket qua last10 that, "
                               "prior 1500 K=20 san nha +60; khong phai "
                               "Elo chinh thuc"}
            used[ctx.home] = dict(h, source="elo-tu-tinh-last10")
            used[ctx.away] = dict(a, source="elo-tu-tinh-last10")
    return used or table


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


def fatigue_factor(rest):
    """Hệ số thể lực giảm nhẹ khi nghỉ ngắn: >=4 ngày 1.0, 3 ngày
    0.98, 2 ngày 0.965, <=1 ngày 0.95. None (thiếu dữ kiện) -> 1.0
    trung tính, không phạt oan."""
    if rest is None:
        return 1.0
    if rest <= 1:
        return 0.95
    if rest <= 2:
        return 0.965
    if rest <= 3:
        return 0.98
    return 1.0


def rest_detail(ctx, side: str) -> dict:
    """Nghỉ ngơi đếm MỌI giải (kể cả Carabao/FA/giao hữu — mệt
    không phân biệt giải, ngược lọc Elo/xG). Trận gần nhất trong
    lastTen bất kể leagueSlug; <=3 ngày gắn congested + fatigue."""
    team = ctx.teams.get(side) or {}
    dated = [(_parse_date(m.get("date")), m)
             for m in team.get("last_ten") or []]
    dated = [(d, m) for d, m in dated if d]
    kickoff = None
    if ctx.kickoff_ms:
        kickoff = datetime.fromtimestamp(ctx.kickoff_ms / 1000,
                                         tz=timezone.utc)
    elif ctx.kickoff_iso:
        kickoff = _parse_date(ctx.kickoff_iso)
    if not dated or not kickoff:
        return {"rest_days": None, "fatigue_factor": 1.0,
                "congested": False, "last_match_date": None,
                "last_match_league": None,
                "source": "lastTen moi giai (thieu ngay/kickoff)"}
    last_date, last = max(dated, key=lambda x: x[0])
    if last_date.tzinfo is None:
        last_date = last_date.replace(tzinfo=timezone.utc)
    if kickoff.tzinfo is None:
        kickoff = kickoff.replace(tzinfo=timezone.utc)
    rest = round((kickoff - last_date).total_seconds() / 86400.0, 1)
    return {"rest_days": rest,
            "fatigue_factor": fatigue_factor(rest),
            "congested": rest <= 3,
            "last_match_date": last.get("date"),
            "last_match_league": last.get("leagueSlug")
            or last.get("leagueName") or last.get("league"),
            "source": "lastTen moi giai ke ca cup/giao huu"}


def rest_days(ctx, side: str):
    return rest_detail(ctx, side)["rest_days"]


# ------------------------------------------------------------ xG/xGA
def _fnum(v):
    if isinstance(v, bool) or v is None:
        return None
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _xg_avg(v):
    """xG layer thật: số, hoặc {n,sum,avg} (shape sports.js xgLayers
    recent5For/recent5Against/season.for|against), hoặc {avg}."""
    if isinstance(v, dict):
        avg = _fnum(v.get("avg"))
        if avg is not None:
            return avg
        total, n = _fnum(v.get("sum")), _fnum(v.get("n"))
        return total / n if total is not None and n else None
    return _fnum(v)


def estimate_xg(shots_on_target, big_chances=None):
    """xG ƯỚC TÍNH (estimated, không phải xG thật) từ sút trúng đích
    + cơ hội lớn trung bình/trận. Hệ số heuristic hiệu chuẩn theo
    mức điển hình SOT~4.5, BC~1.8 -> xG~1.31: có BC dùng
    0.22*SOT + 0.18*BC (BC đã nằm một phần trong SOT nên không cộng
    đủ 0.38/BC tránh đếm trùng); chỉ SOT dùng 0.30*SOT. Thiếu SOT
    -> None (BC một mình không đủ căn cứ, fail-closed)."""
    sot, bc = _fnum(shots_on_target), _fnum(big_chances)
    if sot is None or sot < 0:
        return None
    est = 0.22 * sot + 0.18 * bc if bc is not None and bc >= 0 \
        else 0.30 * sot
    return round(min(4.5, max(0.0, est)), 3)


_SOT_FOR = ("avgOnTarget", "avgShotsOnTarget", "avgOnTargetFor")
_SOT_AGAINST = ("avgOnTargetAgainst", "avgShotsOnTargetAgainst")
_BC_FOR = ("avgBigChances", "avgBigChance", "avgBigChancesCreated")
_BC_AGAINST = ("avgBigChancesAgainst", "avgBigChanceAgainst",
               "avgBigChancesConceded")


def _first_num(src, keys):
    for k in keys:
        v = _fnum((src or {}).get(k))
        if v is not None:
            return v
    return None


def xg_from_team_stats(flat, xg_layers=None) -> dict:
    """Map xG/xGA cho 1 đội từ teamStats thật, ưu tiên số thật:
    xgLayers.season{for,against} > recent5For/Against > flat
    avgXg/avgXgAgainst (mẫu recent5 của backend). Phía nào thiếu số
    thật mới estimated từ avgOnTarget(+avgBigChances) phía đó và
    gắn cờ *_estimated + source ghi rõ estimated. Không có gì ->
    xgf/xga None. Trả kèm layer đích (season/recent) + n mẫu."""
    flat = flat if isinstance(flat, dict) else {}
    layers = xg_layers if isinstance(xg_layers, dict) else {}
    season = layers.get("season") if isinstance(
        layers.get("season"), dict) else {}
    real = {
        "xgf": (_xg_avg(season.get("for")), "season",
                "xgLayers.season.for that"),
        "xga": (_xg_avg(season.get("against")), "season",
                "xgLayers.season.against that"),
    }
    for key, layer_key, flat_key in (
            ("xgf", "recent5For", "avgXg"),
            ("xga", "recent5Against", "avgXgAgainst")):
        if real[key][0] is None:
            v = _xg_avg(layers.get(layer_key))
            if v is not None:
                real[key] = (v, "recent", f"xgLayers.{layer_key} that")
            elif _fnum(flat.get(flat_key)) is not None:
                real[key] = (_fnum(flat.get(flat_key)), "recent",
                             f"flat {flat_key} that (mau recent5)")
    out = {"xgf": None, "xga": None, "xgf_estimated": False,
           "xga_estimated": False, "estimated": False,
           "layer": "recent", "source": None, "n": None}
    sources = []
    for key, sot_keys, bc_keys in (
            ("xgf", _SOT_FOR, _BC_FOR),
            ("xga", _SOT_AGAINST, _BC_AGAINST)):
        value, layer, source = real[key]
        if value is not None:
            out[key] = round(value, 3)
            if layer == "season":
                out["layer"] = "season"
            sources.append(source)
            continue
        sot = _first_num(flat, sot_keys)
        bc = _first_num(flat, bc_keys)
        est = estimate_xg(sot, bc)
        if est is not None:
            out[key] = est
            out[key + "_estimated"] = True
            out["estimated"] = True
            sources.append(
                f"estimated {key} tu {sot_keys[0]}={sot}"
                + (f"+big_chances={bc}" if bc is not None else "")
                + " (khong phai xG that)")
    if sources:
        out["source"] = "; ".join(sources)
    n = _fnum(flat.get("xgMatches")) or _fnum(flat.get("matches"))
    out["n"] = int(n) if n else None
    return out


def xg_from_enriched_statistics(statistics) -> dict:
    """xG 1 trận từ enriched FotMob/365 đã chuẩn hoá
    [{name,home,away}] (triSourceEnriched: Expected goals/xG,
    Shots on target, Big chances). Có xG thật thì dùng thật; thiếu
    mới estimated từ shots_on_target+big_chances từng phía, gắn cờ.
    Shape khác/rỗng -> {} fail-closed."""
    if not isinstance(statistics, list):
        return {}
    vals = {}
    for row in statistics:
        if not isinstance(row, dict):
            continue
        name = re.sub(r"[^a-z0-9]", "", str(row.get("name") or "").lower())
        key = {"xg": "xg", "expectedgoals": "xg",
               "shotsontarget": "sot", "ontarget": "sot",
               "bigchances": "bc", "bigchance": "bc",
               "bigchancescreated": "bc"}.get(name)
        if key and key not in vals:
            vals[key] = (_fnum(row.get("home")), _fnum(row.get("away")))
    out = {}
    for i, side in enumerate(("home", "away")):
        real = (vals.get("xg") or (None, None))[i]
        if real is not None:
            out[side + "_xg"] = round(real, 3)
            out[side + "_xg_estimated"] = False
            continue
        est = estimate_xg((vals.get("sot") or (None, None))[i],
                          (vals.get("bc") or (None, None))[i])
        if est is not None:
            out[side + "_xg"] = est
            out[side + "_xg_estimated"] = True
    if out:
        out["estimated"] = any(out.get(s + "_xg_estimated")
                               for s in ("home", "away"))
        out["source"] = ("enriched statistics xG that" if not out["estimated"]
                         else "estimated tu enriched shots_on_target"
                              "+big_chances (khong phai xG that)")
    return out


def goals_layer_fallback(ctx, side: str) -> dict:
    """Layer bàn thắng khi teamStats.layers vắng (EPL flat last10):
    season từ standings đội, venue từ venueLastFive, recent từ lastTen.
    xG/xGA map qua xg_from_team_stats (thật trước, estimated ghi rõ)."""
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
        # Lọc đa giải: mẫu venue/recent chỉ Domestic+UEFA, trận cúp
        # đội hình xoay tua không đè phong độ giải chính.
        rows = [r for r in filter_eligible_entries(
                    rows, ctx.league, ctx.league_name)
                if r.get("gf") is not None and r.get("ga") is not None]
        if rows:
            out[key] = {"gf": round(sum(r["gf"] for r in rows) / len(rows), 3),
                        "ga": round(sum(r["ga"] for r in rows) / len(rows), 3),
                        "n": len(rows),
                        "source": ("venueLastFive" if key == "venue"
                                   else "lastTen")
                        + " loc Domestic+UCL/UEL/UECL"}
    stats = team.get("stats")
    flat = getattr(stats, "flat", {}) or {}
    meta = xg_from_team_stats(flat, getattr(stats, "xg_layers", None))
    # Lọc đa giải cho xG: seasonCoverage xác nhận scope mẫu. Coverage
    # thuộc giải không đủ điều kiện -> bỏ xG. Trận cúp mà coverage
    # không xác nhận scope giải chính/UEFA -> bỏ xG fail-closed
    # (không rõ mẫu có lẫn cúp đội hình B không).
    coverage = getattr(stats, "season_coverage", None) or {}
    cov_league = coverage.get("league") if isinstance(
        coverage, dict) else None
    ctx_comp = classify_competition(ctx.league, ctx.league_name)
    if cov_league and not classify_competition(
            cov_league)["elo_xg_eligible"]:
        meta = dict(meta, xgf=None, xga=None, estimated=False,
                    xgf_estimated=False, xga_estimated=False,
                    source="xG bi loc: seasonCoverage scope %s ngoai "
                           "Domestic+UCL/UEL/UECL" % cov_league)
    elif ctx_comp["kind"] in ("domestic_cup", "friendly", "other") \
            and not cov_league:
        meta = dict(meta, xgf=None, xga=None, estimated=False,
                    xgf_estimated=False, xga_estimated=False,
                    source="xG bi loc: tran %s, seasonCoverage khong "
                           "xac nhan scope Domestic+UEFA"
                           % ctx_comp["kind"])
    out["_xg"] = meta
    if meta["xgf"] is not None or meta["xga"] is not None:
        target = out.setdefault(meta["layer"], {"n": meta["n"]})
        for key in ("xgf", "xga"):
            if meta[key] is not None:
                target[key] = meta[key]
        target["xg_source"] = meta["source"]
        target["xg_estimated"] = meta["estimated"]
        target["xgf_estimated"] = meta["xgf_estimated"]
        target["xga_estimated"] = meta["xga_estimated"]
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
        rest = rest_detail(ctx, side)
        shock[side] = {"attack_missing_quality": att,
                       "defence_missing_quality": dfn, "detail": detail,
                       "xi_card_risk": xi_card_risk(ctx, side),
                       "xi_corner_boost": xi_corner_boost(ctx, side),
                       "rest_days": rest["rest_days"],
                       "fatigue_factor": rest["fatigue_factor"],
                       "rest_detail": rest}
    derived = {"h2h": h2h, "lineup_shock": shock,
               "competition": classify_competition(
                   ctx.league, ctx.league_name),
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
    for side in ("home", "away"):
        meta = (derived["goals_layers_fallback"].get(side) or {}).get(
            "_xg") or {}
        real = (meta.get("xgf") is not None
                and not meta.get("xgf_estimated")) or (
                meta.get("xga") is not None
                and not meta.get("xga_estimated"))
        # estimated KHONG tinh la xg_layers that (has_xg_10/Conf).
        mark(f"{side}.xg_layers", bool(real))
        mark(f"{side}.xg_estimated", bool(meta.get("estimated")))
    mark("league_averages_standings", bool(derived["league"]))
    lines = [ln for m in ctx.markets() for ln in m.lines]
    mark("odds_opening_first_observed",
         any(ln.opening_odd for ln in lines))
    mark("odds_previous", any(ln.previous_odd for ln in lines))
    mark("alt_line_ladder", any(
        len({round(abs(ln.line), 2) for ln in m.lines
             if ln.line is not None}) > 1 for m in ctx.markets()))
    return derived


def enrich_slate(ctxs, rating_store=None) -> dict:
    table = apply_elo(ctxs, rating_store=rating_store)
    for ctx in ctxs:
        enrich_context(ctx)
    return {"elo_table": table}
