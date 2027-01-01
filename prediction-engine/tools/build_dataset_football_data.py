"""Build match-level training dataset from football-data.co.uk CSVs.

Source / licence (checked 2027-01-01, https://football-data.co.uk/contact.php):
free CSVs are intended for private individuals for personal betting and/or
academic research ONLY, via manual download or at most light automated
download (twice per week maximum), including building your own private,
non-commercial tools. NOT for commercial use or heavy AI data-training
scraping. This script therefore downloads a small fixed set of files once
(6 leagues x 6 seasons), caches them under data/raw/, and never
redistributes them. Models trained on this data must not be used
commercially (e.g. monetised Museflix) without a licensed data source.

Each output row is one match with PRE-MATCH ctx for the three engines
(rolling season / venue / recent-10 layers built only from earlier
matches in the same league-season, expanding league averages, expanding
referee averages, prior H2H) plus real targets:
  goals   = FTHG / FTAG
  corners = HC / AC
  cards   = card points HY + 2*HR / AY + 2*AR  (matches production
            cardPoints scale: yellow=1, red=2; note English/Scottish HY
            excludes the first yellow of a second-yellow red)
Odds columns are deliberately NOT used as features.

Rows require >=5 prior season matches for both teams and complete
goals/corners/cards/fouls/shots targets.

Usage:
    python3 tools/build_dataset_football_data.py [--no-download]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW_DIR = os.path.join(ROOT, "data", "raw", "football-data")
OUT_PATH = os.path.join(ROOT, "data", "match_history.jsonl")
MANIFEST_PATH = os.path.join(ROOT, "data", "manifest.json")

LEAGUES = {  # football-data division codes
    "E0": "Premier League (England)",
    "E1": "Championship (England)",
    "D1": "Bundesliga (Germany)",
    "I1": "Serie A (Italy)",
    "SP1": "La Liga (Spain)",
    "F1": "Ligue 1 (France)",
}
SEASONS = ["2021", "2122", "2223", "2324", "2425", "2526"]  # 2020/21..2025/26
MIN_SEASON_N = 5
USER_AGENT = "museflix-private-research/1.0 (light one-off download, cached)"


def download(season: str, div: str, allow: bool) -> tuple[str, dict]:
    path = os.path.join(RAW_DIR, f"{season}_{div}.csv")
    url = f"https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
    if not os.path.isfile(path):
        if not allow:
            raise SystemExit(f"Missing cached file {path} and --no-download set")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        with open(path, "wb") as fh:
            fh.write(data)
        time.sleep(0.4)  # polite, light download
    with open(path, "rb") as fh:
        data = fh.read()
    return path, {
        "url": url,
        "file": os.path.relpath(path, ROOT),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _f(row: dict, key: str):
    v = row.get(key)
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def parse_date(s: str) -> str:
    s = s.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError(f"Bad date {s!r}")


def load_matches(allow_download: bool):
    matches, files = [], []
    for season in SEASONS:
        for div, league_name in LEAGUES.items():
            path, meta = download(season, div, allow_download)
            with open(path, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
            kept = 0
            for row in rows:
                home, away = (row.get("HomeTeam") or "").strip(), \
                    (row.get("AwayTeam") or "").strip()
                if not home or not away or not row.get("Date"):
                    continue
                vals = {k: _f(row, k) for k in (
                    "FTHG", "FTAG", "HC", "AC", "HY", "AY", "HR", "AR",
                    "HF", "AF", "HS", "AS", "HST", "AST")}
                if any(v is None for v in vals.values()):
                    continue
                matches.append({
                    "date": parse_date(row["Date"]),
                    "season": season, "div": div, "league": league_name,
                    "home_team": home, "away_team": away,
                    "referee": (row.get("Referee") or "").strip() or None,
                    **vals,
                    "home_card_points": vals["HY"] + 2 * vals["HR"],
                    "away_card_points": vals["AY"] + 2 * vals["AR"],
                })
                kept += 1
            meta.update({"season": season, "div": div,
                         "rows_in_file": len(rows), "rows_complete": kept})
            files.append(meta)
    matches.sort(key=lambda m: (m["date"], m["div"],
                                m["home_team"], m["away_team"]))
    return matches, files


def _avg(records, key):
    return round(sum(r[key] for r in records) / len(records), 4) \
        if records else None


def _layer(records, mapping):
    """mapping: ctx key -> record key. Returns layer dict with n."""
    if not records:
        return {"n": 0}
    out = {"n": len(records)}
    for dst, src in mapping.items():
        out[dst] = _avg(records, src)
    return out


def build_rows(matches):
    # Per (div, season, team): chronological record list from team POV.
    team_hist = defaultdict(list)
    # Expanding league-season totals (prior matches only).
    league_tot = defaultdict(lambda: defaultdict(float))
    league_n = defaultdict(int)
    # Referee expanding prior (per div+name, across seasons).
    ref_hist = defaultdict(list)
    # H2H prior meetings per div + frozenset pair: list of dicts by team.
    h2h_hist = defaultdict(list)
    rows, skipped_early = [], 0

    for m in matches:
        div, season = m["div"], m["season"]
        home, away = m["home_team"], m["away_team"]
        h_hist = team_hist[(div, season, home)]
        a_hist = team_hist[(div, season, away)]
        ln = league_n[(div, season)]
        lt = league_tot[(div, season)]

        if len(h_hist) >= MIN_SEASON_N and len(a_hist) >= MIN_SEASON_N \
                and ln >= 20:
            def team_layers(hist, is_home):
                venue = [r for r in hist if r["is_home"] == is_home]
                recent = hist[-10:]
                goals = {k: _layer(v, {"gf": "gf", "ga": "ga"})
                         for k, v in (("season", hist), ("venue", venue),
                                      ("recent", recent))}
                corners = {k: _layer(v, {"cf": "cf", "ca": "ca"})
                           for k, v in (("season", hist), ("venue", venue),
                                        ("recent", recent))}
                cards = {k: _layer(v, {"cf": "card_for", "ca": "card_against",
                                       "ff": "fouls_for", "fa": "fouls_against"})
                         for k, v in (("season", hist), ("venue", venue),
                                      ("recent", recent))}
                shots_for = _avg(hist, "shots_for")
                shots_against = _avg(hist, "shots_against")
                return goals, corners, cards, shots_for, shots_against

            hg, hc, hk, h_shots, h_shots_ag = team_layers(h_hist, True)
            ag, ac, ak, a_shots, a_shots_ag = team_layers(a_hist, False)

            lg = {k: round(lt[k] / ln, 4) for k in (
                "home_goals", "away_goals", "home_corners", "away_corners",
                "home_cards", "away_cards", "fouls_per_team")}

            ref_ctx = None
            if m["referee"]:
                rh = ref_hist[(div, m["referee"])]
                if rh:
                    ref_ctx = {
                        "avg_cards": _avg(rh, "card_points_total"),
                        "avg_fouls": _avg(rh, "fouls_total"),
                        "n": len(rh),
                    }

            pair_key = (div, frozenset((home, away)))
            prior = h2h_hist[pair_key]
            h2h_goals = h2h_corners = h2h_cards = None
            if prior:
                h2h_goals = {
                    "home_gf": _avg([p[home] for p in prior], "gf"),
                    "away_gf": _avg([p[away] for p in prior], "gf"),
                    "n": len(prior)}
                h2h_corners = {
                    "home_cf": _avg([p[home] for p in prior], "cf"),
                    "away_cf": _avg([p[away] for p in prior], "cf"),
                    "n": len(prior)}
                h2h_cards = {
                    "home_cf": _avg([p[home] for p in prior], "card_for"),
                    "away_cf": _avg([p[away] for p in prior], "card_for"),
                    "n": len(prior)}

            goals_ctx = {
                "phase": "EARLY",
                "league": {"home_goals": lg["home_goals"],
                           "away_goals": lg["away_goals"]},
                "home": {**hg, "shots_for": h_shots,
                         "shots_against": h_shots_ag},
                "away": {**ag, "shots_for": a_shots,
                         "shots_against": a_shots_ag},
            }
            corners_ctx = {
                "phase": "EARLY",
                "league": {"home_corners": lg["home_corners"],
                           "away_corners": lg["away_corners"]},
                "home": {**hc, "shots_for": h_shots},
                "away": {**ac, "shots_for": a_shots},
            }
            cards_ctx = {
                "phase": "EARLY",
                "league": {"home_cards": lg["home_cards"],
                           "away_cards": lg["away_cards"],
                           "fouls": lg["fouls_per_team"]},
                "home": dict(hk), "away": dict(ak),
            }
            if ref_ctx:
                cards_ctx["referee"] = ref_ctx
            if h2h_goals:
                goals_ctx["h2h"] = h2h_goals
                corners_ctx["h2h"] = h2h_corners
                cards_ctx["h2h"] = h2h_cards

            rows.append({
                "date": m["date"], "season": season, "div": div,
                "league": m["league"], "home_team": home, "away_team": away,
                "referee": m["referee"],
                "goals_ctx": goals_ctx, "corners_ctx": corners_ctx,
                # "ctx" alias = cards ctx, compatible with train_cards_lgb.py
                "ctx": cards_ctx,
                "home_goals": m["FTHG"], "away_goals": m["FTAG"],
                "home_corners": m["HC"], "away_corners": m["AC"],
                "home_cards": m["home_card_points"],
                "away_cards": m["away_card_points"],
                "home_yellow": m["HY"], "away_yellow": m["AY"],
                "home_red": m["HR"], "away_red": m["AR"],
            })
        else:
            skipped_early += 1

        # --- update state AFTER building ctx (no leakage) ---
        def rec(is_home, gf, ga, cf, ca, card_for, card_against,
                fouls_for, fouls_against, shots_for, shots_against):
            return {"is_home": is_home, "gf": gf, "ga": ga, "cf": cf,
                    "ca": ca, "card_for": card_for,
                    "card_against": card_against, "fouls_for": fouls_for,
                    "fouls_against": fouls_against, "shots_for": shots_for,
                    "shots_against": shots_against}

        h_rec = rec(True, m["FTHG"], m["FTAG"], m["HC"], m["AC"],
                    m["home_card_points"], m["away_card_points"],
                    m["HF"], m["AF"], m["HS"], m["AS"])
        a_rec = rec(False, m["FTAG"], m["FTHG"], m["AC"], m["HC"],
                    m["away_card_points"], m["home_card_points"],
                    m["AF"], m["HF"], m["AS"], m["HS"])
        h_hist.append(h_rec)
        a_hist.append(a_rec)
        lt["home_goals"] += m["FTHG"]; lt["away_goals"] += m["FTAG"]
        lt["home_corners"] += m["HC"]; lt["away_corners"] += m["AC"]
        lt["home_cards"] += m["home_card_points"]
        lt["away_cards"] += m["away_card_points"]
        lt["fouls_per_team"] += (m["HF"] + m["AF"]) / 2.0
        league_n[(div, season)] += 1
        if m["referee"]:
            ref_hist[(div, m["referee"])].append({
                "card_points_total": m["home_card_points"]
                + m["away_card_points"],
                "fouls_total": m["HF"] + m["AF"]})
        h2h_hist[(div, frozenset((home, away)))].append(
            {home: h_rec, away: a_rec})

    return rows, skipped_early


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-download", action="store_true",
                    help="Only use cached CSVs under data/raw/")
    args = ap.parse_args()
    os.makedirs(RAW_DIR, exist_ok=True)
    matches, files = load_matches(allow_download=not args.no_download)
    rows, skipped = build_rows(matches)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_season, by_div = defaultdict(int), defaultdict(int)
    for r in rows:
        by_season[r["season"]] += 1
        by_div[r["div"]] += 1
    manifest = {
        "source": "football-data.co.uk free CSVs (mmz4281)",
        "source_url": "https://www.football-data.co.uk/",
        "licence_note": (
            "Private individuals, personal betting / academic research "
            "only; manual or light automated download (max twice/week); "
            "private non-commercial tools allowed. NOT commercial use, "
            "NOT heavy AI data-training scraping. Checked 2027-01-01 at "
            "https://football-data.co.uk/contact.php (Fair data usage "
            "policy). Do not redistribute raw CSVs; do not use models "
            "trained on this data commercially without a licensed source."),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "leagues": LEAGUES, "seasons": SEASONS,
        "matches_complete_in_source": len(matches),
        "rows_in_dataset": len(rows),
        "rows_skipped_early_season_or_incomplete_league_avg": skipped,
        "min_prior_season_matches_both_teams": MIN_SEASON_N,
        "rows_by_season": dict(sorted(by_season.items())),
        "rows_by_div": dict(sorted(by_div.items())),
        "date_range": [rows[0]["date"], rows[-1]["date"]] if rows else None,
        "targets": {
            "goals": "FTHG/FTAG", "corners": "HC/AC",
            "cards": "card points HY+2*HR / AY+2*AR"},
        "features": ("Pre-match rolling season/venue/recent-10 layers from "
                     "prior matches only; expanding league averages; "
                     "expanding referee averages; prior H2H. Odds columns "
                     "not used as features."),
        "files": files,
        "output": os.path.relpath(OUT_PATH, ROOT),
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"Source matches complete: {len(matches)}")
    print(f"Dataset rows: {len(rows)} (skipped early: {skipped})")
    print(f"By season: {dict(sorted(by_season.items()))}")
    print(f"By div: {dict(sorted(by_div.items()))}")
    print(f"Date range: {manifest['date_range']}")
    print(f"Wrote {OUT_PATH} and {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
