#!/usr/bin/env python3
"""Bo sung TOAN BO mon/giai vao active_matches.json (lane1, 31/12/2026).

Van de: fetch_railway_matches.py khong loc giai/mon, nhung backend Railway
/api/sports/fixtures chi phu ESPN soccer leagues + NBA/NFL/NHL/MLB nen
active_matches.json chi co 4 mon, bong ro toan NBA (219 tran, 39 NBA).
CBA/VTB/KBL/NBL/EuroLeague va tennis/bong chuyen/bong nem/rugby khong bao
gio vao active -> enricher khong quet, consumer khong tim thay file enriched.

Module nay (chay SAU fetch_railway_matches.py, truoc tri_source_enricher.py):
  1. Lay base tu Railway active-matches (retry 3); loi thi dung file cu.
  2. Hut 365Scores (nguon Sếp da dung trong tri-source, khong SofaScore/
     FotMob o day):
     - games/current theo tung mon sports=1..9 (bong da, bong ro, tennis,
       hockey, bong nem, bong bau duc My, bong chay, bong chuyen, rugby).
       Luu y 365 tra tran 100 tran/mon/luot goi.
     - Rieng bong ro goi tung competition ID de khong bi tran 100 cat mat
       CBA/VTB/KBL/NBL/EuroLeague... (goi gop da do that: VTB bi cat sach).
       Param bat buoc: appTypeId=5&userCountryId=14, thieu thi tra 0 tran;
       sportId= khong co competitions cung tra 0 (loi load_365_global cu).
  3. Cua so active: kickoff trong [now-36h, now+4 ngay), date = ngay UTC.
  4. Khu trung: web_match_id + (sport, home, away, date) chuan hoa khong dau,
     ke ca dao nha/khach, de tran NBA/bong da da co tu Railway khong nhan doi.
     Tran bo sung id s365_<competitionId>_<gameId>.
  5. Fail-closed: merged rong thi KHONG ghi de, thoat 1. 365 loi toan bo thi
     van ghi base Railway (khong mat tran cu) va canh bao. Ghi atomic tmp.

Chi thu vien chuan. Env: MUSEFLIX_RAILWAY_BASE, ACTIVE_MATCHES_FILE.
"""
import collections
import datetime
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request

BASE = os.environ.get(
    "MUSEFLIX_RAILWAY_BASE",
    "https://stremio-vip-addon-production.up.railway.app",
).rstrip("/")
OUTPUT_FILE = os.environ.get("ACTIVE_MATCHES_FILE", "active_matches.json")
RETRIES = 3
TIMEOUT = 60
PAST = datetime.timedelta(hours=36)
FUTURE = datetime.timedelta(days=4)

S365 = "https://webws.365scores.com/web/games/current/"
S365_QS = ("appTypeId=5&langId=1&timezoneName=Asia%2FHo_Chi_Minh"
           "&userCountryId=14")
SPORT_365 = {1: "football", 2: "basketball", 3: "tennis", 4: "hockey",
             5: "handball", 6: "american_football", 7: "baseball",
             8: "volleyball", 9: "rugby"}
# Competition ID bong ro do that qua 365 search 31/12/2026.
BASKETBALL_COMPETITIONS = {
    103: "NBA", 106: "WNBA", 5623: "NBA G League",
    7630: "NCAA Basketball", 7930: "NCAA Basketball (W)",
    5911: "CBA", 569: "EuroLeague", 329: "EuroCup",
    5450: "VTB United League", 401: "Korean Basketball League",
    5486: "NBL (Australia)", 399: "NBL (Czech)",
    548: "ABA League", 6391: "FIBA Champions League",
    6282: "FIBA Europe Cup", 6076: "PBA Philippine Cup",
    6817: "Euroleague Women",
}


def fetch_json(url):
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0",
                              "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as err:
            last = err
            print(f"  lan {attempt}/{RETRIES} loi {url.split('?')[0]}: {err}")
            if attempt < RETRIES:
                time.sleep(5 * attempt)
    raise last


def clean_base(rows):
    seen, out = set(), []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        wid = str(row.get("web_match_id") or "").strip()
        home = str(row.get("home") or "").strip()
        away = str(row.get("away") or "").strip()
        sport = str(row.get("sport") or "").strip().lower()
        date = str(row.get("date") or "").strip()[:10]
        if not wid or not home or not away or not sport:
            continue
        if wid.lower().startswith("test_"):
            continue
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or wid in seen:
            continue
        seen.add(wid)
        row_out = {"web_match_id": wid, "sport": sport,
                   "home": home, "away": away, "date": date}
        for key in ("kickoff", "status", "phase", "clock", "league",
                    "home_score", "away_score", "minute"):
            if row.get(key) not in (None, ""):
                row_out[key] = row[key]
        out.append(row_out)
    return out


def base_rows():
    today = datetime.datetime.now(datetime.timezone.utc).date()
    dates = ",".join(str(today + datetime.timedelta(days=d)) for d in range(4))
    try:
        data = fetch_json(
            f"{BASE}/api/sports/enriched/active-matches.json?dates={dates}")
        rows = clean_base(data.get("matches") if isinstance(data, dict) else data)
        if rows:
            return rows, "railway"
        print("Railway active-matches rong, dung file cu lam base...")
    except Exception as err:
        print(f"Railway loi ({err}), dung file cu lam base...")
    try:
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return clean_base(data.get("matches") if isinstance(data, dict) else data), "file-cu"
    except Exception:
        return [], "rong"


def norm_key(sport, home, away, date):
    def norm(name):
        text = str(name).replace("đ", "d").replace("Đ", "D")
        text = "".join(c for c in unicodedata.normalize("NFD", text)
                       if unicodedata.category(c) != "Mn").lower()
        text = re.sub(r"[^a-z0-9]+", " ", text).strip()
        text = re.sub(r"\b(fc|afc|cf|sc|club|the)\b", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return {"brighton and hove albion": "brighton",
                "brighton hove albion": "brighton",
                "man utd": "manchester united",
                "man city": "manchester city",
                "tottenham hotspur": "tottenham"}.get(text, text)
    return (sport, norm(home), norm(away), date)


def supplement_rows(now):
    """Tra (rows, dem_theo_giai_bong_ro, so_luot_goi_loi)."""
    games = {}
    failures = 0
    urls = [(f"{S365}?{S365_QS}&sports={sid}", None) for sid in SPORT_365]
    urls += [(f"{S365}?{S365_QS}&sportId=2&competitions={cid}", cid)
             for cid in BASKETBALL_COMPETITIONS]
    # mfx545: allscores -1..+3 ngay cho mon 3-9 (tennis/hockey/
    # handball/A.football/baseball/volleyball/rugby) de tran sap
    # toi khong bi games/current cat; bong da/bong ro da co duong
    # rieng o tren. 365 chi sportId 1-9, khong them 30/34/35/36.
    today_vn = datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=7))).date()
    for delta in (-1, 0, 1, 2, 3):
        day = today_vn + datetime.timedelta(days=delta)
        ds = day.strftime("%d%%2F%m%%2F%Y")
        urls.append((
            "https://webws.365scores.com/web/games/allscores/"
            f"?{S365_QS}&sports=3,4,5,6,7,8,9"
            f"&startDate={ds}&endDate={ds}", None))
    for url, _cid in urls:
        try:
            data = fetch_json(url)
        except Exception as err:
            failures += 1
            print(f"CANH BAO 365 loi, bo qua mot luot: {err}")
            continue
        for game in data.get("games", []) if isinstance(data, dict) else []:
            if isinstance(game, dict) and game.get("id") is not None:
                games[game["id"]] = game
    rows, by_comp = [], collections.Counter()
    for game in games.values():
        sport = SPORT_365.get(game.get("sportId"))
        home = ((game.get("homeCompetitor") or {}).get("name") or "").strip()
        away = ((game.get("awayCompetitor") or {}).get("name") or "").strip()
        if not sport or not home or not away:
            continue
        try:
            kick = datetime.datetime.fromisoformat(
                str(game.get("startTime")).replace("Z", "+00:00"))
        except Exception:
            continue
        if kick.tzinfo is None:
            kick = kick.replace(tzinfo=datetime.timezone.utc)
        if not (now - PAST <= kick < now + FUTURE):
            continue
        comp_id = game.get("competitionId")
        date = kick.astimezone(datetime.timezone.utc).strftime("%Y-%m-%d")
        rows.append({
            "web_match_id": f"s365_{comp_id}_{game['id']}",
            "sport": sport, "home": home, "away": away, "date": date,
            "kickoff": kick.astimezone(datetime.timezone.utc).isoformat(),
            "status": game.get("statusText") or "",
            "home_score": (game.get("homeCompetitor") or {}).get("score"),
            "away_score": (game.get("awayCompetitor") or {}).get("score"),
            "_competition": (BASKETBALL_COMPETITIONS.get(comp_id)
                             or game.get("competitionDisplayName") or "?"),
        })
        if sport == "basketball":
            by_comp[rows[-1]["_competition"]] += 1
    return rows, by_comp, failures


def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    base, source = base_rows()
    print(f"Base ({source}): {len(base)} tran "
          f"{dict(collections.Counter(r['sport'] for r in base))}")
    supp, by_comp, failures = supplement_rows(now)
    print(f"365 bo sung tho trong cua so: {len(supp)} tran, "
          f"{dict(collections.Counter(r['sport'] for r in supp))}")
    print(f"Bong ro 365 theo giai: {dict(by_comp.most_common())}")
    if failures:
        print(f"CANH BAO: {failures} luot goi 365 loi (retry {RETRIES} lan/luot).")

    seen_ids = {r["web_match_id"] for r in base}
    seen_keys = set()
    for r in base:
        seen_keys.add(norm_key(r["sport"], r["home"], r["away"], r["date"]))
        seen_keys.add(norm_key(r["sport"], r["away"], r["home"], r["date"]))
    added = []
    for row in sorted(supp, key=lambda r: (r["date"], r["web_match_id"])):
        key = norm_key(row["sport"], row["home"], row["away"], row["date"])
        if row["web_match_id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(row["web_match_id"])
        seen_keys.add(key)
        added.append({k: row[k] for k in row
                      if k != "_competition" and row[k] not in (None, "")})
    merged = sorted(base + added, key=lambda r: (r["date"], r["web_match_id"]))
    if not merged:
        print("LOI: merged rong, khong ghi de file cu (fail-closed).")
        return 1
    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, OUTPUT_FILE)
    print(f"Them moi {len(added)} tran "
          f"{dict(collections.Counter(r['sport'] for r in added))}")
    print(f"Da ghi {len(merged)} tran vao {OUTPUT_FILE}: "
          f"{dict(collections.Counter(r['sport'] for r in merged))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
