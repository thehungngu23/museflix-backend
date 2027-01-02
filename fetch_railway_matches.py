#!/usr/bin/env python3
"""Hut 100% tran dang hoat dong tu backend Railway -> active_matches.json.

Chay truoc tri_source_enricher.py trong GitHub Actions (cron 30 phut):
  Railway /api/sports/fixtures (moi giai bong da + moi bo mon backend phu)
  -> chuan hoa {web_match_id, sport, home, away, date}
  -> active_matches.json (mang tran, dung shape enricher doc)
  -> tri_source_enricher.py keo du lieu sau -> data/enriched/

Duong chinh: GET /api/sports/enriched/active-matches.json?dates=<4 ngay UTC>
(backend da chuan hoa san dung 5 truong/tran, fail-closed 502 khi rong).
Duong du phong: GET /api/sports/fixtures?dates=... roi tu chuan hoa o day,
khi endpoint active-matches loi/rong.

Fail-closed: khong bao gio ghi de danh sach that bang ban rong. Fetch loi
ma file cu con tran that thi giu file cu, canh bao, thoat 0 de vong lap
enrich van chay tiep; khong co file cu thi thoat 1 cho Actions bao do.

Chi dung thu vien chuan (urllib) de khong phu thuoc pip.
Bien moi truong: MUSEFLIX_RAILWAY_BASE de doi host khi backend chuyen nha.
"""
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get(
    "MUSEFLIX_RAILWAY_BASE",
    "https://stremio-vip-addon-production.up.railway.app",
).rstrip("/")
OUTPUT_FILE = os.environ.get("ACTIVE_MATCHES_FILE", "active_matches.json")
DAYS_AHEAD = 4  # hom nay + 3 ngay UTC, tran tran toi da backend nhan 4 ngay
TIMEOUT = 90  # Railway ngu day + build fixtures lanh do duoc 15-25s
RETRIES = 3

SPORT_MAP = {
    "soccer": "football", "football": "american_football",
    "basketball": "basketball", "hockey": "hockey", "baseball": "baseball",
    "tennis": "tennis", "volleyball": "volleyball", "mma": "mma",
    "esports": "esports", "golf": "golf", "cricket": "cricket",
}
LEAGUE_SPORT = {
    "nba": "basketball", "wnba": "basketball", "nfl": "american_football",
    "nhl": "hockey", "mlb": "baseball",
}


def fetch_json(url):
    last_err = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "museflix-fetch-railway/1.0",
                              "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as err:  # HTTPError/URLError/timeout/JSON hong
            last_err = err
            print(f"  lan {attempt}/{RETRIES} loi: {err}")
            if attempt < RETRIES:
                time.sleep(5 * attempt)
    raise last_err


def dates_param():
    today = datetime.datetime.now(datetime.timezone.utc).date()
    return ",".join(str(today + datetime.timedelta(days=d))
                    for d in range(DAYS_AHEAD))


def clean_rows(rows):
    """Loc tran thieu truong/tran test, khử trung web_match_id, sap on dinh."""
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
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            continue
        if wid in seen:
            continue
        seen.add(wid)
        row_out = {"web_match_id": wid, "sport": sport,
                   "home": home, "away": away, "date": date}
        # 02/01/2027: giu kickoff/status/league/ti so that cho prediction
        # cron; cat 5 truong lam worker hieu date thanh nua dem, ban 0 moc.
        for key in ("kickoff", "status", "phase", "clock", "league",
                    "home_score", "away_score", "minute"):
            if row.get(key) not in (None, ""):
                row_out[key] = row[key]
        out.append(row_out)
    out.sort(key=lambda r: (r["date"], r["web_match_id"]))
    return out


def slug_part(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")[:40]


def name_of(value):
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("name", "displayName", "shortName"):
            if value.get(key):
                return str(value[key]).strip()
    return None


def rows_from_fixtures(events):
    """Chuan hoa events tho cua /api/sports/fixtures (duong du phong),
    cung quy tac web_match_id voi backend activeMatchesExport.js."""
    rows = []
    past_cutoff = time.time() - 36 * 3600
    for ev in events if isinstance(events, list) else []:
        if not isinstance(ev, dict):
            continue
        home, away = name_of(ev.get("home")), name_of(ev.get("away"))
        kick = ev.get("kickoffMs")
        if not isinstance(kick, (int, float)):
            try:
                kick = datetime.datetime.fromisoformat(
                    str(ev.get("date")).replace("Z", "+00:00")).timestamp() * 1000
            except Exception:
                continue
        if not home or not away or kick / 1000 < past_cutoff:
            continue
        league = slug_part(ev.get("league"))
        sport = SPORT_MAP.get(str(ev.get("sport") or "").lower()) \
            or LEAGUE_SPORT.get(league) or ("football" if league else None)
        if not sport:
            continue
        date = datetime.datetime.fromtimestamp(
            kick / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")
        raw_id = str(ev.get("id") or "")
        m = re.match(r"^(espn|af):(.+)$", raw_id)
        if m and slug_part(m.group(2)):
            wid = f"{m.group(1)}_{league or slug_part(sport)}_{slug_part(m.group(2))}"[:128]
        else:
            digest = hashlib.sha1(
                "|".join([sport, league, home.lower(), away.lower(), date])
                .encode()).hexdigest()[:16]
            wid = f"mfx_{league or slug_part(sport)}_{digest}"
        rows.append({"web_match_id": wid, "sport": sport,
                     "home": home, "away": away, "date": date,
                     "kickoff": datetime.datetime.fromtimestamp(
                         kick / 1000, datetime.timezone.utc).isoformat(),
                     "status": ev.get("status") or "",
                     "phase": ev.get("phase") or "",
                     "clock": ev.get("clock") or "",
                     "league": ev.get("league") or "",
                     "home_score": ev.get("homeScore"),
                     "away_score": ev.get("awayScore")})
    return clean_rows(rows)


def fetch_matches():
    dates = dates_param()
    # 02/01/2027: fixtures tho truoc vi co kickoff/status/league/ti so
    # that; active-matches chi 5 truong (date-ngay) lam prediction cron
    # ban 0 moc. Fixtures rong/loi moi roi ve active-matches.
    url = f"{BASE}/api/sports/fixtures?dates={dates}"
    print(f"Hut fixtures tho: {url}")
    try:
        data = fetch_json(url)
        rows = rows_from_fixtures(data.get("events") if isinstance(data, dict) else [])
        if rows:
            return rows
        print("Fixtures tra rong, thu active-matches...")
    except Exception as err:
        print(f"Fixtures loi ({err}), thu active-matches...")
    url = f"{BASE}/api/sports/enriched/active-matches.json?dates={dates}"
    print(f"Hut tran tu Railway: {url}")
    data = fetch_json(url)
    rows = clean_rows(data.get("matches") if isinstance(data, dict) else data)
    if not rows:
        raise RuntimeError("Railway tra 0 tran o ca hai duong")
    return rows

def existing_rows():
    try:
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return clean_rows(data.get("matches") if isinstance(data, dict) else data)
    except Exception:
        return []


def main():
    try:
        rows = fetch_matches()
    except Exception as err:
        old = existing_rows()
        if old:
            print(f"CANH BAO: hut Railway loi ({err}); giu nguyen "
                  f"{len(old)} tran cu trong {OUTPUT_FILE}, enrich chay tiep.")
            return 0
        print(f"LOI: hut Railway loi ({err}) va khong co {OUTPUT_FILE} cu.")
        return 1
    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, OUTPUT_FILE)
    by_sport = {}
    for row in rows:
        by_sport[row["sport"]] = by_sport.get(row["sport"], 0) + 1
    print(f"Da ghi {len(rows)} tran vao {OUTPUT_FILE}: {by_sport}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
