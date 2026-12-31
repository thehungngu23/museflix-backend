import os, json, time, unicodedata, urllib.parse
from datetime import datetime, timedelta
import LanusStats as ls

INPUT_FILE = "active_matches.json"
OUT_DIR = "data/enriched"
os.makedirs(OUT_DIR, exist_ok=True)
DOT = chr(46)
S365_HOST = "https://webws" + DOT + "365scores" + DOT + "com"
SOFA_HOST = "https://api" + DOT + "sofascore" + DOT + "com"

VN_TEAM_MAP = {
    "công an hà nội": "Cong An Ha Noi", "hà nội": "Ha Noi FC", "hà nội fc": "Ha Noi FC", "hanoi fc": "Ha Noi FC",
    "thép xanh nam định": "Nam Dinh", "nam định": "Nam Dinh", "thể công viettel": "The Cong-Viettel",
    "viettel": "The Cong-Viettel", "hải phòng": "Hai Phong", "đông á thanh hóa": "Thanh Hoa",
    "thanh hóa": "Thanh Hoa", "sông lam nghệ an": "Song Lam Nghe An", "hồng lĩnh hà tĩnh": "Hong Linh Ha Tinh",
    "hoàng anh gia lai": "Hoang Anh Gia Lai", "hagl": "Hoang Anh Gia Lai", "shb đà nẵng": "SHB Da Nang",
    "đà nẵng": "SHB Da Nang", "công an tp.hcm": "Cong An TP HCM", "ninh bình": "Phu Dong Ninh Binh",
    "bắc ninh": "Bac Ninh", "trường tươi đồng nai": "Truong Tuoi Binh Phuoc",
    "becamex bình dương": "Becamex Binh Duong", "bình dương": "Becamex Binh Duong",
    "quy nhơn bình định": "Binh Dinh", "bình định": "Binh Dinh",
    "tp.hcm": "Ho Chi Minh City", "clb tp.hcm": "Ho Chi Minh City", "quảng nam": "Quang Nam"
}

SOFA_SPORT_MAP = {
    "football": "football", "soccer": "football", "tennis": "tennis",
    "basketball": "basketball", "nba": "basketball", "cba": "basketball", "kbl": "basketball", "nbl": "basketball", "vtb": "basketball",
    "american-football": "american-football", "nfl": "american-football", "volleyball": "volleyball",
    "handball": "handball", "table-tennis": "table-tennis", "tabletennis": "table-tennis",
    "hockey": "ice-hockey", "ice-hockey": "ice-hockey", "nhl": "ice-hockey", "baseball": "baseball",
    "darts": "darts", "esports": "esports", "lol": "esports", "csgo": "esports", "cs2": "esports", "dota2": "esports",
    "motorsport": "motorsport", "f1": "motorsport", "racing": "motorsport", "cycling": "cycling",
    "cricket": "cricket", "mma": "mma", "ufc": "mma", "rugby": "rugby", "futsal": "futsal",
    "badminton": "badminton", "water-polo": "water-polo", "snooker": "snooker", "aussie-rules": "aussie-rules",
    "beach-volleyball": "beach-volleyball", "floorball": "floorball", "bandy": "bandy", "padel": "padel"
}

def strip_accents(t):
    if not t: return ""
    t = str(t).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").lower()

def normalize_name(n):
    return VN_TEAM_MAP.get(str(n).strip().lower(), str(n))

def is_team_match(target, cand):
    stop = {"fc", "united", "city", "club", "real", "sporting", "athletic", "sc", "cf", "ac", "as", "basketball", "bc", "bk", "kk", "tigers", "lions", "dragons", "eagles", "sharks", "ducks", "bears", "wolves", "kings", "knights", "sakers", "promy", "sonicboom", "kogas", "mobis", "phoebus", "thunders", "red", "boosters", "skywalkers", "breakers", "wildcats", "taipans", "bullets", "hawks", "phoenix", "jackjumpers", "36ers", "southern", "royal", "leopards"}
    tw = [w for w in strip_accents(target).split() if len(w) > 2 and w not in stop] or [w for w in strip_accents(target).split() if len(w) > 1]
    cs = strip_accents(cand)
    return any(w in cs for w in tw)

def has_full_deep_data(fp):
    if not os.path.exists(fp): return False
    try:
        d = json.load(open(fp, encoding="utf-8"))
        s = d.get("sources", {})
        fm, s3, sf = s.get("fotmob") or {}, s.get("scores365") or {}, s.get("sofascore") or {}
        return bool((fm.get("lineup") or {}).get("homeTeam", {}).get("starters") or s3.get("lineups") or sf.get("lineups")) and bool(fm.get("h2h") or fm.get("table") or s3.get("statistics") or sf.get("statistics"))
    except Exception:
        return False

active_matches = json.load(open(INPUT_FILE, encoding="utf-8"))
fotmob, sofa, s365 = ls.FotMob(), ls.SofaScore(), ls.ThreeSixFiveScores()

s365_games = []
for sid in (1, 2, 3, 4, 5, 30, 144):
    for ep in ("current", "fixtures", "results"):
        try: s365_games.extend(s365._get_json(f"{S365_HOST}/web/games/{ep}/?sportId={sid}&langId=1").get("games", []))
        except Exception: pass

now_utc = datetime.utcnow()
dates = [(now_utc + timedelta(days=d)).strftime("%Y-%m-%d") for d in (-1, 0, 1)]
needed_sofa = {SOFA_SPORT_MAP[m.get("sport", "football").lower()] for m in active_matches if m.get("sport", "football").lower() in SOFA_SPORT_MAP}

sofa_events = {}
for sp in needed_sofa:
    pool = []
    for ds in dates:
        try: pool.extend(sofa.sofascore_request(f"{SOFA_HOST}/api/v1/sport/{sp}/scheduled-events/{ds}").get("events", []))
        except Exception: pass
    sofa_events[sp] = pool

def get_sofa(sport, home, away):
    sp = SOFA_SPORT_MAP.get(sport)
    if not sp: return None
    mev = next((ev for ev in sofa_events.get(sp, []) if (is_team_match(home, ev.get("homeTeam", {}).get("name", "")) and is_team_match(away, ev.get("awayTeam", {}).get("name", ""))) or (is_team_match(home, ev.get("awayTeam", {}).get("name", "")) and is_team_match(away, ev.get("homeTeam", {}).get("name", "")))), None)
    if not mev: return None
    eid = mev.get("id")
    base = f"{SOFA_HOST}/api/v1/event/{eid}"
    st, lu, inc = {}, {}, {}
    try: st = sofa.sofascore_request(f"{base}/statistics")
    except Exception: pass
    try: lu = sofa.sofascore_request(f"{base}/lineups")
    except Exception: pass
    try: inc = sofa.sofascore_request(f"{base}/incidents")
    except Exception: pass
    return {"event_id": eid, "sport": sp, "tournament": mev.get("tournament", {}).get("name"), "status": mev.get("status", {}).get("description"), "home_score": mev.get("homeScore", {}), "away_score": mev.get("awayScore", {}), "statistics": st.get("statistics", []), "lineups": lu, "incidents": inc.get("incidents", [])}

def get_365(home, away):
    gid = next((g.get("id") for g in s365_games if (is_team_match(home, g.get("homeCompetitor", {}).get("name", "")) and is_team_match(away, g.get("awayCompetitor", {}).get("name", ""))) or (is_team_match(home, g.get("awayCompetitor", {}).get("name", "")) and is_team_match(away, g.get("homeCompetitor", {}).get("name", "")))), None)
    if not gid:
        try:
            kw = home.split()[-1] if len(home.split()) > 1 else home
            gid = next((g.get("id") for g in s365._get_json(f"{S365_HOST}/web/search/?query={urllib.parse.quote(kw)}&langId=1").get("games", []) if is_team_match(home, g.get("homeCompetitor", {}).get("name", "")) and is_team_match(away, g.get("awayCompetitor", {}).get("name", ""))), None)
        except Exception: pass
    if not gid: return None
    try:
        full = s365._get_json(f"{S365_HOST}/web/game/?gameId={gid}&langId=1").get("game", {})
        return {"game_id": gid, "sport": full.get("sportName"), "competition": full.get("competitionDisplayName"), "status": full.get("statusText"), "scores": {"home": full.get("homeCompetitor", {}).get("score"), "away": full.get("awayCompetitor", {}).get("score"), "stages": full.get("stages", [])}, "statistics": full.get("statistics", []), "lineups": full.get("lineups", {})} if full else None
    except Exception: return None

def get_fm(home, away):
    try:
        df = fotmob.search_team(home)
        if df is None or df.empty: return None
        fid = None
        for idx in range(min(3, len(df))):
            lid = int(df.iloc[idx]["league_id"])
            for ss in ["2026/2027", "2026"]:
                try:
                    fid = next((int(m.get("id")) for m in reversed(fotmob._get_league_page(lid, ss).get("fixtures", {}).get("allMatches", [])) if is_team_match(home, m.get("home", {}).get("name", "")) and is_team_match(away, m.get("away", {}).get("name", ""))), None)
                except Exception: continue
                if fid: break
            if fid: break
        if not fid: return None
        raw = fotmob.request_match_details(fid)
        c = (raw.json() if hasattr(raw, "json") and callable(raw.json) else dict(raw)).get("content", {})
        return {"match_id": fid, "lineup": c.get("lineup", {}), "stats": c.get("stats", {}), "h2h": c.get("h2h", {}), "table": c.get("table", {}), "top_players": c.get("matchFacts", {}).get("topPlayers", {}), "team_form": c.get("matchFacts", {}).get("teamForm", []), "events": c.get("matchFacts", {}).get("events", {})}
    except Exception: return None

up, sk = 0, 0
try:
    for m in active_matches:
        wid, sp = str(m["web_match_id"]), m.get("sport", "football").lower()
        op = os.path.join(OUT_DIR, f"{wid}.json")
        if has_full_deep_data(op): sk += 1; continue
        h, a = normalize_name(m["home"]), normalize_name(m["away"])
        fused = {"web_match_id": wid, "sport": sp, "home": h, "away": a, "sources": {"fotmob": get_fm(h, a) if sp in ("football", "soccer") else None, "sofascore": get_sofa(sp, h, a), "scores365": get_365(h, a)}}
        json.dump(fused, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        up += 1; time.sleep(0.2)
finally:
    fotmob.close()
    print(f"DONE! Updated: {up} | Skipped: {sk}")
