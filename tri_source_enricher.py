import os
import json
import time
import unicodedata
import urllib.parse
import requests
import LanusStats as ls

INPUT_FILE = "active_matches.json"
OUT_DIR = "data/enriched"
os.makedirs(OUT_DIR, exist_ok=True)

DOT = chr(46)
S365_HOST = "https://webws" + DOT + "365scores" + DOT + "com"
ESPN_HOST = "https://site" + DOT + "api" + DOT + "espn" + DOT + "com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

VN_TEAM_MAP = {
    "công an hà nội": "Cong An Ha Noi",
    "hà nội": "Ha Noi FC",
    "hà nội fc": "Ha Noi FC",
    "hanoi fc": "Ha Noi FC",
    "thép xanh nam định": "Nam Dinh",
    "nam định": "Nam Dinh",
    "thể công viettel": "The Cong-Viettel",
    "viettel": "The Cong-Viettel",
    "hải phòng": "Hai Phong",
    "đông á thanh hóa": "Thanh Hoa",
    "thanh hóa": "Thanh Hoa",
    "sông lam nghệ an": "Song Lam Nghe An",
    "hồng lĩnh hà tĩnh": "Hong Linh Ha Tinh",
    "hoàng anh gia lai": "Hoang Anh Gia Lai",
    "hagl": "Hoang Anh Gia Lai",
    "shb đà nẵng": "SHB Da Nang",
    "đà nẵng": "SHB Da Nang",
    "công an tp.hcm": "Cong An TP HCM",
    "ninh bình": "Phu Dong Ninh Binh",
    "bắc ninh": "Bac Ninh",
    "trường tươi đồng nai": "Truong Tuoi Binh Phuoc"
}

def strip_accents(text):
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").lower()

def normalize_name(name):
    return VN_TEAM_MAP.get(name.strip().lower(), name)

def is_already_enriched(filepath, sport):
    """Kiểm tra xem trận này đã có file dữ liệu hợp lệ chưa để bỏ qua cho nhanh"""
    if not os.path.exists(filepath):
        return False
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            old_data = json.load(f)
        sources = old_data.get("sources", {})
        if sport == "football":
            fm = sources.get("fotmob")
            # Nếu FotMob đã lấy được đội hình (lineup) hoặc 365Scores đã có dữ liệu -> bỏ qua
            if fm and fm.get("lineup"):
                return True
            if sources.get("scores365") and fm is not None:
                return True
        else:
            if sources.get("scores365") or sources.get("espn"):
                return True
    except Exception:
        pass
    return False

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    active_matches = json.load(f)

fotmob = ls.FotMob()
s365 = ls.ThreeSixFiveScores()

def fetch_fotmob(home, away):
    try:
        df = fotmob.search_team(home)
        if df is None or df.empty:
            return None

        league_id = int(df.iloc[0]["league_id"])
        league_data = fotmob._get_league_page(league_id, "2026/2027")
        matches = league_data.get("fixtures", {}).get("allMatches", [])
        if not matches:
            league_data = fotmob._get_league_page(league_id, "2026")
            matches = league_data.get("fixtures", {}).get("allMatches", [])

        fm_id = None
        home_words = [w for w in strip_accents(home).split() if len(w) > 2]
        away_words = [w for w in strip_accents(away).split() if len(w) > 2]

        for m in reversed(matches):
            full_str = strip_accents(m.get("home", {}).get("name", "") + " " + m.get("away", {}).get("name", ""))
            if any(w in full_str for w in home_words) and any(w in full_str for w in away_words):
                fm_id = int(m.get("id"))
                break

        if not fm_id:
            return None

        raw = fotmob.request_match_details(fm_id)
        details = raw.json() if hasattr(raw, "json") and callable(raw.json) else dict(raw)
        content = details.get("content", {})
        return {
            "match_id": fm_id,
            "lineup": content.get("lineup", {}),
            "stats": content.get("stats", {}),
            "h2h": content.get("h2h", {}),
            "events": content.get("matchFacts", {}).get("events", {})
        }
    except Exception:
        return None

def fetch_365scores(home, away):
    try:
        keyword = home.split()[-1] if "Los Angeles" in home else home.replace("FC", "").strip()
        q = urllib.parse.quote(keyword)
        res = s365._get_json(f"{S365_HOST}/web/search/?query={q}&langId=1")
        games = res.get("games", [])

        if res.get("competitors"):
            comp_id = res["competitors"][0].get("id")
            if comp_id:
                r_past = s365._get_json(f"{S365_HOST}/web/games/results/?competitors={comp_id}&langId=1")
                r_next = s365._get_json(f"{S365_HOST}/web/games/fixtures/?competitors={comp_id}&langId=1")
                games.extend(r_past.get("games", []) + r_next.get("games", []))

        away_words = [w for w in strip_accents(away).split() if len(w) > 2]
        for g in games:
            names = strip_accents(g.get("homeCompetitor", {}).get("name", "") + " " + g.get("awayCompetitor", {}).get("name", ""))
            if any(w in names for w in away_words):
                gid = g.get("id")
                detail_url = f"{S365_HOST}/web/game/?gameId={gid}&langId=1"
                full = s365._get_json(detail_url).get("game", g)
                return {
                    "game_id": gid,
                    "sport": full.get("sportName"),
                    "competition": full.get("competitionDisplayName"),
                    "status": full.get("statusText"),
                    "scores": {
                        "home": full.get("homeCompetitor", {}).get("score"),
                        "away": full.get("awayCompetitor", {}).get("score"),
                        "stages": full.get("stages", [])
                    },
                    "statistics": full.get("statistics", []),
                    "lineups": full.get("lineups", {})
                }
        return None
    except Exception:
        return None

def fetch_espn_deep(sport, home, away, match_date=""):
    sport_map = {
        "basketball": ("basketball", "nba"),
        "nba": ("basketball", "nba"),
        "mma": ("mma", "ufc"),
        "ufc": ("mma", "ufc"),
        "f1": ("racing", "f1"),
        "racing": ("racing", "f1"),
        "tennis": ("tennis", "atp"),
        "football": ("soccer", "eng.1")
    }
    sp, lg = sport_map.get(sport, ("basketball", "nba"))
    try:
        date_param = f"?dates={match_date.replace('-', '')}" if match_date else ""
        sb_url = f"{ESPN_HOST}/apis/site/v2/sports/{sp}/{lg}/scoreboard{date_param}"
        sb_res = requests.get(sb_url, headers=HEADERS, timeout=10).json()
        
        home_words = [w for w in strip_accents(home).split() if len(w) > 3]
        event_id = None
        for ev in sb_res.get("events", []):
            ev_name = strip_accents(ev.get("name", ""))
            if any(w in ev_name for w in home_words):
                event_id = ev.get("id")
                break
                
        if not event_id:
            return None

        sum_url = f"{ESPN_HOST}/apis/site/v2/sports/{sp}/{lg}/summary?event={event_id}"
        sum_res = requests.get(sum_url, headers=HEADERS, timeout=12).json()
        
        return {
            "espn_id": event_id,
            "statistics": sum_res.get("boxscore", {}).get("teams", []),
            "lineups": sum_res.get("boxscore", {}).get("players", []) or sum_res.get("rosters", []),
            "leaders": sum_res.get("leaders", []),
            "standings": sum_res.get("standings", {})
        }
    except Exception:
        return None

skipped_count = 0
updated_count = 0

try:
    for match in active_matches:
        web_id = str(match["web_match_id"])
        sport = match.get("sport", "football").lower()
        out_path = os.path.join(OUT_DIR, f"{web_id}.json")

        # Bỏ qua ngay lập tức nếu trận đã có đủ dữ liệu
        if is_already_enriched(out_path, sport):
            skipped_count += 1
            continue

        home = normalize_name(match["home"])
        away = normalize_name(match["away"])
        m_date = match.get("date", "")

        print(f">>> Kéo dữ liệu mới [{web_id}]: {home} vs {away} ({sport})")

        fused_record = {
            "web_match_id": web_id,
            "sport": sport,
            "home": home,
            "away": away,
            "sources": {
                "fotmob": None,
                "scores365": None,
                "espn": None
            }
        }

        if sport == "football":
            fused_record["sources"]["fotmob"] = fetch_fotmob(home, away)
            fused_record["sources"]["scores365"] = fetch_365scores(home, away)
        else:
            fused_record["sources"]["scores365"] = fetch_365scores(home, away)
            fused_record["sources"]["espn"] = fetch_espn_deep(sport, home, away, m_date)

        ok_sources = [k for k, v in fused_record["sources"].items() if v is not None]
        print(f"    => Thành công {len(ok_sources)} nguồn: {ok_sources}")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fused_record, f, ensure_ascii=False, indent=2)

        updated_count += 1
        time.sleep(0.5)

finally:
    fotmob.close()
    print(f"\nHOÀN TẤT! Cập nhật mới: {updated_count} trận | Bỏ qua (đã có sẵn): {skipped_count} trận.")
