cat << 'EOF' > tri_source_enricher.py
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
FOTMOB_HOST = "https://www" + DOT + "fotmob" + DOT + "com"
ESPN_HOST = "https://site" + DOT + "api" + DOT + "espn" + DOT + "com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"}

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
    if not text:
        return ""
    text = str(text).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").lower()

def normalize_name(name):
    return VN_TEAM_MAP.get(str(name).strip().lower(), str(name))

def is_team_match(target, candidate):
    t_words = [w for w in strip_accents(target).split() if len(w) > 2 and w not in ("fc", "united", "city", "club", "real", "sporting")]
    if not t_words:
        t_words = [w for w in strip_accents(target).split() if len(w) > 1]
    c_str = strip_accents(candidate)
    return any(w in c_str for w in t_words)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    _loaded = json.load(f)
# Nhan ca mang tran [...] lan {matches: [...]} (fetch_railway_matches.py ghi mang tran)
active_matches = _loaded.get("matches", []) if isinstance(_loaded, dict) else _loaded

fotmob = ls.FotMob()
s365 = ls.ThreeSixFiveScores()

# 1. TẢI SẴN BẢNG TỶ SỐ TỔNG CỦA 365SCORES CHO TẤT CẢ CÁC MÔN (Tốc độ cực nhanh, khớp mọi giải)
print("Đang tải kho trận đấu toàn cầu trong ngày từ 365Scores...")
s365_global_games = []
for sport_id in [1, 2, 3, 4, 5, 144]: # 1:Bóng đá, 2:Bóng rổ, 3:Tennis, 4:Hockey, 5:Bóng chuyền, 144:Esports
    try:
        url = f"{S365_HOST}/web/games/current/?sportId={sport_id}&langId=1"
        res = s365._get_json(url)
        s365_global_games.extend(res.get("games", []))
    except Exception:
        pass
print(f"-> Đã nạp {len(s365_global_games)} trận đang hoạt động từ 365Scores.")

def get_365_detail(home, away):
    matched_gid = None
    # Tìm trong bảng tổng trước
    for g in s365_global_games:
        h_name = g.get("homeCompetitor", {}).get("name", "")
        a_name = g.get("awayCompetitor", {}).get("name", "")
        if (is_team_match(home, h_name) and is_team_match(away, a_name)) or (is_team_match(home, a_name) and is_team_match(away, h_name)):
            matched_gid = g.get("id")
            break

    # Nếu chưa thấy trong bảng tổng hôm nay, tìm qua search API
    if not matched_gid:
        try:
            kw = home.split()[-1] if len(home.split()) > 1 else home
            res = s365._get_json(f"{S365_HOST}/web/search/?query={urllib.parse.quote(kw)}&langId=1")
            for g in res.get("games", []):
                h_name = g.get("homeCompetitor", {}).get("name", "")
                a_name = g.get("awayCompetitor", {}).get("name", "")
                if is_team_match(home, h_name) and is_team_match(away, a_name):
                    matched_gid = g.get("id")
                    break
        except Exception:
            pass

    if not matched_gid:
        return None

    try:
        full = s365._get_json(f"{S365_HOST}/web/game/?gameId={matched_gid}&langId=1").get("game", {})
        if not full:
            return None
        return {
            "game_id": matched_gid,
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
    except Exception:
        return None

def get_fotmob_detail(home, away):
    try:
        df = fotmob.search_team(home)
        if df is None or df.empty:
            return None
        # Quét tối đa 2 giải đấu hàng đầu của đội bóng đó (VD: Giải VĐQG + Cúp)
        fm_id = None
        for idx in range(min(2, len(df))):
            lid = int(df.iloc[idx]["league_id"])
            for season_str in ["2026/2027", "2026"]:
                try:
                    ldata = fotmob._get_league_page(lid, season_str)
                    for m in reversed(ldata.get("fixtures", {}).get("allMatches", [])):
                        h_n = m.get("home", {}).get("name", "")
                        a_n = m.get("away", {}).get("name", "")
                        if is_team_match(home, h_n) and is_team_match(away, a_n):
                            fm_id = int(m.get("id"))
                            break
                except Exception:
                    continue
                if fm_id: break
            if fm_id: break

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
            "table": content.get("table", {}),
            "top_players": content.get("matchFacts", {}).get("topPlayers", {}),
            "team_form": content.get("matchFacts", {}).get("teamForm", []),
            "events": content.get("matchFacts", {}).get("events", {})
        }
    except Exception:
        return None

def get_espn_detail(sport, home, away, m_date=""):
    sport_map = {
        "basketball": ("basketball", "nba"), "nba": ("basketball", "nba"),
        "mma": ("mma", "ufc"), "ufc": ("mma", "ufc"),
        "f1": ("racing", "f1"), "racing": ("racing", "f1"),
        "tennis": ("tennis", "atp")
    }
    if sport not in sport_map:
        return None
    sp, lg = sport_map[sport]
    try:
        d_param = f"?dates={m_date.replace('-', '')}" if m_date else ""
        sb = requests.get(f"{ESPN_HOST}/apis/site/v2/sports/{sp}/{lg}/scoreboard{d_param}", headers=HEADERS, timeout=10).json()
        for ev in sb.get("events", []):
            if is_team_match(home, ev.get("name", "")):
                eid = ev.get("id")
                summary = requests.get(f"{ESPN_HOST}/apis/site/v2/sports/{sp}/{lg}/summary?event={eid}", headers=HEADERS, timeout=10).json()
                return {
                    "espn_id": eid,
                    "statistics": summary.get("boxscore", {}).get("teams", []),
                    "lineups": summary.get("boxscore", {}).get("players", []) or summary.get("rosters", []),
                    "leaders": summary.get("leaders", [])
                }
    except Exception:
        pass
    return None

success_count = 0
try:
    for match in active_matches:
        web_id = str(match["web_match_id"])
        sport = match.get("sport", "football").lower()
        home = normalize_name(match["home"])
        away = normalize_name(match["away"])
        m_date = match.get("date", "")
        out_path = os.path.join(OUT_DIR, f"{web_id}.json")

        # Nếu đã có dữ liệu thật rồi thì bỏ qua để tiết kiệm thời gian
        if os.path.exists(out_path):
            try:
                with open(out_path, "r", encoding="utf-8") as oldf:
                    od = json.load(oldf)
                s = od.get("sources", {})
                if (s.get("fotmob") and s["fotmob"].get("lineup")) or s.get("scores365") or s.get("espn"):
                    success_count += 1
                    continue
            except Exception:
                pass

        print(f">>> Xử lý [{web_id}]: {home} vs {away} ({sport})")
        fused = {
            "web_match_id": web_id,
            "sport": sport,
            "home": home,
            "away": away,
            "sources": {
                "fotmob": get_fotmob_detail(home, away) if sport == "football" else None,
                "scores365": get_365_detail(home, away),
                "espn": get_espn_detail(sport, home, away, m_date) if sport != "football" else None
            }
        }

        ok = [k for k, v in fused["sources"].items() if v is not None]
        if ok:
            success_count += 1
        print(f"    => Khớp {len(ok)} nguồn: {ok}")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fused, f, ensure_ascii=False, indent=2)
        time.sleep(0.3)

finally:
    fotmob.close()
    print(f"\nHOÀN TẤT! Đã có dữ liệu đầy đủ cho {success_count}/{len(active_matches)} trận.")
