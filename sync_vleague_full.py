import os
import json
import time
import LanusStats as ls

DATA_DIR = "data/vleague"
os.makedirs(DATA_DIR, exist_ok=True)

fotmob = ls.FotMob()
LEAGUE_ID = 9088  # ID chuẩn của V-League 1 trên FotMob
SEASON = "2026/2027"

def save_json(filename, data):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"-> Đã lưu xong: {path}")

try:
    print("1/3 Đang kéo dữ liệu tổng quan V-League (BXH, Lịch thi đấu, Thống kê)...")
    league_data = fotmob._get_league_page(LEAGUE_ID, SEASON)
    
    tables = league_data.get("table", [])
    save_json("standings.json", tables)
    
    fixtures = league_data.get("fixtures", {}).get("allMatches", [])
    save_json("fixtures.json", fixtures)
    
    stats = league_data.get("stats", {})
    save_json("league_stats.json", stats)

    print("2/3 Đang kéo chi tiết đội hình ra sân (Lineups) các trận đã đá...")
    matches_detail = {}
    played_matches = [m for m in fixtures if m.get("status", {}).get("started")]
    
    for m in played_matches:
        mid = m.get("id")
        if not mid:
            continue
        try:
            raw_res = fotmob.request_match_details(int(mid))
            # Giải nén dữ liệu từ đối tượng _FotMobResponse
            if hasattr(raw_res, "json") and callable(raw_res.json):
                details = raw_res.json()
            elif hasattr(raw_res, "data"):
                details = raw_res.data
            else:
                details = dict(raw_res)

            lineup = details.get("content", {}).get("lineup", {})
            if lineup:
                matches_detail[str(mid)] = {
                    "general": {
                        "round": details.get("general", {}).get("matchRound"),
                        "home": details.get("general", {}).get("homeTeam", {}).get("name"),
                        "away": details.get("general", {}).get("awayTeam", {}).get("name"),
                    },
                    "lineup": lineup,
                    "stats": details.get("content", {}).get("stats", {})
                }
                print(f"   + Xong đội hình trận ID {mid}")
            time.sleep(1.5)
        except Exception as e:
            print(f"   ! Bỏ qua trận {mid}: {e}")

    save_json("matches_detail.json", matches_detail)

finally:
    fotmob.close()
    print("3/3 HOÀN TẤT TOÀN BỘ DỮ LIỆU V-LEAGUE!")
