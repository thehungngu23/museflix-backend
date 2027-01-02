import os
import json
import sqlite3
from typing import List, Dict, Any

# Đường dẫn cấu hình hoặc mặc định
DB_PATH = "data/matches_data.db"

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS completed_matches (
                match_id TEXT PRIMARY KEY,
                league TEXT,
                home_team TEXT,
                away_team TEXT,
                kickoff TIMESTAMP,
                referee TEXT,
                home_score INTEGER,
                away_score INTEGER
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS referee_stats (
                referee_name TEXT PRIMARY KEY,
                matches_count INTEGER,
                total_cards INTEGER,
                total_fouls INTEGER,
                avg_cards REAL,
                avg_fouls REAL
            )
        """)

def update_referee_stats(referee_name: str, cards: int, fouls: int):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT matches_count, total_cards, total_fouls FROM referee_stats WHERE referee_name = ?", (referee_name,))
        row = cursor.fetchone()
        
        if row:
            n, tc, tf = row
            n += 1
            tc += cards
            tf += fouls
            cursor.execute("UPDATE referee_stats SET matches_count = ?, total_cards = ?, total_fouls = ?, avg_cards = ?, avg_fouls = ? WHERE referee_name = ?",
                           (n, tc, tf, tc/n, tf/n, referee_name))
        else:
            cursor.execute("INSERT INTO referee_stats VALUES (?, ?, ?, ?, ?, ?)",
                           (referee_name, 1, cards, fouls, float(cards), float(fouls)))

def process_finished_match(match: Dict[str, Any]):
    # Tích lũy dữ liệu khi trận đấu FINISHED
    match_id = match.get("match_id")
    referee = match.get("referee")
    home_cards = match.get("home_cards", 0)
    away_cards = match.get("away_cards", 0)
    home_fouls = match.get("home_fouls", 0)
    away_fouls = match.get("away_fouls", 0)
    
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT OR IGNORE INTO completed_matches VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (match_id, match.get("league"), match.get("home_team"), match.get("away_team"), 
                      match.get("kickoff"), referee, match.get("home_score"), match.get("away_score")))
    
    if referee:
        update_referee_stats(referee, home_cards + away_cards, home_fouls + away_fouls)
