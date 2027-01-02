import os
import json
import glob

def build_referees():
    enriched_files = glob.glob("data/enriched/*.json")
    print(f"Found {len(enriched_files)} files in data/enriched/")
    
    referees = {}

    for file_path in enriched_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # Trích xuất từ cấu trúc thực tế của file sample
                # Dữ liệu nằm trong sources -> scores365 (nếu có)
                scores365 = data.get("sources", {}).get("scores365", {})
                
                referee = scores365.get("referee")
                if not referee:
                    # Hoặc có thể nằm ở các nguồn khác như 'fotmob'
                    fotmob = data.get("sources", {}).get("fotmob", {})
                    referee = fotmob.get("referee")
                
                if not referee:
                    continue
                
                # Tìm dữ liệu thẻ và lỗi từ 'statistics'
                stats = scores365.get("statistics", [])
                # Giả định cấu trúc stats là danh sách, cần tìm mục phù hợp
                # Với NHL/Football, dữ liệu thường nằm ở đây
                cards = 0
                fouls = 0
                for s in stats:
                    if s.get("name") == "Cards":
                        cards = s.get("value", 0)
                    elif s.get("name") == "Fouls":
                        fouls = s.get("value", 0)
                
                if referee not in referees:
                    referees[referee] = {"matches": 0, "cards": 0, "fouls": 0}
                
                referees[referee]["matches"] += 1
                referees[referee]["cards"] += cards
                referees[referee]["fouls"] += fouls
        except Exception as e:
            # print(f"Error processing {file_path}: {e}") # Bỏ qua lỗi để quét nhanh
            pass

    # Tính trung bình
    for ref, data in referees.items():
        data["avg_cards"] = data["cards"] / data["matches"]
        data["avg_fouls"] = data["fouls"] / data["matches"]

    os.makedirs("data", exist_ok=True)
    with open("data/referees.json", "w", encoding="utf-8") as f:
        json.dump(referees, f, indent=4)
    print(f"Successfully built data/referees.json with {len(referees)} referees.")

if __name__ == "__main__":
    build_referees()
