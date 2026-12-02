import os

# --- 設定値 ---
GRID_H, GRID_W = 18, 18
FAC_W, FAC_H = 2, 3
# 12個のスロット座標 (マージン2マス以上)
y_slots = [2, 7, 12]
x_slots = [2, 6, 10, 14]
slot_coords = [(y, x) for y in y_slots for x in x_slots]

# YAMLデータを手動で辞書化（facilities_2_3.yaml & flows_2_3.yaml）
facility_io_offsets = {i: {"a": (2, 0), "c": (-1, 2)} for i in range(12)}
flows = [
    ("0a", "0c"), ("6a", "6c"), ("1a", "1c"), ("7a", "7c"),
    ("2a", "2c"), ("8a", "8c"), ("3a", "3c"), ("9a", "9c"),
    ("4a", "4c"), ("10a", "10c"), ("5a", "5c"), ("11a", "11c")
]

def generate_layout(name, facility_order):
    obstacles = set()
    io_coords = {}
    
    # 1. 障害物配置
    for i, fid in enumerate(facility_order):
        r0, c0 = slot_coords[i]
        for dr in range(FAC_H):
            for dc in range(FAC_W):
                obstacles.add((r0 + dr, c0 + dc))

    # 2. IO座標計算 (相対x, y -> 絶対row, col)
    for i, fid in enumerate(facility_order):
        r0, c0 = slot_coords[i]
        for p_id, (dx, dy) in facility_io_offsets[fid].items():
            # YAMLのx=横, y=縦
            r_io, c_io = r0 + dy, c0 + dx
            # 範囲外クランプ
            r_io = max(0, min(GRID_H - 1, r_io))
            c_io = max(0, min(GRID_W - 1, c_io))
            io_coords[f"{fid}{p_id}"] = (r_io, c_io)

    # 3. エージェント（フロー）作成
    agents = []
    for f_from, f_to in flows:
        if f_from in io_coords and f_to in io_coords:
            agents.append((io_coords[f_from], io_coords[f_to]))

    # --- ファイル出力 ---
    map_fn = f"dataset/baselayout/{name}.map"
    scen_fn = f"dataset/baselayout/{name}.scen"
    grid_fn = f"dataset/baselayout/{name}.grid"
    
    # .map 保存
    with open(map_fn, 'w') as f:
        f.write(f"type octile\nheight {GRID_H}\nwidth {GRID_W}\nmap\n")
        for r in range(GRID_H):
            f.write("".join(["@" if (r, c) in obstacles else "." for c in range(GRID_W)]) + "\n")

    # .scen 保存
    with open(scen_fn, 'w') as f:
        f.write("version 1\n")
        for idx, (src, dst) in enumerate(agents):
            # y x goal_y goal_x
            f.write(f"{idx}\t{map_fn}\t{GRID_W}\t{GRID_H}\t{src[1]}\t{src[0]}\t{dst[1]}\t{dst[0]}\t0.0\n")

    # .grid 保存 (convert_to_grid ロジック内包)
    special_nodes = {}
    for i, (src, dst) in enumerate(agents):
        special_nodes[src] = {"type": "Induct", "station": 1000 + i}
        special_nodes[dst] = {"type": "Eject", "station": 2000 + i}

    with open(grid_fn, 'w') as f:
        f.write(f"Grid size (x, y)\n{GRID_W},{GRID_H}\n")
        f.write("id,type,station,x,y,weight_to_NORTH,weight_to_WEST,weight_to_SOUTH,weight_to_EAST,weight_for_WAIT\n")
        for y in range(GRID_H):
            for x in range(GRID_W):
                node_id = y * GRID_W + x
                is_obs = (y, x) in obstacles
                n_type = "Obstacle" if is_obs else "Travel"
                st = "None"
                if (y, x) in special_nodes:
                    n_type = special_nodes[(y, x)]["type"]
                    st = special_nodes[(y, x)]["station"]
                
                # エッジ計算
                w = {"N":"inf","W":"inf","S":"inf","E":"inf"}
                if not is_obs:
                    if y > 0 and (y-1, x) not in obstacles: w["N"] = "1"
                    if x > 0 and (y, x-1) not in obstacles: w["W"] = "1"
                    if y < GRID_H-1 and (y+1, x) not in obstacles: w["S"] = "1"
                    if x < GRID_W-1 and (y, x+1) not in obstacles: w["E"] = "1"
                
                f.write(f"{node_id},{n_type},{st},{x},{y},{w['N']},{w['W']},{w['S']},{w['E']},1\n")

# --- 実行 ---
# Layout 1: 0~11 順次
generate_layout("layout_sequential", list(range(12)))
# Layout 2: 指定シャッフル
generate_layout("layout_shuffled", [0, 6, 1, 7, 8, 2, 9, 3, 4, 10, 5, 11])

generate_layout("layout_shuffled_2", [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11])