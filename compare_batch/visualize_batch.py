#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import numpy as np

def draw_grid_layout(grid_path, save_path, title):
    """.gridファイルを読み込んで、レイアウトを画像化する"""
    if not os.path.exists(grid_path):
        print(f"Warning: Grid file {grid_path} not found.")
        return

    with open(grid_path, 'r') as f:
        lines = f.readlines()
    
    # サイズ取得 (18,18 など)
    try:
        size_line = lines[1].strip().split(',')
        width, height = int(size_line[0]), int(size_line[1])
    except (IndexError, ValueError):
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect('equal')
    ax.invert_yaxis() # 座標系を合わせる
    
    # グリッドの描画
    for line in lines[3:]: # データ行から開始
        parts = line.strip().split(',')
        if len(parts) < 5: continue
        
        cell_type = parts[1] # Travel / Obstacle / Station
        x, y = int(parts[3]), int(parts[4])
        
        if cell_type == 'Obstacle':
            color = 'black'  # 壁
        elif 'Station' in cell_type or parts[2] != 'None':
            color = 'blue'   # ステーション（目標地点）
        else:
            color = 'white'  # 通路
            
        rect = patches.Rectangle((x, y), 1, 1, linewidth=0.5, edgecolor='gray', facecolor=color)
        ax.add_patch(rect)

    plt.title(title, fontsize=10)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def visualize_and_analyze_failures(csv_path, output_dir):
    """停止タイミングの分布と失敗率の分析"""
    if not os.path.exists(csv_path): return
    df_detail = pd.read_csv(csv_path)
    
    failed_steps = df_detail[df_detail['status'] != 'Success']['last_step'].dropna()
    
    fig = plt.figure(figsize=(10, 12))
    plt.subplots_adjust(hspace=0.4)

    # 停止ステップの分布
    ax1 = fig.add_subplot(2, 1, 1)
    if not failed_steps.empty:
        ax1.hist(failed_steps, bins=30, color='orange', edgecolor='black', alpha=0.7)
        ax1.set_title('Distribution of Stopping Steps (Failed Layouts Only)', fontweight='bold')
    else:
        ax1.text(0.5, 0.5, 'No Failed Layouts', ha='center')

    # 成功 vs 失敗の割合
    ax2 = fig.add_subplot(2, 1, 2)
    status_counts = df_detail['status'].apply(lambda x: 'Success' if x == 'Success' else 'Failed/Stopped').value_counts()
    ax2.pie(status_counts, labels=status_counts.index, autopct='%1.1f%%', colors=['#66b3ff','#ff9999'])
    ax2.set_title('Success vs Failure Ratio', fontweight='bold')

    plt.savefig(os.path.join(output_dir, 'failure_analysis_summary.png'))
    plt.close()

def visualize_weak_layouts(df, grid_dir, output_dir):
    """途中で止まった（弱い）レイアウトの可視化"""
    os.makedirs(output_dir, exist_ok=True)
    failed_df = df[df['status'] != 'Success'].copy()
    weak_tops = failed_df.sort_values('last_step').head(10)

    print(f"Visualizing top 10 weakest layouts...")
    for i, (idx, row) in enumerate(weak_tops.iterrows()):
        grid_file = row['grid_file']
        grid_path = os.path.join(grid_dir, grid_file if grid_file.endswith('.grid') else grid_file + '.grid')
        save_path = os.path.join(output_dir, f"weak_rank{i+1}_{grid_file}.png")
        title = f"Weak Rank {i+1}: {grid_file}\nStopped at {row['last_step']} steps"
        draw_grid_layout(grid_path, save_path, title)

def visualize_strong_layouts(df, grid_dir, output_dir):
    """完走し、かつタスク数が多い（強い）レイアウトの可視化"""
    os.makedirs(output_dir, exist_ok=True)
    success_df = df[df['status'] == 'Success'].copy()
    
    # 最も時間が長いタスク完了数のカラムを探す（例: tasks_5000）
    task_cols = [c for c in df.columns if c.startswith('tasks_')]
    if not task_cols: return
    max_task_col = task_cols[-1] 

    strong_tops = success_df.sort_values(max_task_col, ascending=False).head(10)

    print(f"Visualizing top 10 strongest layouts (based on {max_task_col})...")
    for i, (idx, row) in enumerate(strong_tops.iterrows()):
        grid_file = row['grid_file']
        grid_path = os.path.join(grid_dir, grid_file if grid_file.endswith('.grid') else grid_file + '.grid')
        save_path = os.path.join(output_dir, f"strong_rank{i+1}_{grid_file}.png")
        title = f"Strong Rank {i+1}: {grid_file}\nCompleted Tasks: {row[max_task_col]}"
        draw_grid_layout(grid_path, save_path, title)

if __name__ == "__main__":
    CSV_PATH = "out_detailed_analysis_23/grid_results.csv"
    GRID_DIR = "dataset/2_3fac"
    OUT_DIR = "out_detailed_analysis_23"
    
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        
        # 1. 全体分析
        visualize_and_analyze_failures(CSV_PATH, OUT_DIR)
        
        # 2. 弱い（すぐ止まる）レイアウト上位10個
        visualize_weak_layouts(df, GRID_DIR, os.path.join(OUT_DIR, "weak_layout_gallery"))
        
        # 3. 強い（完走＋高スコア）レイアウト上位10個
        visualize_strong_layouts(df, GRID_DIR, os.path.join(OUT_DIR, "strong_layout_gallery"))
        
        print("Visualization complete.")
    else:
        print(f"Error: {CSV_PATH} not found. Please run the simulation first.")