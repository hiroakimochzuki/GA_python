#!/usr/bin/env python3
import os
import sys
import glob
import argparse
import shutil
import subprocess
import csv
import numpy as np
from multiprocessing import Pool, cpu_count

try:
    from tqdm import tqdm
    has_tqdm = True
except ImportError:
    has_tqdm = False

def run_single_simulation(task_args):
    grid_path, num_agents, solver, max_sim_time, check_times, lifelong_exe, time_limit, output_dir = task_args
    grid_name = os.path.splitext(os.path.basename(grid_path))[0]
    
    # プロセスIDを含めた一時ディレクトリで競合を防止
    temp_dir = os.path.join(output_dir, f"tmp_{grid_name}_{os.getpid()}")
    os.makedirs(temp_dir, exist_ok=True)
    
    command = [
        lifelong_exe, "-m", grid_path, "-k", str(num_agents),
        "--scenario", "SORTING", "--simulation_window", "5", "--planning_window", "10",
        "--solver", solver, "--seed", "0", "-o", temp_dir,
        "--simulation_time", str(max_sim_time), "-t", str(time_limit),
        "--single_agent_solver", "ASTAR", "--rotation", "0", "--screen", "0"
    ]
    
    last_step = 0
    results = {t: np.nan for t in check_times}
    status = "Failed/No Data"
    
    try:
        # シミュレーション実行
        subprocess.run(command, capture_output=True, text=True, errors='replace', check=True, timeout=None)
        
        tasks_txt = os.path.join(temp_dir, "tasks.txt")
        if os.path.exists(tasks_txt):
            with open(tasks_txt, 'r') as f:
                lines = f.readlines()
            
            temp_counts = {t: 0 for t in check_times}
            
            for line in lines[1:]:
                parts = [p for p in line.split(';') if p.strip()]
                for task_entry in parts[1:]:
                    details = task_entry.split(',')
                    if len(details) >= 2:
                        finish_time = int(details[1])
                        last_step = max(last_step, finish_time)
                        for t in check_times:
                            if 0 < finish_time <= t:
                                temp_counts[t] += 1
            
            # ステータス判定
            if last_step >= max_sim_time:
                status = "Success"
            else:
                status = f"Stopped at {last_step}"
            
            # 各チェックポイントまで到達していた場合のみ記録
            for t in check_times:
                if last_step >= t:
                    results[t] = temp_counts[t]
                    
    except Exception as e:
        status = f"Error: {type(e).__name__}"
        
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        
    return grid_name, status, last_step, results

def main():
    parser = argparse.ArgumentParser(description="Simulation analysis for first 1000 grids in alphabetical order")
    parser.add_argument("--grid_dir", type=str, default="dataset/task", help="Directory containing .grid files")
    parser.add_argument("--lifelong_exe", type=str, default="/home/suzlab/search/RHCR/lifelong")
    parser.add_argument("--max_time", type=int, default=5000)
    parser.add_argument("--check_times", type=int, nargs="+", default=[100, 200, 500, 1000, 5000])
    parser.add_argument("--agents", type=int, default=10)
    parser.add_argument("--solver", type=str, default="ECBS")
    parser.add_argument("--time_limit", "-t", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="out_first_1000_analysis")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # フォルダ内の全ての.gridファイルを取得し、名前順にソート
    all_grid_files = sorted(glob.glob(os.path.join(args.grid_dir, "*.grid")))
    
    # 名前順に先頭1000個を選択
    selected_grids = all_grid_files[:1000]
    total_files = len(selected_grids)
    
    if total_files == 0:
        print(f"Error: No .grid files found in {args.grid_dir}")
        sys.exit(1)
        
    print(f"Found {len(all_grid_files)} files total. Processing the first {total_files} grids in alphabetical order.")
    
    tasks = [(g, args.agents, args.solver, args.max_time, args.check_times, args.lifelong_exe, args.time_limit, args.output_dir) for g in selected_grids]
    
    num_processes = args.processes if args.processes is not None else cpu_count()
    print(f"Using {num_processes} parallel processes.")
    
    all_raw_results = []
    with Pool(processes=num_processes) as pool:
        if has_tqdm:
            all_raw_results = list(tqdm(pool.imap_unordered(run_single_simulation, tasks), total=total_files, desc="Processing 1000 Grids"))
        else:
            for i, res in enumerate(pool.imap_unordered(run_single_simulation, tasks)):
                all_raw_results.append(res)
                if (i + 1) % 10 == 0:
                    print(f"Progress: {i + 1}/{total_files} grids completed.")

    # 詳細CSV保存
    detail_path = os.path.join(args.output_dir, 'grid_results_1000.csv')
    with open(detail_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['grid_file', 'status', 'last_step'] + [f'tasks_{t}' for t in args.check_times]
        writer.writerow(header)
        # ソートして保存（imap_unorderedなので順不同で返ってくるため）
        all_raw_results.sort(key=lambda x: x[0])
        for name, stat, last, res in all_raw_results:
            writer.writerow([name, stat, last] + [res[t] for t in args.check_times])

    # サマリー集計
    summary_path = os.path.join(args.output_dir, 'batch_summary_1000.csv')
    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_step', 'mean_tasks', 'std_dev', 'valid_samples', 'total_samples', 'survival_rate'])
        
        print("\n" + "="*80)
        print(f"{'Time Step':<10} | {'Mean Tasks':<12} | {'Std Dev':<10} | {'Survival %'} (Reached/Total)")
        print("-" * 80)
        
        for t in args.check_times:
            valid_data = [res[t] for _, _, _, res in all_raw_results if not np.isnan(res[t])]
            
            if valid_data:
                mean = np.mean(valid_data)
                std = np.std(valid_data)
                reached_count = len(valid_data)
                survival = (reached_count / total_files) * 100
                writer.writerow([t, mean, std, reached_count, total_files, f"{survival:.2f}%"])
                print(f"{t:<10} | {mean:<12.2f} | {std:<10.2f} | {survival:>6.2f}% ({reached_count}/{total_files})")
            else:
                writer.writerow([t, 0, 0, 0, total_files, "0.00%"])
        print("="*80)

    print(f"\nProcessing complete (Top 1000 alphabetically).")
    print(f"Results: {detail_path}")
    print(f"Summary: {summary_path}")

if __name__ == "__main__":
    main()