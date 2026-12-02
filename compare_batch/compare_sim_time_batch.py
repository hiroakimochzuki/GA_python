#!/usr/bin/env python3
import os
import sys
import glob
import random
import argparse
import shutil
import subprocess
import csv
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

try:
    from tqdm import tqdm
    has_tqdm = True
except ImportError:
    has_tqdm = False

def run_single_simulation(task_args):
    grid_path, num_agents, solver, max_sim_time, check_times, lifelong_exe, time_limit, output_dir = task_args
    grid_name = os.path.splitext(os.path.basename(grid_path))[0]
    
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
    tasks_per_step = {t: np.nan for t in check_times}
    status = "Failed/No Data"
    
    try:
        # シミュレーション実行
        subprocess.run(command, capture_output=True, text=True, errors='replace', check=True, timeout=None)
        
        tasks_txt = os.path.join(temp_dir, "tasks.txt")
        paths_txt = os.path.join(temp_dir, "paths.txt")
        if os.path.exists(paths_txt):
            with open(paths_txt, 'r') as f:
                path_lines = f.readlines()
            for line in path_lines[1:]:
                for state in line.split(';'):
                    state = state.strip()
                    if not state:
                        continue
                    values = state.split(',')
                    if len(values) >= 3:
                        try:
                            last_step = max(last_step, int(values[2]))
                        except ValueError:
                            continue

        if os.path.exists(tasks_txt):
            with open(tasks_txt, 'r') as f:
                lines = f.readlines()
            
            # 各時間ポイントでのカウント用（一時的に0で初期化）
            temp_counts = {t: 0 for t in check_times}
            
            for line in lines[1:]:
                parts = [p for p in line.split(';') if p.strip()]
                for task_entry in parts[1:]:
                    details = task_entry.split(',')
                    if len(details) >= 2:
                        finish_time = int(details[1])
                        for t in check_times:
                            if 0 < finish_time <= t:
                                temp_counts[t] += 1
            
            # ステータス判定
            if last_step >= max_sim_time:
                status = "Success"
            else:
                status = f"Stopped at {last_step}"
            
            # 各チェックポイントで、その時間までシミュレーションが到達していた場合のみ数値を記録
            for t in check_times:
                if last_step >= t:
                    results[t] = temp_counts[t]
                    tasks_per_step[t] = temp_counts[t] / t if t > 0 else np.nan
                else:
                    results[t] = np.nan # その時間まで到達していない場合はデータなし
                    
    except Exception as e:
        status = f"Error: {type(e).__name__}"
        
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        
    return grid_name, status, last_step, results, tasks_per_step

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid_dir", type=str, default="dataset/2_3fac")
    parser.add_argument("--lifelong_exe", type=str, default="/home/suzlab/search/RHCR/lifelong")
    parser.add_argument("--num_samples", type=int, default=5000)
    parser.add_argument("--max_time", type=int, default=10100)
    parser.add_argument("--check_times", type=int, nargs="+", default=[10,20,30,40,50,60,70,80,90,100,200,300,400,500,600,700,800,900,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000])
    parser.add_argument("--agents", type=int, default=30)
    parser.add_argument("--solver", type=str, default="PBS")
    parser.add_argument("--time_limit", "-t", type=int, default=300)
    parser.add_argument("--output_dir", type=str, default="out_detailed_results_PBS")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    grid_files = sorted(glob.glob(os.path.join(args.grid_dir, "*.grid")))
    selected_grids = random.sample(grid_files, min(args.num_samples, len(grid_files)))
    
    tasks = [(g, args.agents, args.solver, args.max_time, args.check_times, args.lifelong_exe, args.time_limit, args.output_dir) for g in selected_grids]
    
    print(f"Starting {len(tasks)} simulations...")
    num_processes = args.processes if args.processes is not None else cpu_count()
    
    all_raw_results = []
    with Pool(processes=num_processes) as pool:
        if has_tqdm:
            all_raw_results = list(tqdm(pool.imap_unordered(run_single_simulation, tasks), total=len(tasks)))
        else:
            all_raw_results = list(pool.imap_unordered(run_single_simulation, tasks))

    # 詳細CSV保存
    detail_path = os.path.join(args.output_dir, 'grid_results.csv')
    with open(detail_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = (
            ['grid_file', 'status', 'last_step']
            + [f'tasks_{t}' for t in args.check_times]
            + [f'tasks_per_step_{t}' for t in args.check_times]
        )
        writer.writerow(header)
        for name, stat, last, res, rates in all_raw_results:
            writer.writerow(
                [name, stat, last]
                + [res[t] for t in args.check_times]
                + [rates[t] for t in args.check_times]
            )

    # サマリー集計
    summary_path = os.path.join(args.output_dir, 'batch_summary.csv')
    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'time_step', 'mean_tasks', 'std_tasks', 'mean_tasks_per_step',
            'std_tasks_per_step', 'valid_samples', 'total_samples', 'survival_rate'
        ])

        summary_rates = []
        
        print("\n" + "="*75)
        print(f"{'Time Step':<10} | {'Mean Tasks':<12} | {'Tasks/Step':<12} | {'Reached':<10} | {'Survival %'}")
        print("-" * 90)
        
        for t in args.check_times:
            # その時間(t)まで到達したデータのみを抽出
            valid_data = [
                res[t] for _, _, _, res, _ in all_raw_results
                if not np.isnan(res[t])
            ]
            valid_rates = [
                rates[t] for _, _, _, _, rates in all_raw_results
                if not np.isnan(rates[t])
            ]
            
            if valid_data:
                mean = np.mean(valid_data)
                std = np.std(valid_data)
                mean_rate = np.mean(valid_rates)
                std_rate = np.std(valid_rates)
                count = len(valid_data)
                survival = (count / len(tasks)) * 100
                writer.writerow([
                    t, mean, std, mean_rate, std_rate, count, len(tasks),
                    f"{survival:.1f}%"
                ])
                summary_rates.append((t, mean_rate, std_rate))
                print(f"{t:<10} | {mean:<12.2f} | {mean_rate:<12.4f} | {count:<10} | {survival:.1f}%")
            else:
                writer.writerow([t, 0, 0, 0, 0, 0, len(tasks), "0%"])
        print("="*90)

    # Visualize mean completed tasks per timestep among runs that reached each checkpoint.
    if summary_rates:
        times, mean_rates, std_rates = zip(*summary_rates)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.errorbar(times, mean_rates, yerr=std_rates, marker='o', capsize=3)
        ax.set_xlabel("Simulation Time Step")
        ax.set_ylabel("Completed Tasks per Step")
        ax.set_title("Mean Task Completion Rate by Simulation Time")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        plot_path = os.path.join(args.output_dir, 'tasks_per_step.png')
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved task-rate plot: {plot_path}")

    print(f"\nSaved detailed log: {detail_path}")
    print(f"Saved summary: {summary_path}")

if __name__ == "__main__":
    main()