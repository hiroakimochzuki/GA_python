#!/usr/bin/env python3
import os
import sys
import argparse
import shutil
import subprocess
import csv
import matplotlib.pyplot as plt

def count_agents_from_scen(scen_path):
    if not scen_path or not os.path.exists(scen_path):
        return None
    try:
        with open(scen_path, 'r') as f:
            lines = f.readlines()
        count = 0
        for line in lines:
            line = line.strip()
            if not line or line.startswith("version"):
                continue
            count += 1
        return count
    except Exception as e:
        print(f"Warning: Failed to count agents from scenario file: {e}")
        return None

def run_simulation(lifelong_exe, grid_path, num_agents, solver, sim_time, output_dir):
    temp_results_dir = os.path.join(output_dir, f"tmp_sim_{sim_time}")
    if os.path.exists(temp_results_dir):
        shutil.rmtree(temp_results_dir)
    os.makedirs(temp_results_dir, exist_ok=True)
    
    command = [
        lifelong_exe,
        "-m", grid_path,
        "-k", str(num_agents),
        "--scenario", "SORTING",
        "--simulation_window", "5",
        "--planning_window", "10",
        "--solver", solver,
        "--seed", "0",
        "-o", temp_results_dir,
        "--simulation_time", str(sim_time),
        "-t", "30",
        "--single_agent_solver", "ASTAR",
        "--rotation", "0",
        "--screen", "0"
    ]
    
    print(f"Running simulation with --simulation_time {sim_time}...")
    try:
        # Run with a generous timeout just in case (e.g. 5000 timesteps might take a bit of time)
        timeout_val = max(60, int(sim_time * 0.2))
        subprocess.run(command, capture_output=True, text=True, errors='replace', check=True, timeout=timeout_val)
    except subprocess.TimeoutExpired:
        print(f"Error: Simulation for time {sim_time} timed out.")
        return None
    except subprocess.CalledProcessError as e:
        print(f"Error running simulation for time {sim_time}: {e}")
        if e.stderr:
            print(f"Stderr: {e.stderr}")
        return None
    
    tasks_txt = os.path.join(temp_results_dir, "tasks.txt")
    if not os.path.exists(tasks_txt):
        print(f"Error: Expected output tasks.txt not found for simulation time {sim_time}")
        return None
        
    completed_tasks = 0
    try:
        with open(tasks_txt, 'r') as f:
            lines = f.readlines()
        # Parse the lifelong task format
        for line in lines[1:]:
            parts = [p for p in line.split(';') if p.strip()]
            for task_entry in parts[1:]:
                details = task_entry.split(',')
                if len(details) >= 2:
                    finish_time = int(details[1])
                    if 0 < finish_time <= sim_time:
                        completed_tasks += 1
    except Exception as e:
        print(f"Error parsing tasks.txt for time {sim_time}: {e}")
        return None
        
    # Cleanup temp directory
    try:
        shutil.rmtree(temp_results_dir)
    except Exception:
        pass
        
    return completed_tasks

def generate_plot(times, rates, counts, output_dir):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color = '#1f77b4'
    ax1.set_xlabel('Simulation Time (steps)', fontweight='bold')
    ax1.set_ylabel('Completed Tasks Count', color=color, fontweight='bold')
    bars = ax1.bar([str(t) for t in times], counts, color=color, alpha=0.6, width=0.4, label='Tasks Count')
    ax1.tick_params(axis='y', labelcolor=color)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax2 = ax1.twinx()  
    color = '#ff7f0e'
    ax2.set_ylabel('Tasks Completed per Timestep', color=color, fontweight='bold')
    line = ax2.plot([str(t) for t in times], rates, color=color, marker='o', linewidth=2.5, markersize=8, label='Rate (tasks/step)')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Add rate values next to markers
    for i, txt in enumerate(rates):
        ax2.annotate(f'{txt:.4f}', (i, rates[i]), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold', color=color)
        
    plt.title('Simulation Time vs Task Completion Rate Comparison', fontsize=14, fontweight='bold', pad=15)
    fig.tight_layout()  
    
    plot_path = os.path.join(output_dir, 'simulation_time_comparison.png')
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Comparison plot saved to: {plot_path}")

def main():
    parser = argparse.ArgumentParser(description="Compare task completion rate for different simulation times on a single layout.")
    parser.add_argument("--grid", type=str, default="dataset/baselayout/layout_sequential.grid",
                        help="Path to the layout .grid file")
    parser.add_argument("--lifelong_exe", type=str, default="/home/suzlab/search/RHCR/lifelong",
                        help="Path to RHCR lifelong executable")
    parser.add_argument("--agents", type=int, default=None,
                        help="Number of agents. If not specified, counted from scen if available (default 10)")
    parser.add_argument("--solver", type=str, default="ECBS", choices=["ECBS", "PBS", "WHCA", "LRA"],
                        help="MAPF solver (default: ECBS)")
    parser.add_argument("--output_dir", type=str, default="out_compare",
                        help="Directory to save the output comparison results")
                        
    args = parser.parse_args()
    
    if not os.path.exists(args.grid):
        print(f"Error: Grid file not found at {args.grid}")
        sys.exit(1)
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Try to find corresponding scen file for automatic agent counting
    scen_path = args.grid.replace(".grid", ".scen")
    num_agents = args.agents
    if num_agents is None:
        num_agents = count_agents_from_scen(scen_path)
        if num_agents is None:
            num_agents = 10
            print(f"Could not determine agent count automatically. Defaulting to {num_agents}.")
        else:
            print(f"Automatically detected {num_agents} agents from scenario file: {scen_path}")
    else:
        print(f"Using specified agent count: {num_agents}")
        
    simulation_times = [100, 200, 500, 1000, 5000]
    results = []
    
    print("==================================================")
    print(f"Comparing layout: {args.grid}")
    print(f"Solver:           {args.solver}")
    print(f"Agents:           {num_agents}")
    print("==================================================")
    
    for sim_time in simulation_times:
        completed = run_simulation(args.lifelong_exe, args.grid, num_agents, args.solver, sim_time, args.output_dir)
        if completed is not None:
            rate = completed / sim_time
            results.append({
                'simulation_time': sim_time,
                'completed_tasks': completed,
                'tasks_per_timestep': rate
            })
            print(f"  -> Completed: {completed} tasks, Rate: {rate:.4f} tasks/step")
        else:
            print(f"  -> Simulation failed or timed out for time {sim_time}.")
            
    if not results:
        print("Error: All simulations failed.")
        sys.exit(1)
        
    # Write to CSV
    csv_path = os.path.join(args.output_dir, 'comparison_results.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = ['simulation_time', 'completed_tasks', 'tasks_per_timestep']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            writer.writerow(res)
            
    print(f"\nSaved CSV results to: {csv_path}")
    
    # Print Markdown style table to stdout
    print("\n================== Comparison Summary ==================")
    print("| Simulation Time (steps) | Completed Tasks | Tasks / Step |")
    print("|-------------------------|-----------------|--------------|")
    for res in results:
        print(f"| {res['simulation_time']:<23} | {res['completed_tasks']:<15} | {res['tasks_per_timestep']:<12.4f} |")
    print("========================================================")
    
    # Generate Matplotlib chart
    times = [r['simulation_time'] for r in results]
    rates = [r['tasks_per_timestep'] for r in results]
    counts = [r['completed_tasks'] for r in results]
    
    try:
        generate_plot(times, rates, counts, args.output_dir)
    except Exception as e:
        print(f"Warning: Could not generate comparison plot: {e}")

if __name__ == "__main__":
    main()
