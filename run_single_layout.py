#!/usr/bin/env python3
import os
import sys
import argparse
import shutil
import subprocess
import csv

# Add workspace directory to python path to import evaluator
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    import src.evaluator as evaluator
except ImportError:
    print("Error: Could not import evaluator.py. Please make sure this script is run from the GA_python directory.")
    sys.exit(1)

def count_agents_from_scen(scen_path):
    if not os.path.exists(scen_path):
        return None
    try:
        with open(scen_path, 'r') as f:
            lines = f.readlines()
        count = 0
        for line in lines:
            line = line.strip()
            if not line or line.lower().startswith("version"):
                continue
            count += 1
        return count
    except Exception as e:
        print(f"Warning: Failed to count agents from scenario file: {e}")
        return None


def make_lllg_layout_info(grid_path, scen_path):
    """Convert the grid and scenario files to the layout structure LLLG expects."""
    with open(grid_path, 'r') as f:
        lines = f.readlines()

    if len(lines) < 3:
        raise ValueError(f"Invalid grid file: {grid_path}")
    width, height = map(int, lines[1].strip().split(','))
    obstacles = set()
    for row in csv.reader(lines[3:]):
        if len(row) >= 5 and row[1].strip() == "Obstacle":
            x, y = int(row[3]), int(row[4])
            obstacles.add((x, y))

    agents = []
    if scen_path:
        with open(scen_path, 'r') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 8 or parts[0].lower() == "version":
                    continue
                start_x, start_y = int(parts[4]), int(parts[5])
                goal_x, goal_y = int(parts[6]), int(parts[7])
                agents.append(((start_x, start_y), (goal_x, goal_y)))

    return {
        "obstacles": obstacles,
        "agents": agents,
        "grid_size": (width, height),
    }

def main():
    parser = argparse.ArgumentParser(description="Run RHCR simulation on a single layout (.grid or .map/.scen)")
    
    # Input files
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--grid", type=str,default="dataset/baselayout/layout_shuffled.grid", help="Path to the layout .grid file")
    group.add_argument("--map", type=str, help="Path to the layout .map file (requires --scen)")
    
    parser.add_argument("--scen", type=str, help="Path to the layout .scen file (required if --map is provided)")
    
    # Simulation settings
    parser.add_argument("--lifelong_exe", type=str, default="/home/suzlab/search/RHCR/lifelong",
                        help="Path to RHCR lifelong executable")
    parser.add_argument("--lllg_exe", type=str, default="/home/suzlab/search/lllg/build/main",
                        help="Path to the LLLG executable")
    parser.add_argument("--agents", type=int, default=None,
                        help="Number of agents (-k). If not specified, it will count the rows in the scenario file (default 10 if not found)")
    parser.add_argument("--solver", type=str, default="PBS", choices=["ECBS", "PBS", "WHCA", "LRA", "ASTAR", "LACAM3", "LLLG"],
                        help="MAPF solver (default: PBS)")
    parser.add_argument("--simulation_window", type=int, default=5, help="Simulation window (default: 5)")
    parser.add_argument("--planning_window", type=int, default=10, help="Planning window (default: 10)")
    parser.add_argument("--simulation_time", type=int, default=5100, help="Simulation time steps (default: 5100)")
    parser.add_argument("--target_step", type=int, default=5000, help="Target timestep to calculate completed tasks (default: 5000)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for simulation (default: 0)")
    parser.add_argument("--output_dir", type=str, default="out_single", help="Directory to save output files (paths.txt, tasks.txt, etc.)")
    parser.add_argument("--screen", type=int, default=1, choices=[0, 1], help="Screen output level of RHCR (0: minimal, 1: detailed)")
    parser.add_argument("--gif_interval", type=int, default=1, help="Interval of timesteps for generating GIF frames (default: 1 = every step)")
    

    args = parser.parse_args()

    # Integrity check
    if args.map and not args.scen:
        parser.error("--map requires --scen to be specified.")

    # Prepare output directories
    os.makedirs(args.output_dir, exist_ok=True)
    temp_dir = os.path.join(args.output_dir, "tmp_run")
    os.makedirs(temp_dir, exist_ok=True)

    grid_path = None
    scen_path = args.scen

    if args.grid:
        grid_path = os.path.abspath(args.grid)
        if not os.path.exists(grid_path):
            print(f"Error: Grid file not found at {grid_path}")
            sys.exit(1)
        # Attempt to find scen file with the same name for automatic agent detection
        if scen_path is None:
            potential_scen = grid_path.replace(".grid", ".scen")
            if os.path.exists(potential_scen):
                scen_path = potential_scen
                print(f"Found matching scenario file for agent detection: {scen_path}")
    else:
        # Dynamically generate grid file from map and scen
        map_abs = os.path.abspath(args.map)
        scen_abs = os.path.abspath(args.scen)
        if not os.path.exists(map_abs):
            print(f"Error: Map file not found at {map_abs}")
            sys.exit(1)
        if not os.path.exists(scen_abs):
            print(f"Error: Scenario file not found at {scen_abs}")
            sys.exit(1)
        
        grid_path = os.path.join(temp_dir, "temp_layout.grid")
        print(f"Converting {map_abs} and {scen_abs} to grid...")
        try:
            evaluator.convert_to_grid(map_abs, scen_abs, grid_path)
        except Exception as e:
            print(f"Error during grid conversion: {e}")
            sys.exit(1)

    # Determine agent count
    num_agents = args.agents
    if num_agents is None:
        if scen_path:
            num_agents = count_agents_from_scen(scen_path)
        if num_agents is None:
            num_agents = 10
            print(f"Could not determine agent count from scenario. Defaulting to {num_agents}.")
        else:
            print(f"Automatically detected {num_agents} agents from scenario file.")
    else:
        print(f"Using user-specified agent count: {num_agents}")

    if args.solver == "LLLG":
        if not os.path.isfile(args.lllg_exe):
            parser.error(f"LLLG executable not found: {args.lllg_exe}")
        if scen_path is None:
            parser.error("LLLG requires a scenario file to define task locations; provide --scen or use a matching .scen file.")

        try:
            layout_info = make_lllg_layout_info(grid_path, scen_path)
            lllg_evaluator = evaluator.LLLGEvaluator(
                lifelong_exe=args.lllg_exe,
                tmp_dir=temp_dir,
                solver="LLLG",
                num_agents=num_agents,
            )
            result = lllg_evaluator.evaluate(
                layout_info,
                individual_id="single_layout",
                target_step=args.target_step,
                save_paths_dir=args.output_dir,
            )
        except Exception as e:
            print(f"Error: LLLG evaluation failed: {e}")
            sys.exit(1)

        if result is None:
            print("Error: LLLG did not return a valid result.")
            sys.exit(1)

        result_lines = [
            "================ Simulation Results ================",
            f"Solver: LLLG",
            f"Completed Tasks (until step {args.target_step}): {result['completed_tasks']}",
            f"Total Runtime: {result['total_runtime']:.4f} seconds",
            "====================================================",
        ]
        result_path = os.path.join(args.output_dir, "result.txt")
        with open(result_path, 'w') as f:
            f.write("\n".join(result_lines) + "\n")
        print("\n" + "\n".join(result_lines))
        print(f"Results saved to: {result_path}")

        paths_copied = os.path.join(args.output_dir, "paths.txt")
        if os.path.exists(paths_copied):
            vis_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize", "visualize_grid_paths.py")
            vis_command = [
                sys.executable, vis_script,
                "--grid", grid_path,
                "--paths_file", paths_copied,
                "--output_dir", args.output_dir,
                "--gif_interval", str(args.gif_interval),
                "--layout-only",
            ]
            tasks_copied = os.path.join(args.output_dir, "tasks.txt")
            if os.path.exists(tasks_copied):
                vis_command.extend(["--tasks_file", tasks_copied])
            try:
                subprocess.run(vis_command, check=True)
            except Exception as e:
                print(f"Warning: Failed to run visualization: {e}")

        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass
        return

    # Build RHCR command
    output_results_dir = os.path.join(temp_dir, "results")
    if os.path.exists(output_results_dir):
        shutil.rmtree(output_results_dir)

    command = [
        args.lifelong_exe,
        "-m", grid_path,
        "-k", str(num_agents),
        "--scenario", "SORTING",
        "--simulation_window", str(args.simulation_window),
        "--planning_window", str(args.planning_window),
        "--solver", args.solver,
        "--seed", str(args.seed),
        "-o", output_results_dir,
        "--simulation_time", str(args.simulation_time),
        "-t", "3000",
        "--single_agent_solver", "ASTAR",
        "--rotation", "0",
        "--screen", str(args.screen),
    ]

    print("==================================================")
    print("Running RHCR simulation with the following command:")
    print(" ".join(command))
    print("==================================================")

    # Run execution
    try:
        if args.screen == 1:
            res = subprocess.run(command, check=True)
        else:
            res = subprocess.run(command, capture_output=True, text=True, errors='replace', check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error: RHCR failed with exit code {e.returncode}")
        if args.screen == 0:
            print("Stderr output:")
            print(e.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: Failed to run RHCR: {e}")
        sys.exit(1)

    # Parse results
    solver_csv = os.path.join(output_results_dir, "solver.csv")
    tasks_txt = os.path.join(output_results_dir, "tasks.txt")
    paths_txt = os.path.join(output_results_dir, "paths.txt")

    if not os.path.exists(solver_csv) or not os.path.exists(tasks_txt):
        print("Error: RHCR completed but expected output files (solver.csv/tasks.txt) were not generated.")
        sys.exit(1)

    # Calculate completed tasks within target_step
    completed_tasks = 0
    try:
        with open(tasks_txt, 'r') as f:
            lines = f.readlines()
        for line in lines[1:]:
            parts = [p for p in line.split(';') if p.strip()]
            for task_entry in parts[1:]:
                details = task_entry.split(',')
                if len(details) >= 2:
                    finish_time = int(details[1])
                    if 0 < finish_time <= args.target_step:
                        completed_tasks += 1
    except Exception as e:
        print(f"Warning: Failed to parse completed tasks: {e}")
        completed_tasks = None

    # Calculate runtime and cost
    total_runtime = 0.0
    total_cost = 0.0
    count = 0
    try:
        with open(solver_csv, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 7:
                    runtime = float(row[0])
                    cost = float(row[5])
                    total_runtime += runtime
                    total_cost += cost
                    count += 1
    except Exception as e:
        print(f"Warning: Failed to parse solver.csv: {e}")
        total_runtime, total_cost, count = None, None, None

    # Copy files to output directory
    print("\nSaving output files...")
    shutil.copy(tasks_txt, os.path.join(args.output_dir, "tasks.txt"))
    if os.path.exists(paths_txt):
        shutil.copy(paths_txt, os.path.join(args.output_dir, "paths.txt"))
        print(f"Saved paths to: {os.path.join(args.output_dir, 'paths.txt')}")
    shutil.copy(solver_csv, os.path.join(args.output_dir, "solver.csv"))
    print(f"Saved solver stats to: {os.path.join(args.output_dir, 'solver.csv')}")

    # Run visualization if paths.txt was generated
    paths_copied = os.path.join(args.output_dir, "paths.txt")
    if os.path.exists(paths_copied):
        print("\nGenerating visualizations (with paths and layout-only)...")
        vis_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize", "visualize_grid_paths.py")
        vis_command = [
            sys.executable, vis_script,
            "--grid", grid_path,
            "--paths_file", paths_copied,
            "--output_dir", args.output_dir,
            "--gif_interval", str(args.gif_interval),
            "--layout-only"  # Generate both path visualization and layout-only image
        ]
        tasks_copied = os.path.join(args.output_dir, "tasks.txt")
        if os.path.exists(tasks_copied):
            vis_command.extend(["--tasks_file", tasks_copied])
            
        try:
            subprocess.run(vis_command, check=True)
            print("Visualization complete!")
        except Exception as e:
            print(f"Warning: Failed to run visualization: {e}")

    # Cleanup temp dir
    try:
        shutil.rmtree(temp_dir)
    except Exception:
        pass

    # Print summary and save to file
    result_lines = []
    result_lines.append("================ Simulation Results ================")
    if completed_tasks is not None:
        result_lines.append(f"Completed Tasks (until step {args.target_step}): {completed_tasks}")
    if total_runtime is not None:
        result_lines.append(f"Total Runtime: {total_runtime:.4f} seconds (over {count} planning steps)")
        result_lines.append(f"Average Runtime per step: {(total_runtime/count):.4f} seconds" if count > 0 else "Average Runtime per step: N/A")
    if total_cost is not None:
        result_lines.append(f"Total Path Cost: {total_cost:.1f}")
    result_lines.append("====================================================")

    # Print to console
    print("\n" + "\n".join(result_lines))

    # Save to file
    result_path = os.path.join(args.output_dir, "result.txt")
    with open(result_path, 'w') as f:
        f.write("\n".join(result_lines) + "\n")
    print(f"Results saved to: {result_path}")

if __name__ == "__main__":
    main()
