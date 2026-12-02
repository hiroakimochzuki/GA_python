import os
import math
import shutil
import subprocess
import csv

def save_map_file(obstacles, grid_size, map_path):
    max_x, max_y = grid_size
    with open(map_path, 'w') as f:
        f.write("type octile\n")
        f.write(f"height {max_x}\n")
        f.write(f"width {max_y}\n")
        f.write("map\n")
        for x in range(max_x):
            row_chars = []
            for y in range(max_y):
                if (x, y) in obstacles:
                    row_chars.append('@')
                else:
                    row_chars.append('.')
            f.write("".join(row_chars) + "\n")

def save_scenario_file(agents, map_basename, grid_size, scen_path):
    max_x, max_y = grid_size
    with open(scen_path, 'w') as f:
        f.write("version 1\n")
        for idx, (src, dst) in enumerate(agents):
            start_x, start_y = src[1], src[0]
            goal_x, goal_y = dst[1], dst[0]
            f.write(f"{idx}\t{map_basename}\t{max_y}\t{max_x}\t{start_x}\t{start_y}\t{goal_x}\t{goal_y}\t0.0\n")

def convert_to_grid(map_path, scen_path, grid_path, allow=None):
    """allow: optional (rows, cols, 4) bool array of allowed moves N, W, S, E
    out of each cell (one-way aisles, src/direction.py); a forbidden move gets
    weight inf. Without it every move to a free neighbour is allowed."""
    with open(map_path, 'r') as f:
        lines = f.readlines()
    height = int(lines[1].split()[1])
    width = int(lines[2].split()[1])
    map_data = [list(line.strip()) for line in lines[4:]]

    special_nodes = {}
    if os.path.exists(scen_path):
        with open(scen_path, 'r') as f:
            scen_lines = f.readlines()[1:]
            for i, line in enumerate(scen_lines):
                parts = line.split()
                if len(parts) < 9:
                    continue
                sx, sy = int(parts[4]), int(parts[5])
                gx, gy = int(parts[6]), int(parts[7])
                
                if (sx, sy) not in special_nodes:
                    special_nodes[(sx, sy)] = {"type": "Induct", "station": 1000 + i}
                if (gx, gy) not in special_nodes:
                    special_nodes[(gx, gy)] = {"type": "Eject", "station": 2000 + i}

    with open(grid_path, 'w') as f:
        f.write("Grid size (x, y)\n")
        f.write(f"{width},{height}\n")
        f.write("id,type,station,x,y,weight_to_NORTH,weight_to_WEST,weight_to_SOUTH,weight_to_EAST,weight_for_WAIT\n")

        node_id = 0
        for y in range(height):
            for x in range(width):
                char = map_data[y][x]
                is_obstacle = (char == '@')
                node_type = "Obstacle" if is_obstacle else "Travel"
                station_val = "None"

                if not is_obstacle and (x, y) in special_nodes:
                    node_type = special_nodes[(x, y)]["type"]
                    station_val = str(special_nodes[(x, y)]["station"])
                
                w = {"N": "inf", "W": "inf", "S": "inf", "E": "inf"}
                if not is_obstacle:
                    if y > 0 and map_data[y-1][x] == '.': w["N"] = "1"
                    if x > 0 and map_data[y][x-1] == '.': w["W"] = "1"
                    if y < height - 1 and map_data[y+1][x] == '.': w["S"] = "1"
                    if x < width - 1 and map_data[y][x+1] == '.': w["E"] = "1"
                    if allow is not None:
                        for k, d in enumerate("NWSE"):
                            if not allow[y][x][k]:
                                w[d] = "inf"

                f.write(f"{node_id},{node_type},{station_val},{x},{y},{w['N']},{w['W']},{w['S']},{w['E']},1\n")
                node_id += 1

class RHCREvaluator:
    def __init__(self, lifelong_exe="/home/suzlab/search/RHCR/lifelong", tmp_dir="/home/suzlab/search/GA_python/tmp", solver=None, num_agents=None, stop_on_majority_wait=False, seed=0, timeout=300):
        self.lifelong_exe = lifelong_exe
        self.tmp_dir = os.path.abspath(tmp_dir)
        self.solver = solver
        self.num_agents = num_agents
        self.stop_on_majority_wait = stop_on_majority_wait
        self.seed = seed
        self.timeout = timeout
        os.makedirs(self.tmp_dir, exist_ok=True)

    def evaluate(self, layout_info, individual_id, target_step, save_paths_dir=None, solver_override=None, seed=None, checkpoints=None,
                 heatmaps=False):
        """Run RHCR for target_step steps.

        checkpoints: optional list of earlier timesteps; the result then also
        holds 'completed_tasks_at' = {step: tasks finished by that step}.
        heatmaps: the result also holds 'heatmaps' = (path, stay), the Stage 1
        labels of this run in the orientation of the model input image
        (src/heatmap_labels.py), or None if paths.txt is missing.
        """
        map_basename = f"{individual_id}.map"
        map_path = os.path.join(self.tmp_dir, map_basename)
        scen_path = os.path.join(self.tmp_dir, f"{individual_id}.scen")
        grid_path = os.path.join(self.tmp_dir, f"{individual_id}.grid")
        output_folder = os.path.join(self.tmp_dir, f"results_{individual_id}")
        # RHCR caches its heuristic table as <grid without .grid>_heuristics_table.txt
        # and loads it on the next run with the same grid name. A loaded table
        # gives a different run from a freshly computed one (same seed: T00005 at
        # 10 agents, 727 vs 791 tasks; checked 2026-11-08), so remove it before
        # and after every run: each run then matches a first run of that layout.
        heuristic_tables = [grid_path[:-len(".grid")] + suffix
                            for suffix in ("_heuristics_table.txt", "_rotation_heuristics_table.txt")]
        for table in heuristic_tables:
            if os.path.exists(table):
                os.remove(table)

        save_map_file(layout_info['obstacles'], layout_info['grid_size'], map_path)
        save_scenario_file(layout_info['agents'], map_basename, layout_info['grid_size'], scen_path)
        
        if layout_info.get('grid_file'):
            # An existing RHCR grid (e.g. the CNN training layouts): use it as is,
            # so the station ids, and hence RHCR's random task draws, match it
            shutil.copyfile(layout_info['grid_file'], grid_path)
        else:
            convert_to_grid(map_path, scen_path, grid_path, allow=layout_info.get('allow'))
        
        solver_to_use = solver_override if solver_override else self.solver
        seed_to_use = self.seed if seed is None else seed

        command = [
            self.lifelong_exe,
            "-m", grid_path,
            "-k", str(self.num_agents),
            "--scenario", "SORTING",
            "--simulation_window", "5",
            "--planning_window", "10",
            "--solver", solver_to_use,
            "--seed", str(seed_to_use),
            "-o", output_folder,
            "--simulation_time", str(target_step),
            # "--simulation_time", "5100", 
            "-t", "300",
            "--single_agent_solver", "ASTAR",
            "--rotation", "0",
            "--screen", "0",
        ]
        if self.stop_on_majority_wait:
            command.append("--stop_on_majority_wait")
        
        if os.path.exists(output_folder):
            shutil.rmtree(output_folder)
            
        # Wall-clock limit for the whole simulation (seconds)
        timeout_val = self.timeout

        try:
            res = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=timeout_val)
            if res.returncode != 0:
                # Show only the last few lines of stdout to avoid flooding the console
                stdout_lines = res.stdout.strip().split('\n') if res.stdout else []
                tail = '\n'.join(stdout_lines[-3:]) if stdout_lines else '(empty)'
                print(f"[-] Subprocess failed (rc={res.returncode}): ...{tail}")
                if res.stderr and res.stderr.strip():
                    print(f"[-] stderr: {res.stderr.strip()}")
                return None
        except subprocess.TimeoutExpired:
            print(f"[-] RHCR Subprocess timed out after {timeout_val}s. Returning None for penalty evaluation.")
            return None
        except Exception as e:
            print(f"[-] Subprocess failed with exception: {e}")
            return None
            
        solver_csv = os.path.join(output_folder, "solver.csv")
        tasks_txt = os.path.join(output_folder, "tasks.txt")
        paths_txt = os.path.join(output_folder, "paths.txt")
        
        if not os.path.exists(solver_csv) or not os.path.exists(tasks_txt):
            return None
            
        checkpoints = sorted(set(checkpoints or []))
        try:
            with open(tasks_txt, 'r') as f:
                lines = f.readlines()
            completed_tasks = 0
            completed_at = {c: 0 for c in checkpoints}
            for line in lines[1:]:
                parts = [p for p in line.split(';') if p.strip()]
                for task_entry in parts[1:]:
                    details = task_entry.split(',')
                    if len(details) >= 2:
                        finish_time = int(details[1])
                        if 0 < finish_time <= target_step:
                            completed_tasks += 1
                        for c in checkpoints:
                            if 0 < finish_time <= c:
                                completed_at[c] += 1
        except Exception:
            return None
            
        try:
            total_runtime = 0.0
            total_cost = 0.0
            count = 0
            with open(solver_csv, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 7:
                        runtime = float(row[0])
                        cost = float(row[5])
                        total_runtime += runtime
                        total_cost += cost
                        count += 1
        except Exception:
            return None
            
        run_heatmaps = None
        if heatmaps and os.path.exists(paths_txt):
            from .heatmap_labels import heatmaps_from_run, orient_to_input
            try:
                run_heatmaps = orient_to_input(heatmaps_from_run(paths_txt, grid_path), grid_path,
                                               layout_info['obstacles'])
            except Exception as e:
                print(f"Warning: Failed to build heatmaps from {paths_txt}: {e}")

        # Copy solver.csv, tasks.txt and paths.txt to output directory if requested
        if save_paths_dir is not None:
            try:
                os.makedirs(save_paths_dir, exist_ok=True)
                if os.path.exists(solver_csv):
                    shutil.copy(solver_csv, os.path.join(save_paths_dir, "solver.csv"))
                if os.path.exists(paths_txt):
                    shutil.copy(paths_txt, os.path.join(save_paths_dir, "paths.txt"))
                if os.path.exists(tasks_txt):
                    shutil.copy(tasks_txt, os.path.join(save_paths_dir, "tasks.txt"))
            except Exception as e:
                print(f"Warning: Failed to copy simulation files: {e}")
            
        try:
            os.remove(map_path)
            os.remove(scen_path)
            os.remove(grid_path)
            shutil.rmtree(output_folder)
        except Exception:
            pass
        for table in heuristic_tables:
            if os.path.exists(table):
                os.remove(table)

        result = {
            'completed_tasks': completed_tasks,
            'total_runtime': total_runtime,
            'total_cost': total_cost,
            'count': count
        }
        if checkpoints:
            result['completed_tasks_at'] = completed_at
        if heatmaps:
            result['heatmaps'] = run_heatmaps
        return result

class LLLGEvaluator:
    def __init__(self, lifelong_exe="/home/suzlab/search/lllg/build/main", tmp_dir="/home/suzlab/search/GA_python/tmp", solver=None, num_agents=None):
        self.lifelong_exe = lifelong_exe
        self.tmp_dir = os.path.abspath(tmp_dir)
        self.solver = solver  # Not really used for LLLG but kept for compatibility
        self.num_agents = num_agents
        os.makedirs(self.tmp_dir, exist_ok=True)
        
    def evaluate(self, layout_info, individual_id, target_step, save_paths_dir=None, solver_override=None):
        map_basename = f"{individual_id}.map"
        map_path = os.path.join(self.tmp_dir, map_basename)
        scen_path = os.path.join(self.tmp_dir, f"{individual_id}.scen")
        output_txt = os.path.join(self.tmp_dir, f"results_{individual_id}.txt")
        
        save_map_file(layout_info['obstacles'], layout_info['grid_size'], map_path)
        
        max_x, max_y = layout_info['grid_size']
        obstacles = layout_info['obstacles']
        flows = layout_info['agents']
        induct_locs = list({pair[0] for pair in flows}) if flows else []
        eject_locs = list({pair[1] for pair in flows}) if flows else []

        free_locs = []
        for r in range(max_x):
            for c in range(max_y):
                if (r, c) not in obstacles:
                    free_locs.append((r, c))
                    
        import random
        starts = random.sample(free_locs, min(self.num_agents, len(free_locs)))
        if len(starts) < self.num_agents:
            starts += [starts[-1]] * (self.num_agents - len(starts))
            
        with open(scen_path, 'w') as f:
            f.write("version 1\n")
            for idx in range(self.num_agents):
                start_r, start_c = starts[idx]
                s_x, s_y = start_c, start_r
                
                agent_goals = []
                for _ in range(1000):
                    if induct_locs and eject_locs:
                        induct = random.choice(induct_locs)
                        eject = random.choice(eject_locs)
                        agent_goals.extend([induct[1], induct[0], eject[1], eject[0]])
                    elif flows:
                        flow = random.choice(flows)
                        agent_goals.extend([flow[0][1], flow[0][0], flow[1][1], flow[1][0]])
                if not agent_goals:
                    agent_goals = [s_x, s_y]
                    
                g_x, g_y = agent_goals[0], agent_goals[1]
                extra = "\t".join(map(str, agent_goals[2:]))
                if extra:
                    f.write(f"{idx}\t{map_basename}\t{max_y}\t{max_x}\t{s_x}\t{s_y}\t{g_x}\t{g_y}\t0.0\t{extra}\n")
                else:
                    f.write(f"{idx}\t{map_basename}\t{max_y}\t{max_x}\t{s_x}\t{s_y}\t{g_x}\t{g_y}\t0.0\n")
        
        command = [
            self.lifelong_exe,
            "-i", scen_path,
            "-m", map_path,
            "-N", str(self.num_agents),
            "--lifelong",
            "--lg",
            "--lg_window", "10",
            "--lacam_horizon", "5",
            "-t", "5.0",
            "-S", str(target_step),
            "-o", output_txt
        ]
        
        # Compute dynamic timeout with a strict upper cap (e.g. 180s) to avoid long hangs on deadlocks
        timeout_val = 300
        # min(300, int(target_step * 2) + 30)
            
        try:
            res = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=timeout_val)
            if res.returncode != 0:
                print(f"[-] LLLG Subprocess failed with returncode {res.returncode}")
                print(f"[-] stdout: {res.stdout}")
                print(f"[-] stderr: {res.stderr}")
                return None
        except subprocess.TimeoutExpired:
            print(f"[-] LLLG Subprocess timed out after {timeout_val}s. Returning None for penalty evaluation.")
            return None
        except Exception as e:
            print(f"[-] LLLG Subprocess failed with exception: {e}")
            return None
            
        if not os.path.exists(output_txt):
            return None
            
        completed_tasks = 0
        total_runtime = 0.0
        try:
            with open(output_txt, 'r') as f:
                for line in f:
                    if line.startswith("total_completed_tasks="):
                        completed_tasks = int(line.strip().split('=')[1])
                    elif line.startswith("comp_time="):
                        total_runtime = float(line.strip().split('=')[1])
        except Exception:
            return None
            
        if save_paths_dir is not None:
            import re
            grid_w, grid_h = layout_info['grid_size'] # max_x, max_y
            
            paths_by_agent = [[] for _ in range(self.num_agents)]
            tasks_by_agent = [[] for _ in range(self.num_agents)]
            
            mode = None
            try:
                with open(output_txt, 'r') as f:
                    prev_goals = None
                    for line in f:
                        line = line.strip()
                        if line == "goals=":
                            mode = "goals"
                            continue
                        elif line == "solution=":
                            mode = "solution"
                            continue
                        elif not line:
                            mode = None
                            continue
                            
                        if mode == "goals":
                            parts = line.split(':', 1)
                            if len(parts) == 2:
                                t = int(parts[0])
                                matches = re.findall(r'\((\d+),(\d+)\)', parts[1])
                                current_goals = [(int(x), int(y)) for x, y in matches]
                                
                                if prev_goals is None:
                                    prev_goals = current_goals
                                else:
                                    for a_idx in range(len(current_goals)):
                                        if a_idx < len(prev_goals) and a_idx < self.num_agents:
                                            if current_goals[a_idx] != prev_goals[a_idx]:
                                                cg_x, cg_y = prev_goals[a_idx]
                                                loc = cg_y * grid_h + cg_x
                                                tasks_by_agent[a_idx].append(f"{loc},{t-1}")
                                    prev_goals = current_goals

                        elif mode == "solution":
                            parts = line.split(':', 1)
                            if len(parts) == 2:
                                t = int(parts[0])
                                matches = re.findall(r'\((\d+),(\d+)\)', parts[1])
                                for a_idx, (px_s, py_s) in enumerate(matches):
                                    if a_idx < self.num_agents:
                                        px, py = int(px_s), int(py_s)
                                        loc = py * grid_h + px
                                        paths_by_agent[a_idx].append(f"{loc},{t},0")
                                        
                if prev_goals:
                    for a_idx in range(min(len(prev_goals), self.num_agents)):
                        cg_x, cg_y = prev_goals[a_idx]
                        loc = cg_y * grid_h + cg_x
                        tasks_by_agent[a_idx].append(f"{loc},-1")
                        
                os.makedirs(save_paths_dir, exist_ok=True)
                with open(os.path.join(save_paths_dir, "paths.txt"), 'w') as f_paths:
                    f_paths.write(f"{self.num_agents}\n")
                    for a_idx in range(self.num_agents):
                        f_paths.write(";".join(paths_by_agent[a_idx]) + ";\n")
                        
                with open(os.path.join(save_paths_dir, "tasks.txt"), 'w') as f_tasks:
                    f_tasks.write(f"{self.num_agents}\n")
                    for a_idx in range(self.num_agents):
                        f_tasks.write(";".join(tasks_by_agent[a_idx]) + ";\n")
            except Exception as e:
                print(f"Warning: Failed to parse LLLG output for paths/tasks: {e}")
            
        try:
            os.remove(map_path)
            os.remove(scen_path)
            if os.path.exists(output_txt):
                os.remove(output_txt)
        except Exception:
            pass
            
        return {
            'completed_tasks': completed_tasks,
            'total_runtime': total_runtime,
            'total_cost': total_runtime,
            'count': 1
        }

