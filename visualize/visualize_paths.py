import os
import argparse
import math
import shutil
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import src.facility as facility
import src.discrete as discrete
import src.mapf_problem as mapf_problem

def parse_paths_file(paths_file, width):
    if not os.path.exists(paths_file):
        print(f"Error: Paths file {paths_file} not found.")
        return None
        
    with open(paths_file, 'r') as f:
        lines = f.readlines()
        
    if not lines:
        return None
        
    num_agents = int(lines[0].strip())
    paths = []
    
    for i in range(1, min(num_agents + 1, len(lines))):
        line = lines[i].strip()
        if not line:
            paths.append([])
            continue
            
        states_str = [s for s in line.split(';') if s.strip()]
        agent_path = []
        for s_str in states_str:
            parts = s_str.split(',')
            if len(parts) >= 3:
                loc = int(parts[0])
                # Decode node_id to grid (orig_x, orig_y)
                orig_y = loc % width
                orig_x = loc // width
                agent_path.append((orig_x, orig_y))
        paths.append(agent_path)
        
    return paths

def parse_tasks_file(tasks_file, width):
    if not os.path.exists(tasks_file):
        print(f"Warning: Tasks file {tasks_file} not found. Destinations will not be visualized.")
        return None
        
    with open(tasks_file, 'r') as f:
        lines = f.readlines()
        
    if not lines:
        return None
        
    num_agents = int(lines[0].strip())
    agent_tasks = []
    
    for i in range(1, min(num_agents + 1, len(lines))):
        line = lines[i].strip()
        if not line:
            agent_tasks.append([])
            continue
            
        entries = [e for e in line.split(';') if e.strip()]
        tasks = []
        for entry in entries:
            parts = entry.split(',')
            if len(parts) >= 2:
                loc = int(parts[0])
                time_val = int(parts[1])
                # Decode node_id to grid coordinates (matching parse_paths_file)
                orig_y = loc % width
                orig_x = loc // width
                tasks.append({'loc': (orig_x, orig_y), 'time': time_val})
        agent_tasks.append(tasks)
        
    return agent_tasks

def get_current_destination(tasks, t):
    if not tasks or len(tasks) <= 1:
        return None
        
    # Search for the first task that is finished after timestep t, or unfinished (-1)
    for i in range(1, len(tasks)):
        t_finish = tasks[i]['time']
        if t_finish > t or t_finish == -1:
            return tasks[i]['loc']
            
    # If all tasks are completed before t, default to the last destination
    return tasks[-1]['loc']

def main():
    parser = argparse.ArgumentParser(description="Visualize best layout with agent paths and destinations")
    parser.add_argument('--best_genes', type=str, default='out_run/best_genes.txt')
    parser.add_argument('--facilities', type=str, default='dataset/facilities_10.yaml')
    parser.add_argument('--flows', type=str, default='dataset/flows.yaml')
    parser.add_argument('--paths_file', type=str, default='out_run/paths.txt')
    parser.add_argument('--tasks_file', type=str, default='out_run/tasks.txt')
    parser.add_argument('--output_dir', type=str, default='out_run')
    parser.add_argument('--agent_id', type=int, default=None, help="Visualize only a specific agent's path (0-indexed)")
    parser.add_argument('--gif_interval', type=int, default=1, help="Interval of timesteps for generating GIF frames")
    parser.add_argument('--last_steps', type=int, default=200, help="Visualize only the last N steps. Set to 0 for all steps.")
    parser.add_argument('--step_mode', action='store_true', help="Interactive step-by-step viewer (use arrow keys to navigate, q to quit)")
    args = parser.parse_args()
    
    if not os.path.exists(args.best_genes):
        print(f"Error: Best genes file {args.best_genes} not found.")
        return
        
    with open(args.best_genes, 'r') as f:
        genes_str = f.read().strip()
    
    # Clean up brackets or commas if present
    genes_str = genes_str.replace('[', '').replace(']', '').replace(',', '')
    try:
        genes = list(map(int, genes_str.split()))
    except ValueError as e:
        print(f"Error parsing best genes: {e}")
        return
        
    facilities = facility.load_facilities_from_file(args.facilities)
    flows = facility.load_flow_pair_from_file(args.flows)
    
    poses = discrete.genes_to_grid_poses(genes)
    layout = discrete.to_continuous_layout(facilities, poses)
    layout_info = mapf_problem.create_layout(layout, flows, discrete.CELL_SIZE)
    
    if layout_info is None:
        print("Error: Best genes represent an invalid layout.")
        return
        
    grid_w, grid_h = layout_info['grid_size']
    
    # Scale variables based on grid size
    scale_factor = 18.0 / max(grid_w, grid_h)
    f_font_size = max(5, int(10 * scale_factor))
    io_marker_size = max(4, int(8 * scale_factor))
    io_font_size = max(4, int(8 * scale_factor))
    io_offset = 0.3 * scale_factor
    
    agent_marker_size = max(5, int(10 * scale_factor))
    agent_font_size = max(4, int(7 * scale_factor))
    
    scatter_s_start = max(10, int(60 * (scale_factor ** 2)))
    scatter_s_end = max(10, int(65 * (scale_factor ** 2)))
    
    # Parse paths and tasks
    # The simulator grid width is max_y (which is grid_h in layout space), because evaluator.py transposes the map output.
    paths = parse_paths_file(args.paths_file, grid_h)
    if paths is None:
        return
        
    agent_tasks = parse_tasks_file(args.tasks_file, grid_h)
        
    num_agents = len(paths)
    if args.agent_id is not None:
        if args.agent_id < 0 or args.agent_id >= num_agents:
            print(f"Error: agent_id {args.agent_id} is out of bounds (0-{num_agents-1})")
            return
            
    # Get max timesteps
    max_t = max(len(p) for p in paths)
    print(f"Loaded paths for {num_agents} agents. Max timestep: {max_t}")
    
    start_t = max(0, max_t - args.last_steps) if args.last_steps > 0 else 0
    
    # Plotting helper
    try:
        cmap = plt.colormaps.get_cmap('tab20')
    except AttributeError:
        cmap = plt.cm.get_cmap('tab20')
        
    # Function to draw static components (grid, facilities, IO stations)
    def draw_base_layout(ax):
        ax.set_xlim(-0.5, grid_w - 0.5)
        ax.set_ylim(-0.5, grid_h - 0.5)
        
        import matplotlib.ticker as ticker
        # Keep grid lines at every 1 unit
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
        
        # Set text labels at larger intervals for larger maps to prevent overlapping
        step = 1 if max(grid_w, grid_h) <= 20 else (2 if max(grid_w, grid_h) <= 40 else 5)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
        
        ax.grid(True, which='both', color='#e0e0e0', linestyle='-', linewidth=0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        
        # Draw facilities
        grid_facilities = discrete.scale_facilities_to_grid(facilities)
        for f_idx, (f, p) in enumerate(zip(facilities, poses)):
            gf = grid_facilities[f_idx]
            pose = p.to_continuous_pose(gf)
            transformed = facility.transform_facility(gf, pose)
            
            min_x = transformed['min_x']
            max_x_val = transformed['max_x']
            min_y = transformed['min_y']
            max_y_val = transformed['max_y']
            
            start_x = int(min_x / discrete.CELL_SIZE)
            end_x = int(math.ceil(max_x_val / discrete.CELL_SIZE))
            start_y = int(min_y / discrete.CELL_SIZE)
            end_y = int(math.ceil(max_y_val / discrete.CELL_SIZE))
            
            color = cmap(f_idx % 20)
            occupied_cells = []
            
            for x in range(start_x, end_x):
                for y in range(start_y, end_y):
                    if 0 <= x < grid_w and 0 <= y < grid_h:
                        occupied_cells.append((x, y))
                        rect = plt.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor='black', alpha=0.6, linewidth=0.5)
                        ax.add_patch(rect)
            
            if occupied_cells:
                avg_x = sum(c[0] for c in occupied_cells) / len(occupied_cells)
                avg_y = sum(c[1] for c in occupied_cells) / len(occupied_cells)
                ax.text(avg_x, avg_y, f"F{f_idx}", ha='center', va='center', fontsize=f_font_size, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=1, alpha=0.8))
                        
        # Draw IO Stations
        induct_stations = set()
        discharge_stations = set()
        for f_from, f_to in flows:
            induct_stations.add(f_from)
            discharge_stations.add(f_to)
            
        io_locations = layout_info['io_locations']
        for io_id, (lx, ly) in io_locations.items():
            if io_id in induct_stations and io_id in discharge_stations:
                color = 'orange'
                marker = 'yo'
            elif io_id in induct_stations:
                color = 'green'
                marker = 'go'
            elif io_id in discharge_stations:
                color = 'red'
                marker = 'ro'
            else:
                color = 'gray'
                marker = 'ko'
                
            ax.plot(lx, ly, marker, markersize=io_marker_size, markeredgecolor='black', zorder=5)
            ax.text(lx, ly + io_offset, f"{io_id}", ha='center', va='bottom', fontsize=io_font_size, color=color, fontweight='bold', zorder=5)

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Generate Static Trajectory Map (PNG)
    print("Generating static trajectory map...")
    fig, ax = plt.subplots(figsize=(10, 10))
    draw_base_layout(ax)
    
    agents_to_plot = range(num_agents) if args.agent_id is None else [args.agent_id]
    
    for a_idx in agents_to_plot:
        path = paths[a_idx]
        if not path:
            continue
            
        start_idx = min(start_t, len(path) - 1)
        path_to_plot = path[start_idx:]
        if len(path_to_plot) < 2:
            continue
            
        xs = [p[0] for p in path_to_plot]
        ys = [p[1] for p in path_to_plot]
        agent_color = cmap((a_idx * 3) % 20)
        
        ax.plot(xs, ys, color=agent_color, alpha=0.8, linewidth=2.0, label=f"Agent {a_idx}")
        ax.scatter(xs[0], ys[0], color='blue', marker='o', s=scatter_s_start, edgecolors='black', zorder=6)
        ax.scatter(xs[-1], ys[-1], color='purple', marker='^', s=scatter_s_end, edgecolors='black', zorder=6)
        
        # Plot all destinations for this agent
        if agent_tasks and a_idx < len(agent_tasks):
            tasks = agent_tasks[a_idx]
            for task in tasks[1:]:
                tx, ty = task['loc']
                ax.scatter(tx, ty, color=agent_color, marker='*', s=scatter_s_end * 0.7, edgecolors='black', alpha=0.7, zorder=5)
        
    legend_handles = [
        plt.Line2D([0], [0], marker='o', color='blue', label='Start Location', markerfacecolor='blue', markersize=8),
        plt.Line2D([0], [0], marker='^', color='purple', label='End Location', markerfacecolor='purple', markersize=8),
        plt.Line2D([0], [0], marker='*', color='gray', label='Destinations', markerfacecolor='gray', markersize=10, linestyle='None'),
    ]
    ax.legend(handles=legend_handles, loc='upper right')
    
    title_suffix = "All Agents" if args.agent_id is None else f"Agent {args.agent_id}"
    ax.set_title(f"Agent Paths Trajectory Map ({title_suffix})", fontsize=14, fontweight='bold')
    
    if args.agent_id is None:
        static_output = os.path.join(args.output_dir, 'best_layout_paths.png')
    else:
        static_output = os.path.join(args.output_dir, f'best_layout_path_agent_{args.agent_id}.png')
        
    plt.savefig(static_output, bbox_inches='tight', dpi=120)
    plt.close()
    print(f"Saved static trajectory map to {static_output}")
    
    # 2. Interactive step-by-step viewer
    if args.step_mode:
        print("\n=== Interactive Step Mode ===")
        print("  Right Arrow / d : Next step")
        print("  Left Arrow  / a : Previous step")
        print("  Up Arrow    / w : Forward 10 steps")
        print("  Down Arrow  / s : Back 10 steps")
        print("  q               : Quit")
        print("===========================\n")
        
        plt.ion()  # Enable interactive mode
        step_state = {'t': start_t}
        
        fig_step, ax_step = plt.subplots(figsize=(10, 10))
        
        def draw_step_frame(t_val):
            ax_step.clear()
            draw_base_layout(ax_step)
            
            agents_to_draw = range(num_agents) if args.agent_id is None else [args.agent_id]
            for a_idx in agents_to_draw:
                path = paths[a_idx]
                if not path:
                    continue
                curr_idx = min(t_val, len(path) - 1)
                cx, cy = path[curr_idx]
                
                start_idx_hist = min(start_t, len(path) - 1)
                hist_x = [p[0] for p in path[start_idx_hist:curr_idx + 1]]
                hist_y = [p[1] for p in path[start_idx_hist:curr_idx + 1]]
                
                agent_color = cmap((a_idx * 3) % 20)
                if len(hist_x) > 1:
                    ax_step.plot(hist_x, hist_y, color=agent_color, alpha=0.4, linewidth=1.5)
                
                # Draw active destination
                if agent_tasks and a_idx < len(agent_tasks):
                    dest = get_current_destination(agent_tasks[a_idx], t_val)
                    if dest:
                        dx, dy = dest
                        ax_step.plot([cx, dx], [cy, dy], color=agent_color, linestyle=':', alpha=0.6, linewidth=1.0, zorder=6)
                        ax_step.scatter(dx, dy, color=agent_color, marker='*', s=scatter_s_end * 0.7, edgecolors='black', alpha=0.8, zorder=6)
                
                ax_step.plot(cx, cy, marker='s', markersize=agent_marker_size, markerfacecolor=agent_color, markeredgecolor='black', zorder=7)
                ax_step.text(cx, cy, str(a_idx), ha='center', va='center', fontsize=agent_font_size, color='white', fontweight='bold', zorder=8)
            
            title_suffix = "All Agents" if args.agent_id is None else f"Agent {args.agent_id}"
            ax_step.set_title(f"Step Mode ({title_suffix}) | Timestep: {t_val} / {max_t - 1}", fontsize=14, fontweight='bold')
            fig_step.canvas.draw_idle()
        
        def on_key(event):
            t = step_state['t']
            if event.key in ('right', 'd'):
                t = min(t + 1, max_t - 1)
            elif event.key in ('left', 'a'):
                t = max(t - 1, start_t)
            elif event.key in ('up', 'w'):
                t = min(t + 10, max_t - 1)
            elif event.key in ('down', 's'):
                t = max(t - 10, start_t)
            elif event.key == 'q':
                plt.close(fig_step)
                return
            else:
                return
            step_state['t'] = t
            draw_step_frame(t)
        
        fig_step.canvas.mpl_connect('key_press_event', on_key)
        draw_step_frame(step_state['t'])
        plt.ioff()
        plt.show()
        print("Step mode ended.")
        return

    # 3. (Removed individual agent paths rendering)
    pass

    # 3. Generate Animation GIFs (Overall and/or Individual)
    print("Generating path GIF animations...")
    temp_dir = 'path_frames'
    os.makedirs(temp_dir, exist_ok=True)
    
    overall_frame_files = []
    
    # Process each timestep
    for t in range(start_t, max_t, args.gif_interval):
        # A. Draw overall frame
        if args.agent_id is None:
            fig, ax = plt.subplots(figsize=(10, 10))
            draw_base_layout(ax)
            for a_idx in range(num_agents):
                path = paths[a_idx]
                if not path:
                    continue
                curr_idx = min(t, len(path) - 1)
                cx, cy = path[curr_idx]
                
                start_idx_hist = min(start_t, len(path) - 1)
                hist_x = [p[0] for p in path[start_idx_hist:curr_idx + 1]]
                hist_y = [p[1] for p in path[start_idx_hist:curr_idx + 1]]
                
                agent_color = cmap((a_idx * 3) % 20)
                if len(hist_x) > 1:
                    ax.plot(hist_x, hist_y, color=agent_color, alpha=0.4, linewidth=1.5)
                    
                # Draw active destination and connecting dashed line
                if agent_tasks and a_idx < len(agent_tasks):
                    dest = get_current_destination(agent_tasks[a_idx], t)
                    if dest:
                        dx, dy = dest
                        ax.plot([cx, dx], [cy, dy], color=agent_color, linestyle=':', alpha=0.6, linewidth=1.0, zorder=6)
                        ax.scatter(dx, dy, color=agent_color, marker='*', s=scatter_s_end * 0.7, edgecolors='black', alpha=0.8, zorder=6)
                        ax.text(dx, dy + 0.3, f"G{a_idx}", ha='center', va='bottom', fontsize=agent_font_size - 1, color=agent_color, fontweight='bold', zorder=6)
                        
                ax.plot(cx, cy, marker='s', markersize=agent_marker_size, markerfacecolor=agent_color, markeredgecolor='black', zorder=7)
                ax.text(cx, cy, str(a_idx), ha='center', va='center', fontsize=agent_font_size, color='white', fontweight='bold', zorder=8)
            ax.set_title(f"Agent Movements (All Agents) (Timestep: {t:03d} / {max_t-1})", fontsize=14, fontweight='bold')
            frame_path = os.path.join(temp_dir, f"frame_{t:04d}.png")
            plt.savefig(frame_path, bbox_inches='tight', dpi=100)
            plt.close()
            overall_frame_files.append(frame_path)
            
        # (Removed individual agent frame saving)
        pass
                
        # C. Single agent mode
        if args.agent_id is not None:
            path = paths[args.agent_id]
            if path and t < len(path):
                fig, ax = plt.subplots(figsize=(10, 10))
                draw_base_layout(ax)
                cx, cy = path[min(t, len(path) - 1)]
                start_idx_hist = min(start_t, len(path) - 1)
                curr_idx = min(t, len(path) - 1)
                hist_x = [p[0] for p in path[start_idx_hist:curr_idx + 1]]
                hist_y = [p[1] for p in path[start_idx_hist:curr_idx + 1]]
                agent_color = cmap((args.agent_id * 3) % 20)
                if len(hist_x) > 1:
                    ax.plot(hist_x, hist_y, color=agent_color, alpha=0.4, linewidth=1.5)
                    
                # Draw active destination and connecting dashed line for specific agent
                if agent_tasks and args.agent_id < len(agent_tasks):
                    dest = get_current_destination(agent_tasks[args.agent_id], t)
                    if dest:
                        dx, dy = dest
                        ax.plot([cx, dx], [cy, dy], color=agent_color, linestyle=':', alpha=0.6, linewidth=1.2, zorder=6)
                        ax.scatter(dx, dy, color=agent_color, marker='*', s=scatter_s_end * 0.9, edgecolors='black', alpha=0.9, zorder=6)
                        ax.text(dx, dy + 0.35, "Target", ha='center', va='bottom', fontsize=agent_font_size, color=agent_color, fontweight='bold', zorder=6)
                        
                ax.plot(cx, cy, marker='s', markersize=agent_marker_size, markerfacecolor=agent_color, markeredgecolor='black', zorder=7)
                ax.text(cx, cy, str(args.agent_id), ha='center', va='center', fontsize=agent_font_size, color='white', fontweight='bold', zorder=8)
                ax.set_title(f"Agent {args.agent_id} Movement (Timestep: {t:03d} / {len(path)-1})", fontsize=14, fontweight='bold')
                frame_path = os.path.join(temp_dir, f"frame_{t:04d}.png")
                plt.savefig(frame_path, bbox_inches='tight', dpi=100)
                plt.close()
                overall_frame_files.append(frame_path)
                
    # 4. Save GIF animations
    gif_duration = max(50, min(1000, int(80 * args.gif_interval)))
    if args.agent_id is None:
        # Save overall GIF
        if overall_frame_files:
            gif_output = os.path.join(args.output_dir, 'best_layout_paths.gif')
            frames = [Image.open(f) for f in overall_frame_files]
            frames[0].save(gif_output, format='GIF', append_images=frames[1:], save_all=True, duration=gif_duration, loop=1)
            print(f"Saved path animation GIF to {gif_output}")
            
        # (Removed individual agent GIF compilation)
        pass
    else:
        # Save single agent GIF
        if overall_frame_files:
            gif_output = os.path.join(args.output_dir, f'best_layout_path_agent_{args.agent_id}.gif')
            frames = [Image.open(f) for f in overall_frame_files]
            frames[0].save(gif_output, format='GIF', append_images=frames[1:], save_all=True, duration=gif_duration, loop=1)
            print(f"Saved path animation GIF for agent {args.agent_id} to {gif_output}")

    # Clean up temporary frames
    try:
        shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"Warning: Failed to clean up temp dir {temp_dir}: {e}")

if __name__ == '__main__':
    main()
