#!/usr/bin/env python3
import os
import argparse
import math
import shutil
import matplotlib.pyplot as plt
from PIL import Image

def parse_grid_file(grid_path):
    if not os.path.exists(grid_path):
        print(f"Error: Grid file {grid_path} not found.")
        return None
        
    width = 0
    height = 0
    nodes = {} # id -> (x, y)
    obstacles = set()
    io_stations = {} # station_id -> (x, y, type)
    
    with open(grid_path, 'r') as f:
        lines = f.readlines()
        
    if len(lines) < 3:
        print("Error: Invalid grid file format.")
        return None
        
    # parse width, height from line 2
    size_line = lines[1].strip()
    try:
        width, height = map(int, size_line.split(','))
    except ValueError as e:
        print(f"Error parsing grid size: {e}")
        return None
        
    # parse nodes
    for line in lines[3:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(',')
        if len(parts) < 5:
            continue
        try:
            node_id = int(parts[0])
            node_type = parts[1]
            station_val = parts[2]
            grid_x = int(parts[3])
            grid_y = int(parts[4])
            
            # The grid generated from the layout is transposed: grid_x = orig_y, grid_y = orig_x
            # Swap them back to restore the original coordinates
            x = grid_y
            y = grid_x
            
            nodes[node_id] = (x, y)
            if node_type == "Obstacle":
                obstacles.add((x, y))
            elif node_type in ["Induct", "Eject"]:
                io_stations[station_val] = (x, y, node_type)
        except ValueError:
            continue
            
    return {
        'width': height,
        'height': width,
        'nodes': nodes,
        'obstacles': obstacles,
        'io_stations': io_stations
    }

def parse_paths_file(paths_file, nodes):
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
                if loc in nodes:
                    agent_path.append(nodes[loc])
        paths.append(agent_path)
        
    return paths

def parse_tasks_file(tasks_file, nodes):
    if not os.path.exists(tasks_file):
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
                try:
                    loc = int(parts[0])
                    time_val = int(parts[1])
                    if loc in nodes:
                        tasks.append({'loc': nodes[loc], 'time': time_val})
                except ValueError:
                    continue
        agent_tasks.append(tasks)
        
    return agent_tasks

def get_current_destination(tasks, t):
    if not tasks or len(tasks) <= 1:
        return None
    for i in range(1, len(tasks)):
        t_finish = tasks[i]['time']
        if t_finish > t or t_finish == -1:
            return tasks[i]['loc']
    return tasks[-1]['loc']

def format_station_label(station_str):
    try:
        val = int(station_str)
        if 1000 <= val < 2000:
            return f"I{val - 1000}"
        elif val >= 2000:
            return f"E{val - 2000}"
    except ValueError:
        pass
    return station_str

def main():
    parser = argparse.ArgumentParser(description="Visualize RHCR simulation output based directly on the .grid layout")
    parser.add_argument('--grid', type=str, required=True, help="Path to the layout .grid file")
    parser.add_argument('--paths_file', type=str, required=True, help="Path to the simulation paths.txt file")
    parser.add_argument('--tasks_file', type=str, default=None, help="Path to the simulation tasks.txt file")
    parser.add_argument('--output_dir', type=str, default='result/out_single')
    parser.add_argument('--agent_id', type=int, default=None, help="Visualize only a specific agent's path (0-indexed)")
    parser.add_argument('--gif_interval', type=int, default=1, help="Interval of timesteps for generating GIF frames")
    parser.add_argument('--save_individual_gifs', action='store_true', help="Generate and save individual agent path GIFs (slower)")
    parser.add_argument('--layout-only', action='store_true', help="Also generate layout visualization without paths")
    args = parser.parse_args()
    
    grid_info = parse_grid_file(args.grid)
    if grid_info is None:
        return
        
    nodes = grid_info['nodes']
    grid_w = grid_info['width']
    grid_h = grid_info['height']
    
    paths = parse_paths_file(args.paths_file, nodes)
    if paths is None:
        return
        
    agent_tasks = None
    if args.tasks_file:
        agent_tasks = parse_tasks_file(args.tasks_file, nodes)
        
    num_agents = len(paths)
    if args.agent_id is not None:
        if args.agent_id < 0 or args.agent_id >= num_agents:
            print(f"Error: agent_id {args.agent_id} is out of bounds (0-{num_agents-1})")
            return
            
    max_t = max(len(p) for p in paths)
    print(f"Loaded paths for {num_agents} agents. Max timestep: {max_t}")
    
    # Scale plotting parameters
    scale_factor = 18.0 / max(grid_w, grid_h)
    io_marker_size = max(4, int(8 * scale_factor))
    io_font_size = max(4, int(8 * scale_factor))
    io_offset = 0.3 * scale_factor
    agent_marker_size = max(5, int(10 * scale_factor))
    agent_font_size = max(4, int(7 * scale_factor))
    scatter_s_start = max(10, int(60 * (scale_factor ** 2)))
    scatter_s_end = max(10, int(65 * (scale_factor ** 2)))
    
    try:
        cmap = plt.colormaps.get_cmap('tab20')
    except AttributeError:
        cmap = plt.cm.get_cmap('tab20')
        
    def draw_base_layout(ax):
        ax.set_xlim(-0.5, grid_w - 0.5)
        ax.set_ylim(-0.5, grid_h - 0.5)
        
        import matplotlib.ticker as ticker
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
        
        step = 1 if max(grid_w, grid_h) <= 20 else (2 if max(grid_w, grid_h) <= 40 else 5)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
        
        ax.grid(True, which='both', color='#e0e0e0', linestyle='-', linewidth=0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        
        # Draw obstacles
        for (ox, oy) in grid_info['obstacles']:
            rect = plt.Rectangle((ox - 0.5, oy - 0.5), 1, 1, facecolor='#7f8c8d', edgecolor='black', alpha=0.8, linewidth=0.5)
            ax.add_patch(rect)
            
        # Draw IO stations
        for station_id, (lx, ly, node_type) in grid_info['io_stations'].items():
            label = format_station_label(station_id)
            if node_type == "Induct":
                color = 'green'
                marker = 'go'
            elif node_type == "Eject":
                color = 'red'
                marker = 'ro'
            else:
                color = 'gray'
                marker = 'ko'
                
            ax.plot(lx, ly, marker, markersize=io_marker_size, markeredgecolor='black', zorder=5)
            ax.text(lx, ly + io_offset, label, ha='center', va='bottom', fontsize=io_font_size, color=color, fontweight='bold', zorder=5)

    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Generate Static Trajectory Map
    print("Generating static trajectory map...")
    fig, ax = plt.subplots(figsize=(10, 10))
    draw_base_layout(ax)
    
    agents_to_plot = range(num_agents) if args.agent_id is None else [args.agent_id]
    
    for a_idx in agents_to_plot:
        path = paths[a_idx]
        if len(path) < 2:
            continue
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        agent_color = cmap((a_idx * 3) % 20)
        
        ax.plot(xs, ys, color=agent_color, alpha=0.8, linewidth=2.0, label=f"Agent {a_idx}")
        ax.scatter(xs[0], ys[0], color='blue', marker='o', s=scatter_s_start, edgecolors='black', zorder=6)
        ax.scatter(xs[-1], ys[-1], color='purple', marker='^', s=scatter_s_end, edgecolors='black', zorder=6)
        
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
    
    # 2. (Removed individual agent paths rendering)
    pass

    # 3. Generate Animation GIFs
    print("Generating path GIF animations...")
    temp_dir = 'path_frames_single'
    os.makedirs(temp_dir, exist_ok=True)
    
    overall_frame_files = []
    
    for t in range(0, max_t, args.gif_interval):
        # Overall frame
        if args.agent_id is None:
            fig, ax = plt.subplots(figsize=(10, 10))
            draw_base_layout(ax)
            for a_idx in range(num_agents):
                path = paths[a_idx]
                if not path:
                    continue
                curr_idx = min(t, len(path) - 1)
                cx, cy = path[curr_idx]
                hist_x = [p[0] for p in path[:curr_idx + 1]]
                hist_y = [p[1] for p in path[:curr_idx + 1]]
                agent_color = cmap((a_idx * 3) % 20)
                if len(hist_x) > 1:
                    ax.plot(hist_x, hist_y, color=agent_color, alpha=0.4, linewidth=1.5)
                    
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
                
        # Single agent mode
        if args.agent_id is not None:
            path = paths[args.agent_id]
            if path and t < len(path):
                fig, ax = plt.subplots(figsize=(10, 10))
                draw_base_layout(ax)
                cx, cy = path[t]
                hist_x = [p[0] for p in path[:t + 1]]
                hist_y = [p[1] for p in path[:t + 1]]
                agent_color = cmap((args.agent_id * 3) % 20)
                if len(hist_x) > 1:
                    ax.plot(hist_x, hist_y, color=agent_color, alpha=0.4, linewidth=1.5)
                    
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
                
    # Save GIFs
    gif_duration = max(50, min(1000, int(200 * args.gif_interval)))
    if args.agent_id is None:
        if overall_frame_files:
            gif_output = os.path.join(args.output_dir, 'best_layout_paths.gif')
            frames = [Image.open(f) for f in overall_frame_files]
            frames[0].save(gif_output, format='GIF', append_images=frames[1:], save_all=True, duration=gif_duration, loop=0)
            print(f"Saved path animation GIF to {gif_output}")
            
        # (Removed individual agent GIF compilation)
        pass
    else:
        if overall_frame_files:
            gif_output = os.path.join(args.output_dir, f'best_layout_path_agent_{args.agent_id}.gif')
            frames = [Image.open(f) for f in overall_frame_files]
            frames[0].save(gif_output, format='GIF', append_images=frames[1:], save_all=True, duration=gif_duration, loop=0)
            print(f"Saved path animation GIF for agent {args.agent_id} to {gif_output}")
            
    # Clean up
    try:
        shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"Warning: Failed to clean up temp dir {temp_dir}: {e}")
    
    # Generate layout-only visualization if requested
    if args.layout_only:
        print("Generating layout-only visualization (facilities and IO stations only)...")
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Draw base layout without paths
        ax.set_xlim(-0.5, grid_w - 0.5)
        ax.set_ylim(-0.5, grid_h - 0.5)
        
        import matplotlib.ticker as ticker
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
        
        step = 1 if max(grid_w, grid_h) <= 20 else (2 if max(grid_w, grid_h) <= 40 else 5)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
        
        ax.grid(True, which='both', color='#e0e0e0', linestyle='-', linewidth=0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        
        # Draw obstacles
        for (ox, oy) in grid_info['obstacles']:
            rect = plt.Rectangle((ox - 0.5, oy - 0.5), 1, 1, facecolor='#7f8c8d', edgecolor='black', alpha=0.8, linewidth=0.5)
            ax.add_patch(rect)
            
        # Draw IO stations
        for station_id, (lx, ly, node_type) in grid_info['io_stations'].items():
            label = format_station_label(station_id)
            if node_type == "Induct":
                color = 'green'
                marker = 'go'
            elif node_type == "Eject":
                color = 'red'
                marker = 'ro'
            else:
                color = 'gray'
                marker = 'ko'
                
            ax.plot(lx, ly, marker, markersize=io_marker_size, markeredgecolor='black', zorder=5)
            ax.text(lx, ly + io_offset, label, ha='center', va='bottom', fontsize=io_font_size, color=color, fontweight='bold', zorder=5)
        
        ax.set_title("Layout Visualization (Facilities and IO Stations Only)", fontsize=14, fontweight='bold')
        
        layout_output = os.path.join(args.output_dir, 'layout_only.png')
        plt.savefig(layout_output, bbox_inches='tight', dpi=120)
        plt.close()
        print(f"Saved layout-only visualization to {layout_output}")

if __name__ == '__main__':
    main()
