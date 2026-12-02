import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import src.facility as facility
import src.discrete as discrete
import src.mapf_problem as mapf_problem

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_file', type=str, default='out_runs/evolution_log.csv')
    parser.add_argument('--facilities', type=str, default='dataset/facilities_10.yaml')
    parser.add_argument('--flows', type=str, default='dataset/flows.yaml')
    parser.add_argument('--output_gif', type=str, default='out_runs/evolution.gif')
    args = parser.parse_args()

    if not os.path.exists(args.log_file):
        print(f"Error: Log file {args.log_file} does not exist.")
        return

    # Load data
    facilities = facility.load_facilities_from_file(args.facilities)
    flows = facility.load_flow_pair_from_file(args.flows)
    
    df = pd.read_csv(args.log_file)
    
    # Create temporary directory for frame images
    temp_dir = 'vis_frames'
    os.makedirs(temp_dir, exist_ok=True)
    
    frame_files = []
    
    # Define colors
    try:
        cmap = plt.colormaps.get_cmap('tab20')
    except AttributeError:
        # Fallback for older matplotlib versions
        cmap = plt.cm.get_cmap('tab20')
        
    for idx, row in df.iterrows():
        gen = int(row['generation'])
        fitness = float(row['best_fitness'])
        best_genes_str = str(row['best_genes'])
        
        # Parse genes
        try:
            genes = list(map(int, best_genes_str.strip().split()))
        except ValueError:
            print(f"Gen {gen}: Failed to parse genes '{best_genes_str}'")
            continue
        
        poses = discrete.genes_to_grid_poses(genes)
        layout = discrete.to_continuous_layout(facilities, poses)
        layout_info = mapf_problem.create_layout(layout, flows, discrete.CELL_SIZE)
        
        if layout_info is None:
            print(f"Gen {gen}: Invalid layout")
            continue
            
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Grid settings
        grid_w, grid_h = layout_info['grid_size']
        ax.set_xlim(-0.5, grid_w - 0.5)
        ax.set_ylim(-0.5, grid_h - 0.5)
        
        # Dynamically scale font sizes, marker sizes, and label offsets based on grid size
        scale_factor = 18.0 / max(grid_w, grid_h)
        f_font_size = max(5, int(10 * scale_factor))
        io_marker_size = max(4, int(8 * scale_factor))
        io_font_size = max(4, int(8 * scale_factor))
        io_offset = 0.2 * scale_factor

        import matplotlib.ticker as ticker
        # Keep grid lines at every 1 unit (minor ticks)
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
        
        # Set text labels (major ticks) at larger intervals for larger maps to prevent overlapping
        step = 1 if max(grid_w, grid_h) <= 20 else (2 if max(grid_w, grid_h) <= 40 else 5)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
        
        ax.grid(True, which='both', color='#e0e0e0', linestyle='-', linewidth=0.5)
        ax.set_aspect('equal')
        
        # Draw facilities (cell-by-cell to match the simulation's obstacles calculation exactly)
        import math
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
                        rect = plt.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor='black', alpha=0.7, linewidth=0.5)
                        ax.add_patch(rect)
            
            # Label facility at center of gravity of its occupied cells
            if occupied_cells:
                avg_x = sum(c[0] for c in occupied_cells) / len(occupied_cells)
                avg_y = sum(c[1] for c in occupied_cells) / len(occupied_cells)
                ax.text(avg_x, avg_y, f"F{f_idx}", ha='center', va='center', fontsize=f_font_size, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=1, alpha=0.8))
            
        # Draw IO Stations
        # Determine the role of each IO station in the flows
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
                
            ax.plot(lx, ly, marker, markersize=io_marker_size, markeredgecolor='black')
            ax.text(lx, ly + io_offset, f"{io_id}", ha='center', va='bottom', fontsize=io_font_size, color=color, fontweight='bold')
            
        # Add legend for IO Stations
        legend_handles = [
            plt.Line2D([0], [0], marker='o', color='w', label='Induct Station', markerfacecolor='green', markeredgecolor='black', markersize=io_marker_size),
            plt.Line2D([0], [0], marker='o', color='w', label='Discharge Station', markerfacecolor='red', markeredgecolor='black', markersize=io_marker_size),
        ]
        ax.legend(handles=legend_handles, loc='upper right')
            
        # Layout metrics inside plot title
        ax.set_title(f"Generation {gen:02d} (Throughput: {-fitness:.4g})", fontsize=14, fontweight='bold')
        
        # Match Y axis representation with simulation grid (y=0 at top)
        ax.invert_yaxis()
        
        frame_path = os.path.join(temp_dir, f"frame_{gen:04d}.png")
        plt.savefig(frame_path, bbox_inches='tight', dpi=100)
        plt.close()
        frame_files.append(frame_path)
        
    # Generate GIF
    if frame_files:
        frames = [Image.open(f) for f in frame_files]
        # Save as GIF
        frames[0].save(args.output_gif, format='GIF', append_images=frames[1:], save_all=True, duration=500, loop=0)
        print(f"Saved GIF animation to {args.output_gif}")
        
    # Clean up frames
    for f in frame_files:
        try:
            os.remove(f)
        except Exception:
            pass
    try:
        os.rmdir(temp_dir)
    except Exception:
        pass

if __name__ == '__main__':
    main()
