"""Stage 1 labels (path / stay heatmaps) from an RHCR run.

Same computation as the notebook that made the CNN training labels
(ifloat/notebooks/make_label/task/task_from_grid_2.ipynb, compute_advanced_heatmaps,
keys 'mean' -> heatmaps_path and 'stay' -> heatmaps_stay):

  path[c] = number of (agent, timestep) entries at cell c
  stay[c] = timesteps spent waiting at c (an entry at the same cell as the
            previous entry adds the time between them)

each divided by its sum, indexed [x, y] with the .grid x/y columns
(heatmaps_from_run reproduces the notebook labels exactly from the stored
paths.txt). orient_to_input turns them to the model input image: a run on
the stored .grid (or on a GA layout's convert_to_grid output) is the
transpose of the image. The original training runs were the other way round,
which is why their labels need no transpose.
"""

import numpy as np


def grid_coords(grid_file):
    """(width, height, {node id: (x, y)}) of an RHCR .grid file"""
    with open(grid_file) as f:
        lines = [line.strip() for line in f if line.strip()]
    width, height = (int(v) for v in lines[1].split(",")[:2])
    header = next(i for i, line in enumerate(lines) if line.lower().startswith("id,"))
    coords = {}
    for line in lines[header + 1:]:
        parts = line.split(",")
        coords[int(parts[0])] = (int(parts[3]), int(parts[4]))
    return width, height, coords


def heatmaps_from_run(paths_file, grid_file, normalize=True):
    """(path, stay) float32 arrays of shape (width, height)"""
    width, height, coords = grid_coords(grid_file)
    path = np.zeros((width, height), dtype=np.float64)
    stay = np.zeros((width, height), dtype=np.float64)
    with open(paths_file) as f:
        lines = [line.strip() for line in f if line.strip()]
    if lines and lines[0].isdigit():
        lines = lines[1:]  # number of agents
    for line in lines:
        prev = None
        for seg in line.split(";"):
            point = [p for p in seg.split(",") if p.strip()]
            if not point:
                continue
            node = int(point[0])
            t = int(point[2]) if len(point) >= 3 else 0
            x, y = coords.get(node, (node % width, node // width))
            if not (0 <= x < width and 0 <= y < height):
                continue
            path[x, y] += 1
            if prev is not None and prev[0] == (x, y):
                stay[x, y] += t - prev[1]
            prev = ((x, y), t)
    if normalize:
        for m in (path, stay):
            total = m.sum()
            if total > 0:
                m /= total
    return path.astype(np.float32), stay.astype(np.float32)


def orient_to_input(maps, grid_file, obstacles):
    """maps ([x, y] of the .grid) in the orientation of the model input image,
    whose obstacle channel is set at layout_info['obstacles'] (surrogate.
    layout_info_to_model_input). The images are the transpose of the .grid
    both for GA layouts (evaluator.convert_to_grid) and for the CNN training
    layouts with their stored .grid files, so the check decides between the
    two; anything else is an error."""
    width, height, coords = grid_coords(grid_file)
    on_grid = np.zeros((width, height), dtype=bool)
    with open(grid_file) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) > 4 and parts[1] == "Obstacle":
                on_grid[int(parts[3]), int(parts[4])] = True
    image = np.zeros((width, height), dtype=bool)
    for x, y in obstacles:
        if 0 <= x < width and 0 <= y < height:
            image[x, y] = True
    if (image == on_grid.T).all():
        return tuple(np.ascontiguousarray(m.T) for m in maps)
    if (image == on_grid).all():
        return tuple(maps)
    raise ValueError(f"Obstacles of {grid_file} match the model input neither as is nor transposed")
