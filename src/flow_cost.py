"""Classical facility-layout (FLP) costs: flow x distance, without congestion.

The RHCR SORTING scenario does not send agents along the flow pairs of the
flows YAML. The pairs only mark cells: every `from` cell becomes an Induct
station and every `to` cell an Eject station (see evaluator.convert_to_grid,
where the first label a cell gets wins). Agents then alternate
Induct -> Eject -> Induct, and each next station is drawn uniformly at random
(SortingSystem::assign_induct_station / assign_eject_station). The flow
matrix the simulator actually realises is therefore uniform over all
Induct x Eject pairs, and every goal reached counts as one completed task.

Costs returned by flow_costs():
  pair_sp      sum over the YAML flow pairs of the shortest-path distance
               (the literal "flow x distance" of the YAML, unit weights)
  uniform_sp   mean shortest-path distance over all Induct x Eject pairs:
               the expected length of one task leg in the simulator
  uniform_manh same with Manhattan distance (aisles/obstacles ignored, as in
               textbook FLP with rectilinear distance)
Shortest paths are 4-connected BFS over the free cells, like RHCR's grid.
"""

from collections import deque

import numpy as np


def station_cells(layout_info):
    """(induct cells, eject cells) as RHCR labels them."""
    labels = {}
    for src, dst in layout_info["agents"]:
        labels.setdefault(src, "Induct")
        labels.setdefault(dst, "Eject")
    inducts = sorted(c for c, t in labels.items() if t == "Induct")
    ejects = sorted(c for c, t in labels.items() if t == "Eject")
    return inducts, ejects


def bfs_distances(start, grid_size, obstacles):
    """Grid of shortest-path lengths from start (np.inf where unreachable)."""
    max_x, max_y = grid_size
    dist = np.full((max_x, max_y), np.inf)
    dist[start] = 0
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        d = dist[x, y] + 1
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < max_x and 0 <= ny < max_y and dist[nx, ny] == np.inf \
                    and (nx, ny) not in obstacles:
                dist[nx, ny] = d
                queue.append((nx, ny))
    return dist


def flow_costs(layout_info):
    """Dict of FLP costs (np.inf if some needed pair is disconnected)."""
    grid_size, obstacles = layout_info["grid_size"], layout_info["obstacles"]
    inducts, ejects = station_cells(layout_info)
    sources = sorted(set(inducts) | {src for src, _ in layout_info["agents"]})
    dist = {s: bfs_distances(s, grid_size, obstacles) for s in sources}

    pair_sp = float(sum(dist[src][dst] for src, dst in layout_info["agents"]))
    sp = np.array([[dist[i][e] for e in ejects] for i in inducts])
    manh = np.array([[abs(i[0] - e[0]) + abs(i[1] - e[1]) for e in ejects] for i in inducts])
    return {
        "pair_sp": pair_sp,
        "uniform_sp": float(sp.mean()),
        "uniform_manh": float(manh.mean()),
        "n_inducts": len(inducts),
        "n_ejects": len(ejects),
    }


def free_flow_throughput(costs, num_agents):
    """Tasks per timestep if no agent ever waited for another: one goal every
    uniform_sp steps per agent. Actual / this = share kept under congestion."""
    return num_agents / costs["uniform_sp"]


def uniform_sp_from_input(model_input):
    """uniform_sp from the 3-channel model input (obstacle, source, goal).

    The CNN training layouts exist only as such images, so the "eta" Stage 2
    target (train/train_stage2_rank.py --target eta) computes the free-flow
    bound from the image both in training and in SurrogateEvaluator. A cell
    marked both source and goal is taken as Induct, which is what the first
    label usually is in evaluator.convert_to_grid (Kendall tau of 30/uniform_sp
    against throughput on bench/data/ga_train: 0.572 vs 0.580 with the exact
    labels, and 0.536 if such cells counted as both).
    """
    obstacles = {tuple(c) for c in np.argwhere(model_input[..., 0] > 0.5)}
    inducts = [tuple(c) for c in np.argwhere(model_input[..., 1] > 0.5)]
    ex, ey = np.nonzero((model_input[..., 2] > 0.5) & (model_input[..., 1] <= 0.5))
    if not inducts or len(ex) == 0:
        return np.inf
    grid_size = model_input.shape[:2]
    return float(np.mean([bfs_distances(i, grid_size, obstacles)[ex, ey] for i in inducts]))


class FlowCostEvaluator:
    """GA evaluator for metric='flow_cost' (no simulation).

    Same interface as RHCREvaluator / SurrogateEvaluator. A layout with a
    disconnected Induct-Eject pair gives None, like a failed RHCR run.
    """

    def evaluate(self, layout_info, individual_id=None, target_step=None, **kwargs):
        costs = flow_costs(layout_info)
        return costs if np.isfinite(costs["uniform_sp"]) else None

    def evaluate_batch(self, layout_infos):
        return [self.evaluate(info) for info in layout_infos]
