"""Heatmap-guided mutation (Step 4, idea B).

The surrogate's Stage 1 predicts where agents move (path) and wait (stay);
their harmonic mean is the conflict map (surrogate._conflict_map). The GA
uses it on the child it is about to mutate:
  B1  pick facilities to move with probability tied to the conflict around
      them (ring of free cells + IO cells), instead of uniformly;
  B2  as B1, and among a few collision-free candidate moves take the one
      whose destination has the least conflict;
  B2r as B2 but the candidate is taken at random (control for B2: the same
      collision filter without the heatmap).
Cells are (x, y) indices of layout_info / the model input.
"""

import math
import random

import numpy as np

import src.discrete as discrete
import src.facility as facility

MODES = ("random", "B1", "B2", "B2r")
_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def facility_cells(f, x, y, rot):
    """(footprint cells, IO cells) of facility f at grid pose (x, y, rot),
    computed like discrete.has_collision and mapf_problem.create_layout."""
    gf = discrete.scale_facility_to_grid(f)
    t = facility.transform_facility(gf, discrete.GridPose(x, y, rot).to_continuous_pose(gf))
    cs = discrete.CELL_SIZE
    footprint = {(i, j)
                 for i in range(int(t["min_x"] / cs), int(math.ceil(t["max_x"] / cs)))
                 for j in range(int(t["min_y"] / cs), int(math.ceil(t["max_y"] / cs)))}
    io = [(int(math.floor(s.x / cs)), int(math.floor(s.y / cs))) for s in t["io_stations"]]
    return footprint, io


def _in_grid(c):
    return 0 <= c[0] < discrete.GRID_SIZE and 0 <= c[1] < discrete.GRID_SIZE


def _ring(footprint, occupied):
    return {(a + dx, b + dy) for a, b in footprint for dx, dy in _NEIGHBOURS
            if _in_grid((a + dx, b + dy)) and (a + dx, b + dy) not in occupied}


def layout_cells(facilities, genes):
    """Footprint and IO cells of every facility."""
    return [facility_cells(f, genes[3 * i], genes[3 * i + 1], genes[3 * i + 2])
            for i, f in enumerate(facilities)]


def congestion_scores(facilities, genes, conflict):
    """Conflict summed over each facility's surrounding free cells and IO cells."""
    cells = layout_cells(facilities, genes)
    occupied = set().union(*(fp for fp, _ in cells))
    scores = []
    for fp, io in cells:
        around = _ring(fp, occupied) | {c for c in io if _in_grid(c)}
        scores.append(float(sum(conflict[c] for c in around)))
    return np.array(scores)


def selection_probs(scores, pm_pose, eps):
    """Per-facility mutation probability. The mean stays pm_pose (up to the
    clip at 1), so B1 moves as many facilities as the random mutation."""
    n = len(scores)
    total = scores.sum()
    share = scores / total if total > 0 else np.full(n, 1.0 / n)
    w = (1.0 - eps) * share + eps / n
    return np.minimum(1.0, pm_pose * n * w)


def destination_score(fp, io, conflict, unknown):
    """Mean conflict around a candidate pose. Cells whose traffic the current
    map does not describe (the facility's old footprint) are left out."""
    around = [c for c in (_ring(fp, set()) | set(io)) if _in_grid(c) and c not in unknown]
    return float(np.mean([conflict[c] for c in around])) if around else 0.0


def random_pose_change(f, x, y, rot):
    """One move of the original mutation: new x, y or rotation, inside bounds."""
    for _ in range(100):
        mx, my, mrot = x, y, rot
        choice = random.choice(["x", "y", "rot"])
        if choice == "x":
            mx = random.randint(0, discrete.GRID_SIZE - 1)
        elif choice == "y":
            my = random.randint(0, discrete.GRID_SIZE - 1)
        else:
            mrot = random.randint(0, 3)
        if discrete.is_bounds_valid(f, mx, my, mrot):
            return mx, my, mrot
    return x, y, rot


def guided_mutate(genes, facilities, conflict, mode, pm_swap, pm_pose, eps=0.2, n_candidates=4):
    """Mutate a child under mode B1 / B2 / B2r.

    conflict: (18, 18) conflict map of `genes`, or None when the child is not
    a valid layout (then facilities are picked uniformly and B2 picks at random).
    The facility swap is the same as in GeneticAlgorithm.mutate.
    """
    mutated = list(genes)
    n = len(facilities)
    if random.random() < pm_swap and n >= 2:
        i1, i2 = random.sample(range(n), 2)
        g1, g2 = mutated[3 * i1:3 * i1 + 3], mutated[3 * i2:3 * i2 + 3]
        if discrete.is_bounds_valid(facilities[i1], *g2) and discrete.is_bounds_valid(facilities[i2], *g1):
            mutated[3 * i1:3 * i1 + 3], mutated[3 * i2:3 * i2 + 3] = g2, g1

    # The swap may have moved facilities, so score the layout being mutated now
    if conflict is not None:
        probs = selection_probs(congestion_scores(facilities, mutated, conflict), pm_pose, eps)
    else:
        probs = np.full(n, pm_pose)

    cells = layout_cells(facilities, mutated)
    for i in range(n):
        if random.random() >= probs[i]:
            continue
        f = facilities[i]
        x, y, rot = mutated[3 * i:3 * i + 3]
        if mode == "B1":
            mutated[3 * i:3 * i + 3] = random_pose_change(f, x, y, rot)
            continue
        # B2 / B2r: collision-free candidates from the same move distribution
        others = set().union(*(fp for j, (fp, _) in enumerate(cells) if j != i))
        old_fp = cells[i][0]
        candidates = []
        for _ in range(20 * n_candidates):
            pose = random_pose_change(f, x, y, rot)
            if pose == (x, y, rot):
                continue
            fp, io = facility_cells(f, *pose)
            if fp & others or not all(_in_grid(c) for c in fp):
                continue
            candidates.append((pose, fp, io))
            if len(candidates) == n_candidates:
                break
        if not candidates:
            continue
        if mode == "B2" and conflict is not None:
            best = min(candidates, key=lambda c: destination_score(c[1], c[2], conflict, old_fp))
        else:
            best = random.choice(candidates)
        mutated[3 * i:3 * i + 3] = best[0]
        cells[i] = (best[1], best[2])
    return mutated
