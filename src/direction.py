"""One-way aisles: aisle segments, direction rules, strong connectivity and the
per-cell move permissions written to the RHCR grid.

Frame: a layout_info cell (x, y) is (row, col) of the .map file, and the .grid
file lists it as (x=col, y=row). The four moves, in the order of the grid's
weight columns, are therefore
  N = row - 1, W = col - 1, S = row + 1, E = col + 1.

A segment is a maximal straight run (>= 2 cells) of free cells in one row
(horizontal, "h") or one column (vertical, "v"). Every move between two free
cells lies inside exactly one segment, so giving each segment a direction
  0 = both ways, +1 = towards larger col/row (E or S), -1 = towards smaller (W or N)
fixes every move. Cells outside the component that holds the stations, and
segments that touch them, always stay two-way.

The RHCR SORTING scenario draws every task uniformly over Induct x Eject (and
back), so with shortest-path routing the traffic on u->v equals the traffic on
v->u: a net-flow rule would make nothing one-way. The rules here therefore use
the traffic only to rank segments (busiest first) and take the direction from
the parity of the row/column, so neighbouring parallel aisles run opposite ways,
as in a grid of alternating one-way streets.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.flow_cost import station_cells

MOVES = ((-1, 0), (0, -1), (1, 0), (0, 1))  # N, W, S, E
N, W, S, E = range(4)


@dataclass(frozen=True)
class RuleParams:
    """frac: share of the eligible segments (busiest first) made one-way.
    min_len: shortest segment that may become one-way.
    phase_h / phase_v: flip the parity pattern of rows / columns.
    axes: 'hv', 'h' (rows only) or 'v' (columns only)."""
    frac: float = 0.5
    min_len: int = 3
    phase_h: int = 0
    phase_v: int = 0
    axes: str = "hv"


NO_ONE_WAY = RuleParams(frac=0.0)


def free_mask(layout_info):
    X, Y = layout_info["grid_size"]
    free = np.ones((X, Y), dtype=bool)
    for x, y in layout_info["obstacles"]:
        if 0 <= x < X and 0 <= y < Y:
            free[x, y] = False
    return free


def main_component(free, layout_info):
    """Free cells connected (both ways) to the stations."""
    starts = [c for pair in layout_info["agents"] for c in pair]
    seen = np.zeros_like(free)
    queue = deque()
    for c in starts:
        if free[c] and not seen[c]:
            seen[c] = True
            queue.append(c)
    X, Y = free.shape
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < X and 0 <= nc < Y and free[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                queue.append((nr, nc))
    return seen


def find_segments(free):
    """List of (axis, index, cells) with cells ordered by increasing col (h) or row (v)."""
    segs = []
    X, Y = free.shape
    for axis, lines in (("h", [[(r, c) for c in range(Y)] for r in range(X)]),
                        ("v", [[(r, c) for r in range(X)] for c in range(Y)])):
        for index, line in enumerate(lines):
            run = []
            for cell in line + [None]:
                if cell is not None and free[cell]:
                    run.append(cell)
                    continue
                if len(run) >= 2:
                    segs.append((axis, index, run))
                run = []
    return segs


def segment_traffic(layout_info, free, segs):
    """Mean traffic per edge of each segment (both directions together).

    Every ordered pair Induct->Eject and Eject->Induct carries one unit,
    split equally over all its shortest paths (edge betweenness)."""
    inducts, ejects = station_cells(layout_info)
    stations = sorted(set(inducts) | set(ejects))
    X, Y = free.shape
    dist, sigma = {}, {}
    for s in stations:
        d = np.full((X, Y), np.inf)
        g = np.zeros((X, Y))
        d[s], g[s] = 0, 1
        queue = deque([s])
        while queue:
            r, c = queue.popleft()
            for dr, dc in MOVES:
                nr, nc = r + dr, c + dc
                if 0 <= nr < X and 0 <= nc < Y and free[nr, nc]:
                    if d[nr, nc] == np.inf:
                        d[nr, nc] = d[r, c] + 1
                        queue.append((nr, nc))
                    if d[nr, nc] == d[r, c] + 1:
                        g[nr, nc] += g[r, c]
        dist[s], sigma[s] = d, g

    # Undirected edges inside segments: (u, v) with v the next cell
    edges = [(u, v) for _, _, cells in segs for u, v in zip(cells[:-1], cells[1:])]
    U = tuple(np.array([u for u, _ in edges]).T)
    V = tuple(np.array([v for _, v in edges]).T)
    load = np.zeros(len(edges))
    pairs = [(i, e) for i in inducts for e in ejects] + [(e, i) for i in inducts for e in ejects]
    for s, t in pairs:
        dst = dist[s][t]
        if not np.isfinite(dst) or dst == 0:
            continue
        ds, dt, gs, gt = dist[s], dist[t], sigma[s], sigma[t]
        # graph is symmetric, so the distance from a cell to t is dist[t] of that cell
        fwd = (ds[U] + 1 + dt[V] == dst) * gs[U] * gt[V]
        bwd = (ds[V] + 1 + dt[U] == dst) * gs[V] * gt[U]
        load += (fwd + bwd) / gs[t]
    out, k = [], 0
    for _, _, cells in segs:
        n = len(cells) - 1
        out.append(load[k:k + n].mean())
        k += n
    return np.array(out)


def permissions(free, segs, seg_dirs):
    """allow[r, c, m]: the move m (N, W, S, E) out of (r, c) is allowed."""
    X, Y = free.shape
    allow = np.zeros((X, Y, 4), dtype=bool)
    for (axis, _, cells), d in zip(segs, seg_dirs):
        fwd, bwd = (E, W) if axis == "h" else (S, N)
        for u, v in zip(cells[:-1], cells[1:]):
            if d >= 0:
                allow[u][fwd] = True
            if d <= 0:
                allow[v][bwd] = True
    return allow


def _reach(allow, start, reverse=False):
    X, Y, _ = allow.shape
    seen = np.zeros((X, Y), dtype=bool)
    seen[start] = True
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for m, (dr, dc) in enumerate(MOVES):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < X and 0 <= nc < Y) or seen[nr, nc]:
                continue
            # forward: (r,c)->(nr,nc) allowed; reverse: (nr,nc)->(r,c) allowed
            ok = allow[r, c, m] if not reverse else allow[nr, nc, (m + 2) % 4]
            if ok:
                seen[nr, nc] = True
                queue.append((nr, nc))
    return seen


def unreached(allow, comp):
    """Cells of comp not mutually reachable with the rest of their two-way
    component. comp may hold several components (stations in separate
    regions); each one only has to stay strongly connected in itself."""
    bad = np.zeros_like(comp)
    todo = comp.copy()
    two_way = None
    while todo.any():
        start = tuple(np.argwhere(todo)[0])
        if two_way is None:
            two_way = _undirected(allow)
        part = _reach(two_way, start) & comp
        bad |= part & ~(_reach(allow, start) & _reach(allow, start, reverse=True))
        todo &= ~part
    return bad


def _undirected(allow):
    """allow with every move also allowed in the opposite direction."""
    out = allow.copy()
    out[1:, :, N] |= allow[:-1, :, S]
    out[:-1, :, S] |= allow[1:, :, N]
    out[:, 1:, W] |= allow[:, :-1, E]
    out[:, :-1, E] |= allow[:, 1:, W]
    return out


def repair(free, comp, segs, seg_dirs, traffic):
    """Make the main component strongly connected by turning one-way segments
    back to two-way: first those holding an unreached cell (least busy first),
    then any one-way segment (least busy first). Returns the repaired directions."""
    seg_dirs = list(seg_dirs)
    order = np.argsort(traffic, kind="stable")
    while True:
        allow = permissions(free, segs, seg_dirs)
        bad = unreached(allow, comp)
        if not bad.any():
            return seg_dirs, allow
        one_way = [i for i in order if seg_dirs[i] != 0]
        touching = [i for i in one_way if any(bad[c] for c in segs[i][2])]
        seg_dirs[(touching or one_way)[0]] = 0


def rule_directions(segs, traffic, eligible, params):
    """Directions given by a rule: the busiest params.frac of the eligible
    segments become one-way, direction by the parity of their row/column."""
    dirs = [0] * len(segs)
    cand = [i for i in range(len(segs)) if eligible[i] and len(segs[i][2]) >= params.min_len
            and segs[i][0] in params.axes]
    cand.sort(key=lambda i: -traffic[i])
    for i in cand[:int(round(params.frac * len(cand)))]:
        axis, index, _ = segs[i]
        phase = params.phase_h if axis == "h" else params.phase_v
        dirs[i] = 1 if (index + phase) % 2 == 0 else -1
    return dirs


class DirectedLayout:
    """Segments, traffic and eligibility of one layout, to try directions on."""

    def __init__(self, layout_info):
        self.free = free_mask(layout_info)
        self.comp = main_component(self.free, layout_info)
        self.segs = find_segments(self.free)
        self.traffic = segment_traffic(layout_info, self.free, self.segs)
        self.eligible = [all(self.comp[c] for c in cells) for _, _, cells in self.segs]

    def apply(self, seg_dirs):
        """Repaired (seg_dirs, allow)."""
        seg_dirs = [d if ok else 0 for d, ok in zip(seg_dirs, self.eligible)]
        return repair(self.free, self.comp, self.segs, seg_dirs, self.traffic)

    def rule(self, params):
        return self.apply(rule_directions(self.segs, self.traffic, self.eligible, params))


def with_directions(layout_info, seg_dirs, allow):
    """Copy of layout_info carrying the move permissions (used by the RHCR grid
    writer and by a direction-aware surrogate)."""
    info = dict(layout_info)
    info["allow"] = allow
    info["seg_dirs"] = list(seg_dirs)
    info["n_one_way"] = int(sum(d != 0 for d in seg_dirs))
    return info


def apply_rule(layout_info, params):
    """layout_info with the directions of a rule (unchanged when params.frac == 0)."""
    if params.frac <= 0:
        return layout_info
    dl = DirectedLayout(layout_info)
    seg_dirs, allow = dl.rule(params)
    return with_directions(layout_info, seg_dirs, allow)


def d4_allow(allow, k, flip):
    """Transform allow (..., X, Y, 4) like np.rot90(., k, axes=(-3, -2)) followed
    by a flip of the last spatial axis, permuting the move channels to match."""
    out = np.rot90(allow, k, axes=(-3, -2))
    # np.rot90 by +1 sends a move (dr, dc) to (-dc, dr): N->W, W->S, S->E, E->N
    perm = np.arange(4)
    for _ in range(k % 4):
        perm = perm[[E, N, W, S]]  # new N comes from old E, new W from old N, ...
    out = out[..., perm]
    if flip:
        out = out[..., :, ::-1, :][..., [N, E, S, W]]
    return out


def parse_spec(spec):
    """'rule:frac=0.5,min_len=3,phase_h=0,phase_v=0,axes=hv' -> RuleParams,
    'segs:<d0> <d1> ...' -> list of segment directions, '' -> None."""
    if not spec:
        return None
    kind, _, body = spec.partition(":")
    if kind == "rule":
        kw = dict(item.split("=") for item in body.split(",") if item)
        types = {"frac": float, "min_len": int, "phase_h": int, "phase_v": int, "axes": str}
        return RuleParams(**{k: types[k](v) for k, v in kw.items()})
    if kind == "segs":
        return [int(v) for v in body.split()]
    raise ValueError(f"Unknown direction spec '{spec}'")


def rule_spec(params):
    return (f"rule:frac={params.frac:g},min_len={params.min_len},phase_h={params.phase_h},"
            f"phase_v={params.phase_v},axes={params.axes}")


def apply_spec(layout_info, spec):
    """layout_info with the directions of a spec (see parse_spec)."""
    parsed = parse_spec(spec)
    if parsed is None:
        return layout_info
    if isinstance(parsed, RuleParams):
        return apply_rule(layout_info, parsed)
    dl = DirectedLayout(layout_info)
    seg_dirs, allow = dl.apply(parsed)
    return with_directions(layout_info, seg_dirs, allow)


def blocked_moves(layout_info):
    """(X, Y, 4) float32: 1 where a move to a free neighbour is forbidden by a
    one-way aisle. All zeros for a two-way layout. Input of a direction-aware
    Stage 2 (the layout itself already shows which moves hit an obstacle)."""
    free = free_mask(layout_info)
    X, Y = free.shape
    allow = layout_info.get("allow")
    out = np.zeros((X, Y, 4), dtype=np.float32)
    if allow is None:
        return out
    nb = np.zeros((X, Y, 4), dtype=bool)
    nb[1:, :, N] = free[1:] & free[:-1]
    nb[:-1, :, S] = free[:-1] & free[1:]
    nb[:, 1:, W] = free[:, 1:] & free[:, :-1]
    nb[:, :-1, E] = free[:, :-1] & free[:, 1:]
    out[nb & ~allow] = 1.0
    return out


def local_search(evaluate_batch, items, rounds, proposals, rng):
    """Hill climbing over segment directions, all layouts at once.

    items: list of (layout_info with directions, DirectedLayout, score, result)
    where score is what is maximized (the GA uses predicted completed tasks).
    Each round tries `proposals` single-segment changes per layout (repaired),
    scores all of them in one evaluate_batch call, and keeps the best one per
    layout if it beats the current score. Returns [(seg_dirs, score, result)]."""
    state = [(info, list(info["seg_dirs"]), score, res) for info, _, score, res in items]
    dls = [dl for _, dl, _, _ in items]
    for _ in range(rounds):
        trials = []
        for i, ((info, dirs, _, _), dl) in enumerate(zip(state, dls)):
            cand = [j for j, ok in enumerate(dl.eligible) if ok]
            for _ in range(proposals if cand else 0):
                j = rng.choice(cand)
                new = list(dirs)
                new[j] = rng.choice([d for d in (-1, 0, 1) if d != dirs[j]])
                seg_dirs, allow = dl.apply(new)
                trials.append((i, seg_dirs, with_directions(info, seg_dirs, allow)))
        if not trials:
            break
        results = evaluate_batch([t[2] for t in trials])
        for (i, seg_dirs, _), r in zip(trials, results):
            if r is not None and r["completed_tasks"] > state[i][2]:
                state[i] = (state[i][0], seg_dirs, r["completed_tasks"], r)
    return [(dirs, score, res) for _, dirs, score, res in state]
