import random
import os
import json
import time
import hashlib
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
import src.facility as facility
import src.discrete as discrete
import src.mapf_problem as mapf_problem
import src.evaluator as evaluator


def _file_digest(*paths):
    """Short hash of the contents of the given files (used in cache keys)."""
    h = hashlib.sha1()
    for path in paths:
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
    return h.hexdigest()[:8]


# Rule-parameter genes (direction_genes): (low, high) of each
#   frac*10, min_len, phase_h, phase_v, axes (0 hv, 1 h, 2 v)
DIR_GENES = ((0, 10), (2, 8), (0, 1), (0, 1), (0, 2))


def decode_dir_genes(g):
    from src.direction import RuleParams
    return RuleParams(frac=g[0] / 10, min_len=g[1], phase_h=g[2], phase_v=g[3], axes=("hv", "h", "v")[g[4]])


class GeneticAlgorithm:
    def __init__(self, facilities_path, flows_path, pop_size, generations,
                 pc, pm_swap, pm_pose, tournament_size, elite_size,
                 lifelong_exe, metric, target_step, cache_file, output_dir,
                 crossover_mode="hybrid", seed=None, solver="ASTAR", init_target_step=None,
                 stagnation_patience=None, enable_timeout=False, timeout_seconds=3600, num_agents=10, disable_cache=False, num_workers=1,
                 use_surrogate=False, heatmap_model_path="model/heatmap_predictor.keras",
                 throughput_model_path="model/throughput_predictor.keras", surrogate_batch_size=256,
                 stop_on_majority_wait=False, surrogate_step=None, rhcr_seed=0,
                 mutation_mode="random", guide_eps=0.2, guide_candidates=4,
                 dump_population_every=0, dump_top=20,
                 objective_agents=None, objective_refs=None, objective_agg="mean",
                 direction_rule=None, direction_genes=False, pm_dir=0.1, dir_search=None,
                 online_update=None, resume=False):
        
        self.seed = seed
        if seed is not None and seed >= 0:
            import random
            random.seed(seed)
            try:
                import numpy as np
                np.random.seed(seed)
            except ImportError:
                pass
            print(f"Random seed set in GA: {seed}")
        
        self.facilities = facility.load_facilities_from_file(facilities_path)
        self.flow = facility.load_flow_pair_from_file(flows_path)
        # Genes 0 .. n_place-1 place the facilities (x, y, rot each). One-way
        # aisles (src/direction.py), all off by default:
        #   direction_rule:  fixed RuleParams applied to every layout
        #   direction_genes: DIR_GENES extra genes at the end of the individual
        #                    give the rule parameters (searched by the GA)
        #   dir_search:      dict(top_k, rounds, proposals[, init, proposal_model]):
        #                    local search over segment directions on the
        #                    surrogate for the top_k layouts of each generation
        self.n_place = 3 * len(self.facilities)
        self.direction_rule = direction_rule
        self.direction_genes = direction_genes
        self.pm_dir = pm_dir
        self.dir_search = dir_search
        self.dir_memory = {}  # dir_search: layout key -> best segment directions found so far
        self.last_dirs = {}   # cache key -> segment directions used in its last evaluation
        self.dir_rng = random.Random(seed)
        self.proposer = None
        if dir_search and not use_surrogate:
            raise ValueError("The direction search needs the surrogate (--use_surrogate).")
        if dir_search and dir_search.get("init") == "model":
            from src.direction_proposal import DirectionProposer
            self.proposer = DirectionProposer(dir_search["proposal_model"], heatmap_model_path)
        self.pop_size = pop_size
        self.generations = generations
        self.pc = pc
        self.pm_swap = pm_swap
        self.pm_pose = pm_pose
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.crossover_mode = crossover_mode
        self.metric = metric
        self.max_target_step = target_step
        self.current_target_step = init_target_step if init_target_step is not None else target_step
        self.stagnation_patience = stagnation_patience if stagnation_patience is not None else 999999
        self.target_step = self.current_target_step  # For backward compatibility
        self.cache_file = cache_file
        self.output_dir = os.path.abspath(output_dir)
        # Restart an interrupted run (2026-11-13): the GA's only randomness is the
        # global RNG (seeded) used by the GA operators, and RHCR results come from the
        # fitness cache, so replaying from generation 0 with the same seed and cache
        # reproduces the finished generations without running RHCR; see run()
        self.resume = resume
        self.solver = solver
        self.enable_timeout = enable_timeout
        self.timeout_seconds = timeout_seconds
        self.num_agents = num_agents
        self.disable_cache = disable_cache
        self.num_workers = max(1, num_workers)
        self.use_surrogate = use_surrogate
        # Heatmap-guided mutation (src/guided_mutation.py); "random" is the original
        self.mutation_mode = mutation_mode
        self.guide_eps = guide_eps
        self.guide_candidates = guide_candidates
        self.guide_seconds = 0.0
        self._guide_accept = 0.25  # running share of guided children that are valid
        # Save the best individuals of the population every N generations to
        # population_log.csv (Step 5: training data from the GA's region); 0 = off
        self.dump_population_every = dump_population_every
        self.dump_top = dump_top
        if mutation_mode != "random" and not use_surrogate:
            raise ValueError("Guided mutation needs the surrogate's heatmaps (--use_surrogate).")
        # The surrogate predicts completed tasks over the fixed horizon it was
        # trained on, independent of current_target_step.
        self.surrogate_step = surrogate_step if surrogate_step is not None else target_step
        
        if use_surrogate:
            if metric not in ("throughput", "completed_tasks"):
                raise ValueError("The surrogate currently supports only metric='throughput' or 'completed_tasks'.")
            from src.surrogate import SurrogateEvaluator
            self.evaluator = SurrogateEvaluator(
                heatmap_model_path=heatmap_model_path,
                throughput_model_path=throughput_model_path,
                target_step=self.surrogate_step,
                batch_size=surrogate_batch_size,
                num_agents=num_agents,
                objective_agents=objective_agents,
                objective_refs=objective_refs,
                objective_agg=objective_agg,
            )
            self.solver = "SURROGATE"
        elif metric == "flow_cost":
            # Classical FLP objective (mean Induct-Eject distance), no simulation
            from src.flow_cost import FlowCostEvaluator
            self.evaluator = FlowCostEvaluator()
            self.solver = "FLP"
        elif self.solver == "LLLG":
            self.evaluator = evaluator.LLLGEvaluator(lifelong_exe="/home/suzlab/search/lllg/build/main", tmp_dir=os.path.join(self.output_dir, "tmp"), solver=solver, num_agents=num_agents)
        else:
            self.evaluator = evaluator.RHCREvaluator(
                lifelong_exe=lifelong_exe,
                tmp_dir=os.path.join(self.output_dir, "tmp"),
                solver=solver,
                num_agents=num_agents,
                stop_on_majority_wait=stop_on_majority_wait,
                seed=rhcr_seed,
            )

        # Everything besides solver/step/genes that changes an evaluation result.
        # It is part of the cache key so that runs with other conditions never
        # reuse each other's results.
        if use_surrogate:
            self.cache_context = "m-" + _file_digest(heatmap_model_path, throughput_model_path)
            if self.evaluator.objective_agents:
                ev = self.evaluator
                self.cache_context += "-" + ev.objective_agg + "".join(
                    f"-a{n}r{ev.objective_refs[n]:g}" for n in ev.objective_agents)
            elif self.evaluator.agents_input:
                self.cache_context += f"-a{num_agents}"
        elif metric == "flow_cost":
            self.cache_context = "flp-f" + _file_digest(facilities_path, flows_path)
        else:
            self.cache_context = f"a{num_agents}-s{rhcr_seed}-f{_file_digest(facilities_path, flows_path)}"
            if stop_on_majority_wait:
                self.cache_context += "-w"

        if direction_rule is not None:
            from src.direction import rule_spec
            self.cache_context += "-dir" + rule_spec(direction_rule)[5:].replace(":", "")
        if direction_genes:
            self.cache_context += "-dirgenes"
        if dir_search:
            self.cache_context += "-dirsearch"

        # Load cache (keys are "SOLVER:target_step:context:gene1,gene2,...")
        # Entries written before the context was added are kept in the file
        # under the "legacy" context but are never hit.
        self.cache = {}
        if not self.disable_cache and cache_file and os.path.exists(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    cached_data = json.load(f)
                    for k, v in cached_data.items():
                        parts = k.split(':')
                        if len(parts) == 4:
                            # Format: "SOLVER:target_step:context:gene1,gene2,..."
                            cache_key = (parts[0], int(parts[1]), parts[2]) + tuple(map(int, parts[3].split(',')))
                        elif len(parts) == 3:
                            # Old format: "SOLVER:target_step:gene1,gene2,..."
                            cache_key = (parts[0], int(parts[1]), "legacy") + tuple(map(int, parts[2].split(',')))
                        elif len(parts) == 2:
                            # Old format: "SOLVER:gene1,gene2,..."
                            cache_key = (parts[0], self.max_target_step, "legacy") + tuple(map(int, parts[1].split(',')))
                        else:
                            # Oldest format: "gene1,gene2,..." — unknown solver
                            cache_key = ('LEGACY', self.max_target_step, "legacy") + tuple(map(int, k.split(',')))
                        self.cache[cache_key] = v
                print(f"Loaded {len(self.cache)} entries from cache file: {cache_file}")
            except Exception as e:
                print(f"Failed to load cache: {e}")
                self.cache = {}
                
        os.makedirs(self.output_dir, exist_ok=True)

        # Update the surrogate during the run with RHCR labels of its own
        # individuals (src/online_update.py); online_update = OnlineUpdater kwargs
        self.updater = None
        if online_update:
            from src.online_update import OnlineUpdater
            self.updater = OnlineUpdater(self, lifelong_exe=lifelong_exe,
                                         target_step=self.surrogate_step, seed=seed if seed is not None else 0,
                                         **online_update)

    def _load_previous_log(self, log_path):
        """{generation: (time_seconds, best_genes)} and the last time of an interrupted
        run. The log is kept as evolution_log.prev.csv (the longer one, if resumed twice)."""
        prev_path = log_path.replace(".csv", ".prev.csv")

        def read(path):
            if not os.path.exists(path):
                return {}
            rows = {}
            with open(path) as f:
                header = f.readline().strip().split(",")
                t_col = header.index("time_seconds")
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) == len(header):
                        rows[int(parts[0])] = (float(parts[t_col]), list(map(int, parts[-1].split())))
            return rows

        cur, prev = read(log_path), read(prev_path)
        if len(cur) >= len(prev) and cur:
            os.replace(log_path, prev_path)
            prev = cur
        if not prev:
            print("*** Resume: no previous evolution_log.csv, starting from scratch ***")
            return {}, 0.0
        print(f"*** Resume: replaying {len(prev)} generations of {prev_path} from the cache ***")
        return prev, max(t for t, _ in prev.values())

    def save_cache(self):
        if self.disable_cache or not self.cache_file:
            return
        try:
            serializable_cache = {}
            for k, v in self.cache.items():
                # k is (solver, target_step, context, gene1, gene2, ...)
                solver_name, step_val, context = k[0], k[1], k[2]
                genes_str = ",".join(map(str, k[3:]))
                serializable_cache[f"{solver_name}:{step_val}:{context}:{genes_str}"] = v
            # write then rename, so a run killed while saving keeps the old file
            tmp_path = self.cache_file + ".tmp"
            with open(tmp_path, 'w') as f:
                json.dump(serializable_cache, f, indent=2)
            os.replace(tmp_path, self.cache_file)
        except Exception as e:
            print(f"Failed to save cache: {e}")

    def _cache_key(self, genes):
        return (self.solver, self.current_target_step, self.cache_context) + tuple(genes)

    def generate_random_individual(self):
        num_facilities = len(self.facilities)
        genes = []
        for f in self.facilities:
            valid = False
            while not valid:
                x = random.randint(0, discrete.GRID_SIZE - 1)
                y = random.randint(0, discrete.GRID_SIZE - 1)
                rot = random.randint(0, 3)
                if discrete.is_bounds_valid(f, x, y, rot):
                    valid = True
            genes.extend([x, y, rot])
        if self.direction_genes:
            genes.extend(random.randint(lo, hi) for lo, hi in DIR_GENES)
        return genes

    def generate_initial_population(self):
        population = []
        attempts = 0
        print(f"Generating initial population of size {self.pop_size}...")
        while len(population) < self.pop_size:
            genes = self.generate_random_individual()
            poses = discrete.genes_to_grid_poses(genes[:self.n_place])
            
            if discrete.has_collision(self.facilities, poses):
                continue
                
            layout = discrete.to_continuous_layout(self.facilities, poses)
            if mapf_problem.create_layout(layout, self.flow, discrete.CELL_SIZE) is not None:
                population.append(genes)
                if len(population) % 10 == 0:
                    print(f"Generated {len(population)}/{self.pop_size} valid individuals")
            attempts += 1
            if attempts > 100000 and len(population) == 0:
                raise ValueError("Could not generate any valid individuals. Please check facility bounds/flow.")
        return population

    def evaluate_fitness(self, genes, individual_id):
        key = self._cache_key(genes)
        if not self.disable_cache and key in self.cache:
            res = self.cache[key]
            if res is None:
                return 2000.0
            return self._calculate_score_from_metrics(res)

        layout_info, penalty = self._build_layout_info(genes, key)
        if layout_info is None:
            return penalty

        res = self.evaluator.evaluate(layout_info, individual_id, target_step=self.current_target_step)
        
        if not self.disable_cache:
            self.cache[key] = res
        
        if res is None:
            return 300.0
            
        return self._calculate_score_from_metrics(res)

    def _build_layout_info(self, genes, key):
        """Return (layout_info, None), or (None, penalty) for an invalid layout."""
        poses = discrete.genes_to_grid_poses(genes[:self.n_place])

        if discrete.has_collision(self.facilities, poses):
            if not self.disable_cache:
                self.cache[key] = None
            return None, 1000.0

        layout = discrete.to_continuous_layout(self.facilities, poses)
        layout_info = mapf_problem.create_layout(layout, self.flow, discrete.CELL_SIZE)
        if layout_info is None:
            if not self.disable_cache:
                self.cache[key] = None
            return None, 500.0
        return self._with_directions(layout_info, genes, key), None

    def _rule_of(self, genes):
        """RuleParams for this individual, or None (two-way only)."""
        if self.direction_genes:
            return decode_dir_genes(genes[self.n_place:])
        return self.direction_rule

    def _with_directions(self, layout_info, genes, key):
        """layout_info with this individual's one-way aisles (if any)."""
        from src import direction
        rule = self._rule_of(genes)
        if self.dir_search:
            dl = direction.DirectedLayout(layout_info)
            start = self.dir_memory.get(tuple(genes))
            if start is None:
                if self.proposer is not None:
                    start = self.proposer.propose(layout_info, dl)
                else:
                    start = direction.rule_directions(dl.segs, dl.traffic, dl.eligible, rule or direction.NO_ONE_WAY)
            seg_dirs, allow = dl.apply(start)
            info = direction.with_directions(layout_info, seg_dirs, allow)
            info["_dl"] = dl
        elif rule is not None and rule.frac > 0:
            info = direction.apply_rule(layout_info, rule)
        else:
            info = layout_info
        self.last_dirs[key] = info.get("seg_dirs")
        return info

    def evaluate_population_batch(self, population):
        """Evaluate a whole generation with one batched call (surrogate or flow_cost)."""
        fitnesses = [None] * len(population)
        pending = {}  # key -> (layout_info, indices of individuals sharing it)
        for idx, genes in enumerate(population):
            key = self._cache_key(genes)
            if key in pending:
                pending[key][1].append(idx)
                continue
            if not self.disable_cache and key in self.cache:
                fitnesses[idx] = self.evaluate_fitness(genes, None)
                continue
            layout_info, penalty = self._build_layout_info(genes, key)
            if layout_info is None:
                fitnesses[idx] = penalty
                continue
            pending[key] = (layout_info, [idx])

        results = self.evaluator.evaluate_batch([info for info, _ in pending.values()])
        if self.dir_search:
            results = self._search_directions(population, pending, results)
        for (key, (_, indices)), res in zip(pending.items(), results):
            if not self.disable_cache:
                self.cache[key] = res
            # None = failed evaluation, same penalty as evaluate_fitness
            fitness = 300.0 if res is None else self._calculate_score_from_metrics(res)
            for idx in indices:
                fitnesses[idx] = fitness
        return fitnesses

    def _search_directions(self, population, pending, results):
        """Local search over segment directions (src/direction.local_search)
        for the top_k pending layouts. The directions found are remembered per
        individual, so an elite starts the next generation from them."""
        from src import direction
        cfg = self.dir_search
        items = list(pending.items())
        score = [(-1.0 if r is None else r["completed_tasks"]) for r in results]
        top = sorted(range(len(items)), key=lambda i: -score[i])[:cfg["top_k"]]
        found = direction.local_search(
            self.evaluator.evaluate_batch,
            [(items[i][1][0], items[i][1][0]["_dl"], score[i], results[i]) for i in top],
            cfg["rounds"], cfg["proposals"], self.dir_rng)
        results = list(results)
        for i, (dirs, _, r) in zip(top, found):
            key, (_, indices) = items[i]
            results[i] = r
            self.last_dirs[key] = dirs
            for idx in indices:
                self.dir_memory[tuple(population[idx])] = dirs
        return results

    def _calculate_score_from_metrics(self, res):
        if self.metric == "throughput":
            # Completed tasks per timestep
            step = self.surrogate_step if self.use_surrogate else self.current_target_step
            return -float(res['completed_tasks']) / step
        elif self.metric == "completed_tasks":
            return -float(res['completed_tasks'])
        elif self.metric == "cost":
            return float(res['total_cost'])
        elif self.metric == "runtime":
            return float(res['total_runtime'])
        elif self.metric == "flow_cost":
            # Mean shortest-path distance over Induct x Eject pairs (minimised)
            return float(res['uniform_sp'])
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def tournament_selection(self, population, fitnesses):
        selected = []
        t_size = min(self.tournament_size, len(population))
        for _ in range(len(population)):
            candidates = random.sample(list(zip(population, fitnesses)), t_size)
            best_candidate = min(candidates, key=lambda item: item[1])
            selected.append(best_candidate[0])
        return selected

    def crossover(self, parent1, parent2):
        if random.random() > self.pc:
            return parent1.copy(), parent2.copy()
            
        num_facilities = len(self.facilities)
        if num_facilities < 2:
            return parent1.copy(), parent2.copy()
            
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        mode = self.crossover_mode
        if mode == "hybrid":
            # 80% chance of facility-level uniform crossover, 20% chance of element-level uniform crossover
            mode = "uniform_element" if random.random() < 0.2 else "uniform_facility"
            
        if mode == "two_point_facility":
            pt1 = random.randint(0, num_facilities - 1)
            pt2 = random.randint(0, num_facilities - 1)
            if pt1 > pt2:
                pt1, pt2 = pt2, pt1
            for f_idx in range(pt1, pt2 + 1):
                idx = f_idx * 3
                child1[idx:idx+3] = parent2[idx:idx+3]
                child2[idx:idx+3] = parent1[idx:idx+3]
                
        elif mode == "uniform_facility":
            # Swap whole facility configurations (x, y, rot) with 50% probability
            for f_idx in range(num_facilities):
                if random.random() < 0.5:
                    idx = f_idx * 3
                    child1[idx:idx+3] = parent2[idx:idx+3]
                    child2[idx:idx+3] = parent1[idx:idx+3]
                    
        elif mode == "uniform_element":
            # Swap individual elements (x, y, or rot) with 50% probability,
            # but only if the swapped results remain within valid bounds (bounds-safety check)
            for f_idx in range(num_facilities):
                f = self.facilities[f_idx]
                idx = f_idx * 3
                
                for offset in range(3):
                    if random.random() < 0.5:
                        val1 = child1[idx + offset]
                        val2 = child2[idx + offset]
                        
                        # Validate if the swap results in boundary-safe configurations for both children
                        c1_x = val2 if offset == 0 else child1[idx]
                        c1_y = val2 if offset == 1 else child1[idx+1]
                        c1_rot = val2 if offset == 2 else child1[idx+2]
                        
                        c2_x = val1 if offset == 0 else child2[idx]
                        c2_y = val1 if offset == 1 else child2[idx+1]
                        c2_rot = val1 if offset == 2 else child2[idx+2]
                        
                        if (discrete.is_bounds_valid(f, c1_x, c1_y, c1_rot) and 
                            discrete.is_bounds_valid(f, c2_x, c2_y, c2_rot)):
                            child1[idx + offset] = val2
                            child2[idx + offset] = val1

        if self.direction_genes:
            # Rule-parameter genes: uniform crossover
            for i in range(self.n_place, len(child1)):
                if random.random() < 0.5:
                    child1[i], child2[i] = child2[i], child1[i]
                            
        return child1, child2

    def mutate(self, genes):
        mutated = genes.copy()
        num_facilities = len(self.facilities)
        
        if random.random() < self.pm_swap and num_facilities >= 2:
            idx1 = random.randint(0, num_facilities - 1)
            idx2 = random.randint(0, num_facilities - 1)
            while idx1 == idx2:
                idx2 = random.randint(0, num_facilities - 1)
                
            f1 = self.facilities[idx1]
            f2 = self.facilities[idx2]
            
            p1_start = idx1 * 3
            p2_start = idx2 * 3
            
            g1 = mutated[p1_start:p1_start+3]
            g2 = mutated[p2_start:p2_start+3]
            
            if discrete.is_bounds_valid(f1, g2[0], g2[1], g2[2]) and discrete.is_bounds_valid(f2, g1[0], g1[1], g1[2]):
                mutated[p1_start:p1_start+3] = g2
                mutated[p2_start:p2_start+3] = g1
            
        for i in range(num_facilities):
            if random.random() < self.pm_pose:
                idx = i * 3
                f = self.facilities[i]
                
                valid = False
                attempts = 0
                while not valid and attempts < 100:
                    mx, my, mrot = mutated[idx], mutated[idx+1], mutated[idx+2]
                    mutation_choice = random.choice(['x', 'y', 'rot'])
                    if mutation_choice == 'x':
                        mx = random.randint(0, discrete.GRID_SIZE - 1)
                    elif mutation_choice == 'y':
                        my = random.randint(0, discrete.GRID_SIZE - 1)
                    else:
                        mrot = random.randint(0, 3)
                        
                    if discrete.is_bounds_valid(f, mx, my, mrot):
                        mutated[idx] = mx
                        mutated[idx+1] = my
                        mutated[idx+2] = mrot
                        valid = True
                    attempts += 1

        if self.direction_genes:
            for (lo, hi), i in zip(DIR_GENES, range(self.n_place, len(mutated))):
                if random.random() < self.pm_dir:
                    mutated[i] = random.randint(lo, hi)
                    
        return mutated

    def _layout_info_or_none(self, genes):
        poses = discrete.genes_to_grid_poses(genes[:self.n_place])
        if discrete.has_collision(self.facilities, poses):
            return None
        layout = discrete.to_continuous_layout(self.facilities, poses)
        return mapf_problem.create_layout(layout, self.flow, discrete.CELL_SIZE)

    def _fill_offspring_guided(self, selected, next_generation):
        """Fill next_generation with crossover children mutated under the
        heatmap guidance. Children are made in batches so that their conflict
        maps (before mutation) come from one Stage 1 call."""
        from src.guided_mutation import guided_mutate
        failed_rounds = 0
        while len(next_generation) < self.pop_size:
            # Only a share of the children are valid layouts after mutation
            # (about 1 in 10 for B1, 1 in 4 for B2), so draw enough for the
            # running acceptance rate: one Stage 1 call per generation instead
            # of many. Children are still taken in order, as in the random mutation.
            need = self.pop_size - len(next_generation)
            n_pairs = math.ceil(1.5 * need / (2 * self._guide_accept))
            parents = [(random.choice(selected), random.choice(selected)) for _ in range(n_pairs)]
            children = [c for p1, p2 in parents for c in self.crossover(p1, p2)]
            infos = [self._layout_info_or_none(c) for c in children]
            valid = [i for i, info in enumerate(infos) if info is not None]
            conflict = [None] * len(children)
            for i, cmap in zip(valid, self.evaluator.conflict_maps([infos[i] for i in valid])):
                conflict[i] = cmap

            added = False
            tried = 0
            for child, cmap in zip(children, conflict):
                if len(next_generation) >= self.pop_size:
                    break
                tried += 1
                child = guided_mutate(child, self.facilities, cmap, self.mutation_mode, self.pm_swap,
                                      self.pm_pose, self.guide_eps, self.guide_candidates)
                if self._layout_info_or_none(child) is not None:
                    next_generation.append(child)
                    added = True
            accepted = len(next_generation) - (self.pop_size - need)
            self._guide_accept = max(0.02, 0.5 * self._guide_accept + 0.5 * accepted / tried)
            failed_rounds = 0 if added else failed_rounds + 1
            if failed_rounds > 100:
                # Same fallback as the random mutation: clone the parents
                for p in parents[0]:
                    if len(next_generation) < self.pop_size:
                        next_generation.append(p.copy())
                failed_rounds = 0

    def _reevaluate_with_pbs(self, genes, gen):
        """Re-evaluate a layout with pbs solver to record the actual task count."""
        try:
            poses = discrete.genes_to_grid_poses(genes[:self.n_place])
            layout = discrete.to_continuous_layout(self.facilities, poses)
            layout_info = mapf_problem.create_layout(layout, self.flow, discrete.CELL_SIZE)
            if layout_info is None:
                return None
            
            res = self.evaluator.evaluate(
                layout_info,
                f"pbs_reeval_gen{gen}",
                target_step=self.current_target_step,
                solver_override="pbs"
            )
            if res is None:
                return None
            return res['completed_tasks']
        except Exception as e:
            print(f"Warning: pbs re-evaluation failed for gen {gen}: {e}")
            return None

    def _dump_population(self, gen, population, fitnesses):
        """Append the dump_top best distinct individuals of this generation to population_log.csv."""
        path = os.path.join(self.output_dir, "population_log.csv")
        new_file = not os.path.exists(path) or gen == 0
        seen = set()
        with open(path, "w" if new_file else "a") as f:
            if new_file:
                f.write("generation,rank,fitness,genes\n")
            for k in sorted(range(len(population)), key=lambda k: fitnesses[k]):
                key = tuple(population[k])
                if key in seen:
                    continue
                seen.add(key)
                f.write(f"{gen},{len(seen) - 1},{fitnesses[k]},{' '.join(map(str, population[k]))}\n")
                if len(seen) >= self.dump_top:
                    break

    def run(self):
        population = self.generate_initial_population()
        
        log_path = os.path.join(self.output_dir, "evolution_log.csv")
        # --resume: rows of the interrupted run, replayed generation by generation
        prev_rows, prev_time = self._load_previous_log(log_path) if self.resume else ({}, 0.0)
        replay_end = None
        with open(log_path, 'w') as f:
            if self.solver == "ASTAR":
                f.write("generation,best_fitness,avg_fitness,cache_hits,time_seconds,pbs_tasks,best_genes\n")
            else:
                f.write("generation,best_fitness,avg_fitness,cache_hits,time_seconds,best_genes\n")
            
        best_overall_genes = None
        best_overall_fitness = float('inf')
        
        start_time = time.time()
        pbs_reeval_total_time = 0.0  # Track pbs re-evaluation time separately
        prev_best_genes = None  # Track previous generation's best genes
        prev_pbs_tasks = None  # Cache previous pbs result
        
        stagnation_counter = 0
        prev_gen_best_fitness = float('inf')
        prev_time_seen = 0.0

        for gen in range(self.generations):
            gen_start_time = time.time()
            
            fitnesses = []
            cache_hits = 0
            
            # Count cache hits first
            for ind in population:
                key = self._cache_key(ind)
                if not self.disable_cache and key in self.cache:
                    cache_hits += 1
            
            if self.use_surrogate or self.metric == "flow_cost":
                # Batched CNN inference (or FLP cost) over the whole generation
                fitnesses = self.evaluate_population_batch(population)
            elif self.num_workers > 1:
                # Parallel evaluation using ThreadPoolExecutor
                fitnesses = [None] * len(population)
                with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                    future_to_idx = {}
                    for idx, ind in enumerate(population):
                        future = executor.submit(self.evaluate_fitness, ind, f"gen{gen}_ind{idx}")
                        future_to_idx[future] = idx
                    for future in as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        fitnesses[idx] = future.result()
            else:
                # Sequential evaluation
                for idx, ind in enumerate(population):
                    fit = self.evaluate_fitness(ind, f"gen{gen}_ind{idx}")
                    fitnesses.append(fit)
                
            if self.updater is not None:
                # may label + fine-tune + re-score this generation; labelled individuals get their RHCR value
                fitnesses = self.updater.step(gen, population, fitnesses)

            best_idx = fitnesses.index(min(fitnesses))
            best_fitness = fitnesses[best_idx]
            best_genes = population[best_idx]
            avg_fitness = sum(fitnesses) / len(fitnesses)
            
            if best_fitness < best_overall_fitness:
                best_overall_fitness = best_fitness
                best_overall_genes = best_genes.copy()
                
            # Exclude pbs re-evaluation time from elapsed
            elapsed = time.time() - start_time - pbs_reeval_total_time
            prev_row = prev_rows.get(gen)
            if prev_row is not None:
                if prev_row[1] != list(best_genes):
                    print(f"*** Resume: generation {gen} differs from the interrupted run; "
                          f"continuing from here without replay ***")
                    prev_rows = {}
                    prev_row = None
                    prev_time = max(prev_time_seen, 0.0)
            if prev_row is not None:
                elapsed = prev_row[0]  # keep the interrupted run's clock
                prev_time_seen = elapsed
            elif self.resume:
                if replay_end is None:
                    replay_end = time.time()
                    print(f"*** Resume: replayed {gen} generations from the cache; continuing ***")
                elapsed = prev_time + (time.time() - replay_end)
            
            # When solver is ASTAR, re-evaluate the best layout with pbs to record actual task count
            # Skip if best genes are unchanged from the previous generation
            pbs_tasks = None
            # if self.solver == "ASTAR":
            #     if prev_best_genes is not None and best_genes == prev_best_genes:
            #         pbs_tasks = prev_pbs_tasks
            #         print(f"  [pbs re-eval skipped: best genes unchanged from previous generation]")
            #     else:
            #         pbs_reeval_start = time.time()
            #         pbs_tasks = self._reevaluate_with_pbs(best_genes, gen)
            #         pbs_reeval_total_time += time.time() - pbs_reeval_start
            #     prev_best_genes = best_genes.copy()
            #     prev_pbs_tasks = pbs_tasks
            
            if pbs_tasks is not None:
                print(f"Gen {gen:02d}/{self.generations:02d}: Best Fitness = {best_fitness:.4f}, Avg = {avg_fitness:.4f}, pbs Tasks = {pbs_tasks}, Cache Hits = {cache_hits}/{self.pop_size}, Time = {elapsed:.2f}s")
            else:
                print(f"Gen {gen:02d}/{self.generations:02d}: Best Fitness = {best_fitness:.4f}, Avg = {avg_fitness:.4f}, Cache Hits = {cache_hits}/{self.pop_size}, Time = {elapsed:.2f}s")
            
            best_genes_str = " ".join(map(str, best_genes))
            with open(log_path, 'a') as f:
                if self.solver == "ASTAR":
                    pbs_tasks_str = str(pbs_tasks) if pbs_tasks is not None else "N/A"
                    f.write(f"{gen},{best_fitness},{avg_fitness},{cache_hits},{elapsed:.2f},{pbs_tasks_str},{best_genes_str}\n")
                else:
                    f.write(f"{gen},{best_fitness},{avg_fitness},{cache_hits},{elapsed:.2f},{best_genes_str}\n")
                
            if self.direction_rule is not None or self.direction_genes or self.dir_search:
                best_key = self._cache_key(best_genes)
                if best_key not in self.last_dirs:
                    # cache hit: the layout was not rebuilt this generation
                    self._build_layout_info(best_genes, best_key)
                dirs = self.last_dirs.get(best_key)
                dir_log = os.path.join(self.output_dir, "directions_log.csv")
                with open(dir_log, "w" if gen == 0 else "a") as f:
                    if gen == 0:
                        f.write("generation,n_one_way,directions\n")
                    spec = "segs:" + " ".join(map(str, dirs)) if dirs is not None else ""
                    f.write(f"{gen},{sum(d != 0 for d in dirs or [])},{spec}\n")
                self.last_dirs = {}

            if self.dump_population_every > 0 and (gen % self.dump_population_every == 0 or gen == self.generations - 1):
                self._dump_population(gen, population, fitnesses)

            self.save_cache()
            
            if self.enable_timeout and elapsed >= self.timeout_seconds:
                print(f"*** Timeout reached ({elapsed:.2f}s >= {self.timeout_seconds}s). Stopping search early. ***")
                break
                
            # Stagnation logic
            if best_fitness < prev_gen_best_fitness:
                prev_gen_best_fitness = best_fitness
                stagnation_counter = 0
            else:
                stagnation_counter += 1

            if stagnation_counter >= self.stagnation_patience and self.current_target_step < self.max_target_step:
                print(f"*** Stagnation detected ({stagnation_counter} gens). Increasing simulation_time from {self.current_target_step} to {self.max_target_step} ***")
                self.current_target_step = self.max_target_step
                self.target_step = self.current_target_step
                stagnation_counter = 0
                prev_gen_best_fitness = float('inf')
                best_overall_fitness = float('inf')
                best_overall_genes = None
            
            selected = self.tournament_selection(population, fitnesses)
            
            next_generation = []
            
            sorted_indices = sorted(range(len(fitnesses)), key=lambda k: fitnesses[k])
            for k in range(min(self.elite_size, len(population))):
                next_generation.append(population[sorted_indices[k]].copy())
                
            if self.mutation_mode != "random":
                # Fills next_generation, so the loop below does nothing
                guide_start = time.time()
                self._fill_offspring_guided(selected, next_generation)
                self.guide_seconds += time.time() - guide_start

            attempts = 0
            while len(next_generation) < self.pop_size:
                p1 = random.choice(selected)
                p2 = random.choice(selected)
                
                c1, c2 = self.crossover(p1, p2)
                c1 = self.mutate(c1)
                c2 = self.mutate(c2)
                
                added = False
                for child in [c1, c2]:
                    if len(next_generation) >= self.pop_size:
                        break
                    poses = discrete.genes_to_grid_poses(child[:self.n_place])
                    if not discrete.has_collision(self.facilities, poses):
                        layout = discrete.to_continuous_layout(self.facilities, poses)
                        if mapf_problem.create_layout(layout, self.flow, discrete.CELL_SIZE) is not None:
                            next_generation.append(child)
                            added = True
                            
                if not added:
                    attempts += 1
                    if attempts > 1000:
                        # Fallback to cloning parents if we fail to generate valid offspring after 1000 attempts
                        next_generation.append(p1.copy())
                        if len(next_generation) < self.pop_size:
                            next_generation.append(p2.copy())
                        attempts = 0
                    
            population = next_generation
            
        total_time = time.time() - start_time
        if self.updater is not None:
            self.updater.save()
        print(f"GA finished in {total_time:.2f}s. Best overall fitness: {best_overall_fitness:.4f}")
        if self.mutation_mode != "random":
            print(f"Guided offspring generation took {self.guide_seconds:.2f}s in total")
        
        best_genes_path = os.path.join(self.output_dir, "best_genes.txt")
        with open(best_genes_path, 'w') as f:
            f.write(str(best_overall_genes) + "\n")
        print(f"Saved best genes to: {best_genes_path}")
        
        poses = discrete.genes_to_grid_poses(best_overall_genes[:self.n_place])
        layout = discrete.to_continuous_layout(self.facilities, poses)
        layout_info = mapf_problem.create_layout(layout, self.flow, discrete.CELL_SIZE)
        if layout_info is not None:
            layout_info = self._with_directions(layout_info, best_overall_genes, None)
            layout_info.pop("_dl", None)
            best_map_path = os.path.join(self.output_dir, "best_layout.map")
            best_scen_path = os.path.join(self.output_dir, "best_layout.scen")
            best_grid_path = os.path.join(self.output_dir, "best_layout.grid")
            evaluator.save_map_file(layout_info['obstacles'], layout_info['grid_size'], best_map_path)
            evaluator.save_scenario_file(layout_info['agents'], "best_layout.map", layout_info['grid_size'], best_scen_path)
            evaluator.convert_to_grid(best_map_path, best_scen_path, best_grid_path, allow=layout_info.get("allow"))
            print(f"Saved best layout files in: {self.output_dir}")
            
            # Run simulation on best layout to generate and save paths.txt
            print(f"Running simulation on the best layout to generate agent paths (target_step={self.max_target_step})...")
            self.evaluator.evaluate(layout_info, "best_layout", target_step=self.max_target_step, save_paths_dir=self.output_dir)
            
        return best_overall_genes, best_overall_fitness
