import argparse
import json
import os
import shlex
import sys
import time
from datetime import datetime
from src.direction import parse_spec
from src.ga import GeneticAlgorithm
import numpy as np
import random

def save_run_config(path, args, extra=None):
    """Write the parameters of this run (and any extra fields) to a JSON file."""
    config = {
        "command": shlex.join([sys.executable] + sys.argv),
        "cwd": os.getcwd(),
        "args": vars(args),
    }
    if args.use_surrogate:
        config["surrogate_step"] = args.surrogate_step if args.surrogate_step is not None else args.target_step
        # Label settings read next to the throughput model (see src/surrogate.py)
        meta_path = os.path.splitext(args.throughput_model)[0] + ".json"
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                config["surrogate_label_metadata"] = json.load(f)
    if extra:
        config.update(extra)
    with open(path, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=str)


def parse_dir_search(spec):
    """'top_k=10,rounds=3,proposals=16[,init=model,proposal_model=PATH]' -> dict"""
    if not spec:
        return None
    cfg = dict(item.split("=", 1) for item in spec.split(","))
    for k in ("top_k", "rounds", "proposals"):
        cfg[k] = int(cfg[k])
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Python GA for Facility Layout Optimization with external RHCR evaluation")
    
    parser.add_argument("--facilities", type=str, 
                        default="/home/suzlab/search/GA_python/dataset/facilities_2_3.yaml",
                        help="Path to facilities.yaml file")
    parser.add_argument("--flows", type=str, 
                        default="/home/suzlab/search/GA_python/dataset/flows_2_3.yaml",
                        help="Path to flows.yaml file")
    
    parser.add_argument("--pop_size", type=int, default=100, help="Population size")
    parser.add_argument("--generations", type=int, default=500, help="Number of generations")
    parser.add_argument("--pc", type=float, default=0.8, help="Crossover probability")
    parser.add_argument("--pm_swap", type=float, default=0.2, help="Facility swap mutation probability")
    parser.add_argument("--pm_pose", type=float, default=0.3,help="Individual pose mutation probability")
    parser.add_argument("--tournament_size", type=int, default=2, help="Tournament selection size")
    parser.add_argument("--elite_size", type=int, default=5, help="Elitism count")
    parser.add_argument("--crossover_mode", type=str, 
                        choices=["two_point_facility", "uniform_facility", "uniform_element", "hybrid"],
                        default="uniform_facility",
                        help="Crossover operator mode")
    
    parser.add_argument("--lifelong_exe", type=str, default="/home/suzlab/search/RHCR/lifelong",
                        help="Path to RHCR lifelong executable")
    parser.add_argument("--metric", type=str, choices=["throughput", "completed_tasks", "cost", "runtime", "flow_cost"], default="throughput",
                        help="Fitness metric to minimize (throughput = completed tasks per timestep and completed_tasks = total completed tasks; both are negated)")
    parser.add_argument("--target_step", type=int, default=1000, help="Target timestep for completed tasks metric")
    parser.add_argument("--init_target_step", type=int, default=100, help="Initial target timestep for fast evaluation")
    parser.add_argument("--stagnation_patience", type=int, default=50, help="Generations without improvement before increasing target_step")
    parser.add_argument("--use_dynamic_step", action="store_true", help="Enable dynamic simulation time (starts with init_target_step and increases on stagnation)")
    parser.add_argument("--cache_file", type=str, default="fitness_cache.json", help="Path to cache JSON file")
    parser.add_argument("--output_dir", type=str, default="result/out", help="Directory to save logs and best layouts")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility (set to < 0 to run without a fixed seed)")
    parser.add_argument("--solver", type=str, choices=["ASTAR", "ECBS", "EECBS", "PBS","LACAM3", "LLLG"], default="ASTAR",
                        help="Solver to use for RHCR/LLLG evaluation (default: ASTAR). When ASTAR is used, each generation's best layout is also re-evaluated with ECBS.")
    parser.add_argument("--enable_timeout", action="store_true", help="Enable timeout to stop the search after a certain time")
    parser.add_argument("--timeout_seconds", type=int, default=86400, help="Timeout in seconds for the GA search (used if --enable_timeout is set)")
    parser.add_argument("--num_agents", type=int, default=10, help="Number of agents to use in the simulation")
    parser.add_argument("--disable_cache", action="store_true", help="Disable using the fitness cache")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of parallel workers for fitness evaluation (1=sequential)")
    parser.add_argument("--use_surrogate", action="store_true",
                        help="Use saved surrogate models instead of RHCR")
    parser.add_argument("--heatmap_model", type=str, default="model/filtered_heatmap_predictor.keras",
                        help="Saved Stage1 heatmap model path")
    parser.add_argument("--throughput_model", type=str, default="model/filtered_throughput_predictor.keras",
                        help="Saved Stage2 completed-task model path")
    parser.add_argument("--surrogate_step", type=int, default=None,
                        help="Simulation horizon the surrogate's completed-task prediction corresponds to, used to convert it to throughput (default: --target_step)")
    parser.add_argument("--surrogate_batch_size", type=int, default=126,
                        help="Surrogate inference batch size")
    parser.add_argument("--stop_on_majority_wait", action="store_true",
                        help="Stop RHCR when a majority of agents wait at the same timestep")
    parser.add_argument("--mutation", type=str, choices=["random", "B1", "B2", "B2r"], default="random",
                        help="Mutation: random (original), or heatmap-guided B1/B2/B2r (needs --use_surrogate; see src/guided_mutation.py)")
    parser.add_argument("--guide_eps", type=float, default=0.2,
                        help="Share of the uniform choice mixed into the guided facility choice")
    parser.add_argument("--guide_candidates", type=int, default=4,
                        help="Candidate moves per facility for B2/B2r")
    parser.add_argument("--dump_population_every", type=int, default=0,
                        help="Every N generations, save the --dump_top best distinct individuals to population_log.csv (0 = off)")
    parser.add_argument("--dump_top", type=int, default=20)
    parser.add_argument("--objective_agents", type=int, nargs="+", default=None,
                        help="Multi-N objective (surrogate taking N as input): score layouts at all these numbers of agents")
    parser.add_argument("--objective_refs", type=str, nargs="+", default=None,
                        help="Reference throughput per N as N:value (e.g. 10:0.934 30:2.541); the score is agg_N(pred_N / ref_N)")
    parser.add_argument("--objective_agg", type=str, choices=["mean", "min"], default="mean",
                        help="How the multi-N objective combines the N (mean or worst case)")
    # One-way aisles (src/direction.py); default: none, as before
    parser.add_argument("--direction_rule", type=str, default=None,
                        help="Fixed direction rule for every layout, e.g. 'rule:frac=0.5,min_len=3,phase_h=0,phase_v=0,axes=hv'")
    parser.add_argument("--direction_genes", action="store_true",
                        help="Append rule-parameter genes (frac, min_len, phases, axes) searched by the GA")
    parser.add_argument("--pm_dir", type=float, default=0.1, help="Mutation rate of each rule-parameter gene")
    parser.add_argument("--dir_search", type=str, default=None,
                        help="Local search over segment directions on the surrogate, e.g. "
                             "'top_k=10,rounds=3,proposals=16' (add ',init=model,proposal_model=PATH' to start "
                             "from a proposal model instead of --direction_rule)")
    # Online update of the surrogate (src/online_update.py); off unless --online_update_every > 0
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run in --output_dir: replay its generations from the fitness "
                             "cache (same --seed and --cache_file; RHCR fitness only, not --disable_cache), then go on")
    parser.add_argument("--online_update_every", type=int, default=0,
                        help="Every N generations, label individuals with RHCR and fine-tune Stage 2 (0 = off)")
    parser.add_argument("--online_update_top", type=int, default=8, help="Best predicted individuals labelled per update")
    parser.add_argument("--online_update_random", type=int, default=4, help="Random individuals labelled per update")
    parser.add_argument("--online_update_seeds", type=int, nargs="+", default=[101],
                        help="RHCR seeds of the labels (kept apart from the evaluation seeds 1-5)")
    parser.add_argument("--online_update_workers", type=int, default=4, help="RHCR runs in parallel")
    parser.add_argument("--online_update_steps", type=int, default=100, help="Adam steps per update")
    parser.add_argument("--online_update_lr", type=float, default=1e-4)
    parser.add_argument("--online_update_l2sp", type=float, default=1e-2,
                        help="Weight of the L2 pull towards the Stage 2 weights at the start of the GA")
    parser.add_argument("--online_update_batch", type=int, default=32)
    parser.add_argument("--online_update_layers", choices=["dense", "head"], default="dense",
                        help="dense: all Dense layers (N embedding, FiLM, fc, head); head: fc2 and after")
    parser.add_argument("--online_update_timeout", type=int, default=600, help="RHCR wall-clock limit per label run (s)")
    parser.add_argument("--online_update_keep_prediction", action="store_true",
                        help="Keep the prediction as the fitness of labelled individuals (default: use the RHCR value)")
    parser.add_argument("--rhcr_seed", type=int, default=0,
                        help="Random seed passed to RHCR (--seed); changes start locations and task assignment, so it is part of the cache key. 0 and 1 give the same run (glibc srand)")


    args = parser.parse_args()

    # Set random seed for reproducibility
    if args.seed is not None and args.seed >= 0:
        
        random.seed(args.seed)
        try:
            
            np.random.seed(args.seed)
        except ImportError:
            pass
        print(f"Random seed set to: {args.seed}")

    # Verify input paths
    if not os.path.exists(args.facilities):
        print(f"Error: Facilities file not found at {args.facilities}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.flows):
        print(f"Error: Flows file not found at {args.flows}", file=sys.stderr)
        sys.exit(1)
    if not args.use_surrogate and not os.path.exists(args.lifelong_exe):
        print(f"Error: RHCR lifelong executable not found at {args.lifelong_exe}", file=sys.stderr)
        print("Please compile RHCR or specify the correct executable path using --lifelong_exe.", file=sys.stderr)
        sys.exit(1)

    print("==================================================")
    print("Initializing GA with the following parameters:")
    print(f"  Facilities:      {args.facilities}")
    print(f"  Flows:           {args.flows}")
    print(f"  Population Size: {args.pop_size}")
    print(f"  Generations:     {args.generations}")
    print(f"  Crossover Mode:  {args.crossover_mode}")
    print(f"  Metric:          {args.metric}")
    print(f"  Dynamic Step:    {args.use_dynamic_step}")
    if args.use_dynamic_step:
        print(f"  Init Target Step:{args.init_target_step}")
        print(f"  Stagnation Pat.: {args.stagnation_patience}")
    print(f"  Target Step:     {args.target_step}")
    print(f"  Lifelong Exe:    {args.lifelong_exe}")
    print(f"  Solver:          {args.solver}")
    print(f"  Timeout Enabled: {args.enable_timeout}")
    if args.enable_timeout:
        print(f"  Timeout (s):     {args.timeout_seconds}")
    print(f"  Num Agents:      {args.num_agents}")
    print(f"  RHCR Seed:       {args.rhcr_seed}")
    print(f"  Mutation:        {args.mutation}")
    print(f"  Cache Disabled:  {args.disable_cache}")
    if not args.disable_cache:
        print(f"  Cache File:      {args.cache_file}")
    print(f"  Num Workers:     {args.num_workers}")
    if args.use_surrogate:
        print(f"  Surrogate Step:  {args.surrogate_step if args.surrogate_step is not None else args.target_step}")
    print(f"  Stop on Majority Wait: {args.stop_on_majority_wait}")
    print(f"  Output Dir:      {args.output_dir}")
    print("==================================================")

    os.makedirs(args.output_dir, exist_ok=True)
    run_config_path = os.path.join(args.output_dir, "run_config.json")
    started_at = datetime.now()
    run_start = time.time()
    save_run_config(run_config_path, args, {"started_at": started_at.isoformat(timespec="seconds")})
    print(f"Saved run parameters to: {run_config_path}")

    ga = GeneticAlgorithm(
        facilities_path=args.facilities,
        flows_path=args.flows,
        pop_size=args.pop_size,
        generations=args.generations,
        pc=args.pc,
        pm_swap=args.pm_swap,
        pm_pose=args.pm_pose,
        tournament_size=args.tournament_size,
        elite_size=args.elite_size,
        lifelong_exe=args.lifelong_exe,
        metric=args.metric,
        target_step=args.target_step,
        cache_file=args.cache_file,
        output_dir=args.output_dir,
        crossover_mode=args.crossover_mode,
        seed=args.seed,
        solver=args.solver,
        init_target_step=args.init_target_step if args.use_dynamic_step else None,
        stagnation_patience=args.stagnation_patience if args.use_dynamic_step else None,
        enable_timeout=args.enable_timeout,
        timeout_seconds=args.timeout_seconds,
        num_agents=args.num_agents,
        disable_cache=args.disable_cache,
        num_workers=args.num_workers,
        use_surrogate=args.use_surrogate,
        heatmap_model_path=args.heatmap_model,
        throughput_model_path=args.throughput_model,
        surrogate_batch_size=args.surrogate_batch_size,
        stop_on_majority_wait=args.stop_on_majority_wait,
        surrogate_step=args.surrogate_step,
        rhcr_seed=args.rhcr_seed,
        mutation_mode=args.mutation,
        guide_eps=args.guide_eps,
        guide_candidates=args.guide_candidates,
        dump_population_every=args.dump_population_every,
        dump_top=args.dump_top,
        objective_agents=args.objective_agents,
        objective_refs={int(k): float(v) for k, v in (r.split(":") for r in args.objective_refs)}
        if args.objective_refs else None,
        objective_agg=args.objective_agg,
        direction_rule=parse_spec(args.direction_rule) if args.direction_rule else None,
        direction_genes=args.direction_genes,
        pm_dir=args.pm_dir,
        dir_search=parse_dir_search(args.dir_search),
        resume=args.resume,
        online_update=dict(every=args.online_update_every, top=args.online_update_top, rand=args.online_update_random,
                           seeds=args.online_update_seeds, workers=args.online_update_workers,
                           steps=args.online_update_steps, lr=args.online_update_lr, l2sp=args.online_update_l2sp,
                           batch_size=args.online_update_batch, layers=args.online_update_layers,
                           timeout=args.online_update_timeout,
                           label_fitness=not args.online_update_keep_prediction)
        if args.online_update_every > 0 else None,
    )

    best_genes, best_fitness = ga.run()

    save_run_config(run_config_path, args, {
        "cache_context": ga.cache_context,
        "guide_seconds": round(ga.guide_seconds, 2),
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - run_start, 2),
        "best_fitness": best_fitness,
        "best_genes": best_genes,
        **(ga.updater.summary() if ga.updater is not None else {}),
    })
    
    print("==================================================")
    print("GA Run Complete!")
    print(f"  Best Genes:   {best_genes}")
    print(f"  Best Fitness: {best_fitness}")
    print("==================================================")

    # Automatically run visualization scripts
    import subprocess
    
    # 1. Run visualize_evolution.py to generate evolution GIF
    try:
        print("Generating evolution GIF...")
        evolution_script = os.path.join(os.path.dirname(__file__), "visualize", "visualize_evolution.py")
        log_file = os.path.join(args.output_dir, "evolution_log.csv")
        output_gif = os.path.join(args.output_dir, "evolution.gif")
        
        cmd_evo = [
            sys.executable, evolution_script,
            "--log_file", log_file,
            "--facilities", args.facilities,
            "--flows", args.flows,
            "--output_gif", output_gif
        ]
        project_root = os.path.dirname(os.path.abspath(__file__))
        subprocess.run(cmd_evo, check=True, cwd=project_root)
    except Exception as e:
        print(f"Warning: Failed to generate evolution GIF: {e}", file=sys.stderr)

    # 2. Run visualize_paths.py to generate path GIF and static trajectory maps
    try:
        print("Generating paths visualization...")
        paths_script = os.path.join(os.path.dirname(__file__), "visualize", "visualize_paths.py")
        best_genes_path = os.path.join(args.output_dir, "best_genes.txt")
        paths_txt = os.path.join(args.output_dir, "paths.txt")
        
        cmd_paths = [
            sys.executable, paths_script,
            "--best_genes", best_genes_path,
            "--facilities", args.facilities,
            "--flows", args.flows,
            "--paths_file", paths_txt,
            "--tasks_file", os.path.join(args.output_dir, "tasks.txt"),
            "--gif_interval", "1",
            "--output_dir", args.output_dir
        ]
        subprocess.run(cmd_paths, check=True, cwd=project_root)
    except Exception as e:
        print(f"Warning: Failed to generate paths visualization: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()




# python3 run_ga.py --pop_size 4 --generations 2 --output_dir out_run
