"""Update the surrogate during the GA with RHCR labels of its own individuals
(evolution control / in-GA model management).

Every `every` generations:
  1. pick `top` distinct individuals with the best predicted fitness and
     `rand` more at random from the rest of the population, none labelled before;
  2. run RHCR on them (PBS, the GA's number of agents, target_step steps,
     RHCR seeds `seeds`, `workers` runs in parallel); a failed run (timeout,
     no solution) counts as throughput 0;
  3. log how well the current model predicted them (before training on them:
     a prequential check, the honest measure of whether the model improves);
  4. fine-tune Stage 2 on all labels so far for `steps` Adam steps, D4
     augmentation, Huber on the label standardized per N (as in training), and
     an L2 pull towards the weights at the start of the GA (L2-SP), so a few
     dozen labels do not wash out what the model learned. By default only the
     Dense layers move (N embedding, FiLM, fc, head, output lines); the conv
     body and BatchNorm stay fixed;
  5. re-score the population with the updated model.
With `label_fitness`, a labelled individual's fitness is its RHCR value instead
of the prediction from then on.

Output in the GA's output_dir:
  online_labels.csv   one row per RHCR run (genes, seed, throughput, prediction before)
  online_updates.csv  one row per update (prequential error, times)
  updated_throughput_predictor.keras (+ .json)  Stage 2 at the end of the GA
"""

import csv
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _d4(x, k, flip):
    x = np.rot90(x, k, axes=(0, 1))
    return x[:, ::-1] if flip else x


class OnlineUpdater:
    def __init__(self, ga, every, top=8, rand=4, seeds=(101,), workers=4, steps=100, lr=1e-4,
                 l2sp=1e-2, batch_size=32, layers="dense", label_fitness=True, lifelong_exe=None,
                 target_step=1000, timeout=600, seed=0):
        if not ga.use_surrogate:
            raise ValueError("The online update needs the surrogate GA (--use_surrogate).")
        if ga.direction_rule is not None or ga.direction_genes or ga.dir_search:
            raise ValueError("The online update does not support one-way aisles yet.")
        ev = ga.evaluator
        if ev.label != "throughput" or ev.label_mean != 0.0 or ev.label_std != 1.0:
            raise ValueError("The online update needs a Stage 2 that outputs throughput or eta directly.")
        if ev.objective_agents:
            raise ValueError("The online update supports a single number of agents only.")
        self.ga, self.ev = ga, ev
        self.every, self.top, self.rand = every, top, rand
        self.seeds = list(seeds)
        self.workers = workers
        self.steps, self.lr, self.l2sp, self.batch_size = steps, lr, l2sp, batch_size
        self.layers = layers
        self.label_fitness = label_fitness
        self.target_step = target_step
        self.rng = random.Random(seed)  # own stream: the GA's random state is not touched
        self.np_rng = np.random.default_rng(seed)
        self.n = ga.num_agents

        from src import evaluator as rhcr
        self.rhcr = {s: rhcr.RHCREvaluator(lifelong_exe=lifelong_exe, tmp_dir=os.path.join(ga.output_dir, "tmp_online"),
                                           solver="PBS", num_agents=self.n, seed=s, timeout=timeout)
                     for s in self.seeds}

        # Loss scale: the training label std at this N (model json), as in training
        meta_path = os.path.splitext(ev.throughput_model_path)[0] + ".json"
        with open(meta_path) as f:
            self.meta = json.load(f)
        stds = {int(k): v for k, v in self.meta.get("target_std_per_n", {}).items()}
        self.loss_std = float(np.interp(self.n, sorted(stds), [stds[k] for k in sorted(stds)])) if stds else 1.0

        self.labels = {}       # genes tuple -> list of throughputs (one per seed)
        self.x, self.t = [], []  # Stage 2 inputs and targets of the labelled layouts
        self.version = 0
        self.label_seconds = self.train_seconds = 0.0
        self._train_step = None
        self.labels_path = os.path.join(ga.output_dir, "online_labels.csv")
        self.updates_path = os.path.join(ga.output_dir, "online_updates.csv")
        for path, header in ((self.labels_path, "generation,version,selected_by,rhcr_seed,status,throughput,pred_throughput,wall_seconds,genes"),
                             (self.updates_path, "generation,version,n_new,n_labels,pre_mae,pre_bias,pre_tau,pre_mae_top,"
                                                 "pre_bias_top,post_mae,label_seconds,train_seconds,loss")):
            with open(path, "w") as f:
                f.write(header + "\n")

    # ---- fitness --------------------------------------------------------------------------
    def label_fitness_of(self, genes):
        v = self.labels.get(tuple(genes))
        if v is None:
            return None
        return self.ga._calculate_score_from_metrics({"completed_tasks": float(np.mean(v)) * self.ga.surrogate_step})

    def apply_labels(self, population, fitnesses):
        if not self.label_fitness:
            return fitnesses
        out = list(fitnesses)
        for i, genes in enumerate(population):
            f = self.label_fitness_of(genes)
            if f is not None:
                out[i] = f
        return out

    def step(self, gen, population, fitnesses):
        """Called once per generation after the population is scored; returns the fitnesses to use."""
        if self.every > 0 and gen > 0 and gen % self.every == 0:
            if self.update(gen, population, fitnesses):
                fitnesses = self.ga.evaluate_population_batch(population)
        return self.apply_labels(population, fitnesses)

    # ---- one update -----------------------------------------------------------------------
    def _select(self, population, fitnesses):
        order = sorted(range(len(population)), key=lambda i: fitnesses[i])
        seen, pool = set(), []
        for i in order:
            g = tuple(population[i])
            if g in seen or g in self.labels or fitnesses[i] >= 0:  # >= 0: invalid layout (penalty)
                continue
            seen.add(g)
            pool.append(g)
        top = pool[:self.top]
        rest = pool[self.top:]
        return [(g, "top") for g in top] + [(g, "random") for g in self.rng.sample(rest, min(self.rand, len(rest)))]

    def update(self, gen, population, fitnesses):
        chosen = self._select(population, fitnesses)
        infos = [(g, by, self.ga._layout_info_or_none(list(g))) for g, by in chosen]
        infos = [c for c in infos if c[2] is not None]
        if not infos:
            return False
        pred = np.array([r["completed_tasks"] / self.ga.surrogate_step
                         for r in self.ev.evaluate_batch([info for _, _, info in infos])])

        tmp_dir = os.path.join(self.ga.output_dir, "tmp_online")
        os.makedirs(tmp_dir, exist_ok=True)  # removed again after the runs
        start = time.time()
        jobs = [(j, s) for j in range(len(infos)) for s in self.seeds]

        def run(job):
            j, s = job
            t0 = time.time()
            res = self.rhcr[s].evaluate(infos[j][2], f"g{gen}_{j}_s{s}", target_step=self.target_step, seed=s)
            return j, s, res, time.time() - t0

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            done = list(pool.map(run, jobs))
        label_seconds = time.time() - start
        self.label_seconds += label_seconds
        shutil.rmtree(tmp_dir, ignore_errors=True)

        truth = np.zeros(len(infos))
        with open(self.labels_path, "a") as f:
            for j, s, res, wall in sorted(done, key=lambda d: (d[0], d[1])):
                thr = res["completed_tasks"] / self.target_step if res else 0.0
                truth[j] += thr / len(self.seeds)
                g, by, _ = infos[j]
                f.write(f"{gen},{self.version},{by},{s},{'ok' if res else 'failed'},{thr:.6f},{pred[j]:.6f},"
                        f"{wall:.1f},{' '.join(map(str, g))}\n")

        x, dist = self.ev.stage2_inputs([info for _, _, info in infos], self.n)
        ff = self.n / dist if self.ev.target == "eta" else np.ones(len(infos))
        for (g, _, _), xi, ti, ffi in zip(infos, x, truth, ff):
            self.labels[g] = [ti]
            self.x.append(xi)
            self.t.append(ti / ffi)

        start = time.time()
        loss = self._fine_tune()
        train_seconds = time.time() - start
        self.train_seconds += train_seconds
        self.version += 1
        # Old predictions in the fitness cache belong to the previous model
        self.ga.cache_context = self.ga.cache_context.split("-u")[0] + f"-u{self.version}"
        post = np.array([r["completed_tasks"] / self.ga.surrogate_step
                         for r in self.ev.evaluate_batch([info for _, _, info in infos])])

        from scipy import stats
        top = np.array([by == "top" for _, by, _ in infos])
        tau = stats.kendalltau(truth, pred).statistic if len(truth) > 2 else np.nan
        with open(self.updates_path, "a") as f:
            f.write(f"{gen},{self.version},{len(infos)},{len(self.labels)},{np.abs(pred - truth).mean():.5f},"
                    f"{(pred - truth).mean():+.5f},{tau:.4f},{np.abs(pred - truth)[top].mean():.5f},"
                    f"{(pred - truth)[top].mean():+.5f},{np.abs(post - truth).mean():.5f},"
                    f"{label_seconds:.1f},{train_seconds:.1f},{loss:.5f}\n")
        print(f"  [online update v{self.version} @ gen {gen}] {len(infos)} new labels ({len(self.labels)} total), "
              f"before: MAE {np.abs(pred - truth).mean():.3f} bias {(pred - truth).mean():+.3f}, "
              f"after: MAE {np.abs(post - truth).mean():.3f}; RHCR {label_seconds:.0f}s, fine-tune {train_seconds:.0f}s",
              flush=True)
        return True

    # ---- fine-tuning ----------------------------------------------------------------------
    def _build(self):
        import tensorflow as tf
        from tensorflow import keras
        model = self.ev._throughput_model
        heads = ("fc2", "fc2_n", "head", "logit_mean", "logit_logstd")
        dense = [l for l in model.layers if isinstance(l, keras.layers.Dense) and l.trainable]
        if self.layers == "head":
            dense = [l for l in dense if l.name in heads]
        self.vars = [v for l in dense for v in l.trainable_weights]
        if not self.vars:
            raise ValueError("No trainable Dense layers found in the Stage 2 model.")
        self.anchor = [tf.constant(v.numpy()) for v in self.vars]
        self.opt = keras.optimizers.Adam(learning_rate=self.lr, clipnorm=1.0)
        huber = keras.losses.Huber(delta=1.0)
        sd, l2sp, agents_input = self.loss_std, self.l2sp, self.ev.agents_input
        vars_, anchor, opt = self.vars, self.anchor, self.opt

        @tf.function
        def train_step(xb, nb, yb):
            with tf.GradientTape() as tape:
                pred = model([xb, nb] if agents_input else [xb], training=False)
                loss = huber(yb / sd, pred / sd)
                reg = tf.add_n([tf.reduce_sum(tf.square(v - a)) for v, a in zip(vars_, anchor)])
                total = loss + l2sp * reg
            grads = tape.gradient(total, vars_)
            opt.apply_gradients(zip(grads, vars_))
            return loss

        self._train_step = train_step

    def _fine_tune(self):
        import tensorflow as tf
        if self._train_step is None:
            self._build()
        x, t = np.stack(self.x), np.asarray(self.t, np.float32)
        losses = []
        with tf.device("/CPU:0"):
            for _ in range(self.steps):
                idx = self.np_rng.integers(0, len(t), self.batch_size)
                xb = np.stack([_d4(x[i], self.np_rng.integers(0, 4), self.np_rng.random() < 0.5) for i in idx])
                nb = np.full((len(idx), 1), float(self.n), np.float32)
                losses.append(float(self._train_step(np.ascontiguousarray(xb), nb, t[idx, None])))
        return float(np.mean(losses))

    # ---- end of the GA ----------------------------------------------------------------------
    def summary(self):
        return {"online_updates": self.version, "online_labels": len(self.labels),
                "online_label_seconds": round(self.label_seconds, 1),
                "online_train_seconds": round(self.train_seconds, 1)}

    def save(self):
        if self.version == 0:
            return
        path = os.path.join(self.ga.output_dir, "updated_throughput_predictor.keras")
        self.ev._throughput_model.save(path)
        meta = dict(self.meta)
        meta["online_update"] = {"from": self.ev.throughput_model_path, "num_agents": self.n,
                                 "labels": self.labels_path, **self.summary()}
        with open(os.path.splitext(path)[0] + ".json", "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
