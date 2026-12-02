"""Stage 2 that takes the number of agents N as a second input (pilot for a
surrogate that works for any fleet size).

The CNN body is the notebook's Stage 2 (train_stage2_rank.build_throughput_predictor)
and starts from the weights of a trained single-N model (--init_from_model).
N enters after the global pooling, added to the two dense layers through a
small embedding whose last layers start at zero, so before training the model
equals the single-N model:

    f   = CNN(layout, path, stay, conflict)              (pretrained)
    e   = Dense(32, relu)(n),  n = (N - 30) / 20
    h1  = relu(Dense256(f) + Dense256_N(e))              (Dense256_N starts at 0)
    h2  = relu(Dense64(h1) + Dense64_N(e))               (Dense64_N starts at 0)
    z   = Dense1(h2)
    out = mean(N) + std(N) * z

mean(N) and std(N) are the label mean/std per N of the training data, joined
by the quadratic through them (exact for three values of N), so the network
only learns the order inside an N and the N-dependent shape on top.

With --film, N also modulates the CNN features: after each of the three conv
blocks, x <- x * (1 + gamma(e)) + beta(e) per channel (FiLM), with gamma/beta
Dense layers that start at zero (so the start is again the single-N model).

With --target eta (idea 1) the model learns eta = throughput / (N / d), d the
mean Induct-Eject BFS distance of the layout (src/flow_cost.py), with the
actual N of each sample; SurrogateEvaluator multiplies the bound back, and the
metrics are on throughput.

With --eta_link sigmoid (--target eta only) the output is kept inside the
physical range instead: eta = eta_max * sigmoid(L(N) + S(N) * z), with
L(N) = a0 + a1 n and log S(N) = b0 + b1 n trainable lines started at the per-N
mean / std of logit(eta / eta_max). A line in logit space is a logistic decay
in N, so outside the trained N the prediction stays in (0, eta_max) instead
of following a quadratic below zero (eta_max = 1.05: eta slightly exceeds 1
for about 3% of 10-agent labels, since d is an average over station pairs).

A --heatmap_model that takes N (train/train_stage1_multiN.py) gives heatmaps
per (layout, N) sample instead of one per layout.

Data: RHCR labels at several N from benchmark-format directories (layouts.csv
+ results.csv), e.g. bench/data/ga_train. Layouts whose group_id matches
--holdout are kept for validation. Train with one N (--agents 10) for a
specialist baseline.

Example:
  P=/home/suzlab/miniconda3/bin/python
  $P train/train_stage2_multiN.py --name mN_cond --agents 10 30 50
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_stage2_rank import d4, val_metrics

N_CENTER, N_SCALE = 30.0, 20.0


def load_data(args):
    """x (layouts + Stage 1 heatmaps + conflict), N, label, group id per (layout, N)."""
    import tensorflow as tf
    from bench.build_benchmark import layout_info_of
    import src.facility as facility
    from src.surrogate import SurrogateEvaluator, layout_info_to_model_input

    facilities = facility.load_facilities_from_file(os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    inputs, index, ns, labels, groups = [], {}, [], [], []
    rows = []
    for d in args.data:
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        sums = {}
        with open(os.path.join(d, "results.csv")) as f:
            for r in csv.DictReader(f):
                n = int(r["num_agents"])
                if args.rhcr_seeds is not None and int(r["rhcr_seed"]) not in args.rhcr_seeds:
                    continue
                if r["status"] == "ok" and n in args.agents and int(r["target_step"]) == args.target_step:
                    s = sums.setdefault((r["layout_id"], n), [0.0, 0])
                    s[0] += float(r["throughput"])
                    s[1] += 1
        with open(os.path.join(d, "layouts.csv")) as f:
            for r in csv.DictReader(f):
                for n in args.agents:
                    if (r["layout_id"], n) not in sums:
                        continue
                    key = (d, r["layout_id"])
                    if key not in index:
                        info = layout_info_of(r, facilities, flow, meta)
                        index[key] = len(inputs)
                        inputs.append(layout_info_to_model_input(info))
                    t, c = sums[(r["layout_id"], n)]
                    rows.append(index[key])
                    ns.append(n)
                    labels.append(t / c)
                    groups.append(r["group_id"])
    layouts = np.stack(inputs).astype(np.float32)

    from src.flow_cost import uniform_sp_from_input
    dist = np.array([uniform_sp_from_input(img) for img in layouts])

    evaluator = SurrogateEvaluator(args.heatmap_model, os.path.join(PROJECT_ROOT, "model/filtered_throughput_predictor.keras"),
                                   target_step=1, num_agents=int(N_CENTER))
    evaluator._load_models()
    rows, ns = np.asarray(rows), np.asarray(ns, dtype=np.float32)
    if evaluator.heatmap_agents_input:
        # Heatmaps depend on N: one input per (layout, N) sample
        imgs, sample_n = layouts[rows], ns
        x_dist = dist[rows]
    else:
        imgs, sample_n = layouts, np.full(len(layouts), N_CENTER, np.float32)
        x_dist = dist
    paths, stays = [], []
    for start in range(0, len(imgs), 256):
        with tf.device("/CPU:0"):
            p, s = evaluator._heatmaps(imgs[start:start + 256], sample_n[start:start + 256, None])
        paths.append(p.numpy())
        stays.append(s.numpy())
    path, stay = np.concatenate(paths), np.concatenate(stays)
    conflict = (2.0 * path * stay) / (path + stay + 1e-8)
    x = np.concatenate([imgs, path, stay, conflict], axis=-1).astype(np.float32)
    if evaluator.heatmap_agents_input:
        rows = np.arange(len(rows))
    return x, rows, ns, np.asarray(labels, dtype=np.float32), np.asarray(groups), x_dist


def quadratic_through(ns, values):
    """Coefficients (c0, c1, c2) in n = (N - 30) / 20 of the least-squares quadratic
    (exact for three distinct N; constant/linear when fewer)."""
    u = (np.asarray(ns, dtype=float) - N_CENTER) / N_SCALE
    deg = min(2, len(u) - 1)
    c = np.polyfit(u, values, deg)[::-1] if deg > 0 else np.array([values[0]])
    return np.pad(c, (0, 3 - len(c)))


def line_through(ns, values):
    """(c0, c1) of the least-squares line in n = (N - 30) / 20."""
    u = (np.asarray(ns, dtype=float) - N_CENTER) / N_SCALE
    if len(u) < 2:
        return np.array([values[0], 0.0])
    return np.polyfit(u, values, 1)[::-1]


def build_model(keras, layers, H, W, C, mean_coef, std_coef, base_ch=32, film=False, link=None):
    """link: None for mean(N) + std(N) * z, or dict(eta_max, logit_mean, logit_logstd)
    (line coefficients) for eta_max * sigmoid(L(N) + exp(logS(N)) * z)."""
    from src.surrogate_models import ReflectionPadding2D

    def conv_block(x, filters):
        for _ in range(2):
            x = ReflectionPadding2D(padding=(1, 1))(x)
            x = layers.Conv2D(filters, 3, padding='valid')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
        return x

    def film_block(x, e, filters, i):
        # x * (1 + gamma(e)) + beta(e), gamma = beta = 0 at the start
        gamma = layers.Dense(filters, kernel_initializer="zeros", name=f"film{i}_gamma")(e)
        beta = layers.Dense(filters, kernel_initializer="zeros", name=f"film{i}_beta")(e)
        scale = layers.Reshape((1, 1, filters))(layers.Rescaling(1.0, offset=1.0)(gamma))
        x = layers.Multiply()([x, scale])
        return layers.Add()([x, layers.Reshape((1, 1, filters))(beta)])

    x_in = keras.Input(shape=(H, W, C), name="combined_input")
    n_in = keras.Input(shape=(1,), name="num_agents")
    n = layers.Rescaling(1.0 / N_SCALE, offset=-N_CENTER / N_SCALE, name="n_scaled")(n_in)
    e = layers.Dense(32, activation="relu", name="n_embed")(n)

    x = x_in
    for i, filters in enumerate([base_ch, base_ch * 2, base_ch * 4]):
        if i:
            x = layers.MaxPooling2D(2)(x)
        x = conv_block(x, filters)
        if film:
            x = film_block(x, e, filters, i)
    f = layers.GlobalAveragePooling2D()(x)

    h = layers.Add()([layers.Dense(256, name="fc1")(f), layers.Dense(256, kernel_initializer="zeros", name="fc1_n")(e)])
    h = layers.Activation("relu")(h)
    h = layers.Dropout(0.3)(h)
    h = layers.Add()([layers.Dense(64, name="fc2")(h), layers.Dense(64, kernel_initializer="zeros", name="fc2_n")(e)])
    h = layers.Activation("relu")(h)
    z = layers.Dense(1, name="head")(h)

    if link is not None:
        # eta_max * sigmoid(L(N) + S(N) * z), L and log S trainable lines in n
        lm = layers.Dense(1, name="logit_mean")(n)
        ls = layers.Activation("exponential", name="logit_std")(layers.Dense(1, name="logit_logstd")(n))
        logit = layers.Add(name="logit")([lm, layers.Multiply()([ls, z])])
        out = layers.Rescaling(link["eta_max"], name="throughput")(layers.Activation("sigmoid")(logit))
        model = keras.Model([x_in, n_in], out, name="ThroughputPredictorCNN_N_sigmoid")
        for name in ("logit_mean", "logit_logstd"):
            c = link[name]
            model.get_layer(name).set_weights([np.array([[c[1]]], np.float32), np.array([c[0]], np.float32)])
        return model

    # mean(N) + std(N) * z with fixed quadratics in n
    n2 = layers.Multiply()([n, n])
    poly = layers.Concatenate()([n, n2])
    mean = layers.Dense(1, trainable=False, name="label_mean")(poly)
    std = layers.Dense(1, trainable=False, name="label_std")(poly)
    out = layers.Add(name="throughput")([mean, layers.Multiply()([std, z])])
    model = keras.Model([x_in, n_in], out, name="ThroughputPredictorCNN_N")
    model.get_layer("label_mean").set_weights([np.array([[mean_coef[1]], [mean_coef[2]]], np.float32),
                                               np.array([mean_coef[0]], np.float32)])
    model.get_layer("label_std").set_weights([np.array([[std_coef[1]], [std_coef[2]]], np.float32),
                                              np.array([std_coef[0]], np.float32)])
    return model


def copy_pretrained(keras, model, path):
    """Copy conv/BN weights in order, and the three dense layers into fc1/fc2/head."""
    from src.surrogate_models import CUSTOM_OBJECTS, ReflectionPadding2D
    src = keras.models.load_model(path, custom_objects={**CUSTOM_OBJECTS, "ReflectionPadding2D": ReflectionPadding2D},
                                  compile=False, safe_mode=False)
    kinds = (keras.layers.Conv2D, keras.layers.BatchNormalization)
    src_layers = [l for l in src.layers if isinstance(l, kinds)]
    dst_layers = [l for l in model.layers if isinstance(l, kinds)]
    assert len(src_layers) == len(dst_layers), (len(src_layers), len(dst_layers))
    for a, b in zip(src_layers, dst_layers):
        b.set_weights(a.get_weights())
    src_dense = [l for l in src.layers if isinstance(l, keras.layers.Dense)]
    for a, name in zip(src_dense, ["fc1", "fc2", "head"]):
        model.get_layer(name).set_weights(a.get_weights())
    return len(src_layers) + len(src_dense)


def predict_tta(model, x, n, tta=True, batch_size=512):
    transforms = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
    out = 0.0
    for k, f in transforms:
        out = out + model.predict([np.ascontiguousarray(d4(x, k, f)), n[:, None]], batch_size=batch_size,
                                  verbose=0).ravel()
    return out / len(transforms)


def held_set(group):
    """Validation set of a held-out layout: D = original training distribution
    (bench/data/trainset), GA = GA region (bench/data/ga_train)."""
    return "D" if group.startswith("D") else "GA"


def per_n_metrics(y, p, ns, sets):
    """{"<set>@N<n>": metrics} for every validation set and number of agents."""
    out = {}
    for st in sorted(set(sets.tolist())):
        for n in sorted(set(ns.tolist())):
            m = (ns == n) & (sets == st)
            if m.sum() > 2:
                out[f"{st}@N{int(n)}"] = val_metrics(y[m], p[m])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", nargs="+", default=[os.path.join(PROJECT_ROOT, "bench/data/ga_train")],
                        help="Benchmark-format dirs; bench/data/trainset holds the CNN training layouts")
    parser.add_argument("--agents", type=int, nargs="+", default=[10, 30, 50])
    parser.add_argument("--target_step", type=int, default=1000)
    parser.add_argument("--rhcr_seeds", type=int, nargs="+", default=None,
                        help="Use only these RHCR seeds of results.csv (default: all). The label of a "
                             "(layout, N) is the mean over its seeds; failed runs are left out")
    parser.add_argument("--holdout", default=r"gadata_s(19|20)$|^D_val$",
                        help="Regex on group_id kept for validation (D_val = the notebook's validation split)")
    parser.add_argument("--heatmap_model", default=os.path.join(PROJECT_ROOT, "model/filtered_heatmap_predictor.keras"))
    parser.add_argument("--init_from_model", default=os.path.join(PROJECT_ROOT, "model/s5_huber_ft_throughput_predictor.keras"),
                        help="Single-N Stage 2 whose CNN and dense weights start the model ('' = from scratch)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--film", action="store_true",
                        help="Also let N modulate the CNN features after each conv block (FiLM, zero-initialized)")
    parser.add_argument("--target", choices=["throughput", "eta"], default="throughput",
                        help="eta: learn throughput / (N / mean Induct-Eject distance) (see the module docstring)")
    parser.add_argument("--eta_link", choices=["affine", "sigmoid"], default="affine",
                        help="sigmoid: keep the eta prediction in (0, --eta_max) (see the module docstring)")
    parser.add_argument("--eta_max", type=float, default=1.05)
    args = parser.parse_args()
    if args.eta_link == "sigmoid" and args.target != "eta":
        parser.error("--eta_link sigmoid needs --target eta")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPU's cuDNN fails to initialize
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    x, row, ns, y, groups, dist = load_data(args)
    # Free-flow bound N / d of each sample; the model learns y / bound (ones for --target throughput)
    if args.target == "eta":
        ff = ns / dist[row]
        keep = np.isfinite(dist[row]) & (ff > 0)
        if not keep.all():
            print(f"Dropping {int((~keep).sum())} samples with a disconnected Induct-Eject pair")
        row, ns, y, groups, ff = row[keep], ns[keep], y[keep], groups[keep], ff[keep]
    else:
        ff = np.ones_like(y)
    t = (y / ff).astype(np.float32)
    hold = np.array([re.search(args.holdout, g) is not None for g in groups]) if args.holdout else np.zeros(len(y), bool)
    tr, va = np.where(~hold)[0], np.where(hold)[0]
    sets = np.array([held_set(g) for g in groups])
    agents = sorted(set(ns[tr].tolist()))
    means = [float(t[tr][ns[tr] == n].mean()) for n in agents]
    stds = [float(t[tr][ns[tr] == n].std()) + 1e-8 for n in agents]
    label_means = [float(y[tr][ns[tr] == n].mean()) for n in agents]
    mean_coef, std_coef = quadratic_through(agents, means), quadratic_through(agents, stds)
    print(f"{len(set(row.tolist()))} inputs, {len(y)} (layout, N) samples: train {len(tr)}, holdout {len(va)}")
    for n, m, s, lm in zip(agents, means, stds, label_means):
        print(f"  N={int(n)}: train {args.target} mean={m:.4f} std={s:.4f}  (throughput mean={lm:.4f})")

    link = None
    if args.eta_link == "sigmoid":
        q = np.clip(t / args.eta_max, 1e-4, 1 - 1e-4)
        logit_t = np.log(q / (1 - q))
        if (t[tr] >= args.eta_max).any():
            print(f"  {int((t[tr] >= args.eta_max).sum())} training labels at or above eta_max={args.eta_max} (clipped in the logit stats only)")
        lms = [float(logit_t[tr][ns[tr] == n].mean()) for n in agents]
        lss = [float(logit_t[tr][ns[tr] == n].std()) + 1e-6 for n in agents]
        link = {"eta_max": args.eta_max, "logit_mean": line_through(agents, lms),
                "logit_logstd": line_through(agents, np.log(lss))}
        for n, a, b in zip(agents, lms, lss):
            print(f"  N={int(n)}: logit(eta/eta_max) mean={a:.3f} std={b:.3f}")

    H, W, C = x.shape[1:]
    model = build_model(keras, layers, H, W, C, mean_coef, std_coef, film=args.film, link=link)
    if args.init_from_model:
        print(f"Copied {copy_pretrained(keras, model, args.init_from_model)} layers from {args.init_from_model}")

    def generator():
        while True:
            order = rng.permutation(tr)
            for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
                idx = order[start:start + args.batch_size]
                xb = x[row[idx]]
                ks = rng.integers(0, 4, len(idx))
                fl = rng.random(len(idx)) < 0.5
                xb = np.stack([d4(v, k, f) for v, k, f in zip(xb, ks, fl)])
                yield (np.ascontiguousarray(xb), ns[idx, None]), t[idx, None]

    ds = tf.data.Dataset.from_generator(
        generator,
        output_signature=((tf.TensorSpec((None, H, W, C), tf.float32), tf.TensorSpec((None, 1), tf.float32)),
                          tf.TensorSpec((None, 1), tf.float32)),
    ).prefetch(4)
    steps = len(tr) // args.batch_size
    warmup = args.warmup_epochs * steps
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-6, decay_steps=args.epochs * steps - warmup, alpha=1e-2,
        warmup_target=args.lr, warmup_steps=warmup)
    optimizer = keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay, clipnorm=1.0)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "batch_normalization"])

    # Huber on labels standardized per N (std(N) from the fixed quadratic)
    s_c = tf.constant(std_coef, tf.float32)
    huber = keras.losses.Huber(delta=1.0)

    def std_of(nb):
        u = (nb - N_CENTER) / N_SCALE
        return s_c[0] + s_c[1] * u + s_c[2] * u * u

    @tf.function
    def train_step(xb, nb, yb):
        with tf.GradientTape() as tape:
            pred = model([xb, nb], training=True)
            sd = std_of(nb)
            l = huber(yb / sd, pred / sd)
        grads = tape.gradient(l, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return l

    run_dir = os.path.join(PROJECT_ROOT, "train", "runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "best.weights.h5")
    history, best = [], {"score": -np.inf, "epoch": 0}
    it = iter(ds)
    start = time.time()
    for epoch in range(args.epochs):
        losses = []
        for _ in range(steps):
            (xb, nb), yb = next(it)
            losses.append(float(train_step(xb, nb, yb)))
        m = (per_n_metrics(y[va], predict_tta(model, x[row[va]], ns[va], tta=False) * ff[va], ns[va], sets[va])
             if len(va) else {})
        score = float(np.mean([v["kendall_tau"] for v in m.values()])) if m else -float(np.mean(losses))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)),
                        **{f"tau_{n}": v["kendall_tau"] for n, v in m.items()},
                        **{f"top25_{n}": v["pair_acc_top25"] for n, v in m.items()},
                        **{f"mae_{n}": v["mae"] for n, v in m.items()}})
        if score > best["score"]:
            best.update(score=score, epoch=epoch + 1)
            model.save_weights(best_path)
        print(f"epoch {epoch + 1}/{args.epochs} loss={np.mean(losses):.4f}  holdout " +
              " ".join(f"{n}: tau={v['kendall_tau']:.3f} top25={v['pair_acc_top25']:.3f} mae={v['mae']:.3f}"
                       for n, v in m.items()) + f"  (best mean tau {best['score']:.4f} @ {best['epoch']})", flush=True)
    model.load_weights(best_path)
    train_seconds = time.time() - start

    final = (per_n_metrics(y[va], predict_tta(model, x[row[va]], ns[va], tta=True) * ff[va], ns[va], sets[va])
             if len(va) else {})
    model_path = os.path.join(PROJECT_ROOT, "model", f"{args.name}_throughput_predictor.keras")
    model.save(model_path)
    meta = {
        "label": "throughput",
        "tta": True,
        "agents_input": True,
        "target": args.target,
        "eta_link": args.eta_link,
        **({"eta_max": args.eta_max, "logit_line_coef": {k: list(map(float, link[k])) for k in ("logit_mean", "logit_logstd")}}
           if link else {}),
        "source": f"train/train_stage2_multiN.py: Stage 2 with the number of agents as an input, target={args.target}, "
                  f"trained on {args.data} at N={args.agents}, {args.target_step}-step labels. "
                  f"Use with {os.path.relpath(args.heatmap_model, PROJECT_ROOT)}.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "args": vars(args),
        "train_agents": agents,
        "label_mean_per_n": dict(zip(map(int, agents), label_means)),
        "target_mean_per_n": dict(zip(map(int, agents), means)),
        "target_std_per_n": dict(zip(map(int, agents), stds)),
        "best_epoch": best["epoch"],
        "holdout_metrics_tta": {str(k): v for k, v in final.items()},
        "train_seconds": round(train_seconds, 1),
    }
    with open(os.path.splitext(model_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved {model_path} (best epoch {best['epoch']}, {train_seconds:.0f}s)")
    for n, v in final.items():
        print(f"holdout {n} (TTA): " + ", ".join(f"{k}={val:.4f}" for k, val in v.items() if isinstance(val, float)))


if __name__ == "__main__":
    main()
