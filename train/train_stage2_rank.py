"""Retrain the Stage 2 throughput model with ranking losses (research Step 3).

Same data, split, architecture, optimizer and augmentation as the training
notebook (ifloat/notebooks/model/task/heatmap_path.ipynb); only the loss and
the batch composition change, so differences come from those.

Two subcommands:

  prepare  Run the saved Stage 1 model on every training layout (CPU) and cache
           layouts, predicted heatmaps, labels and filter flags in train/cache/.
  train    Train Stage 2 on the cached inputs (GPU by default) and save
           model/<name>_throughput_predictor.keras + .json for SurrogateEvaluator.

Losses (--loss):
  huber    Huber on standardized labels (what the notebook uses)
  ranknet  in-batch pairwise logistic loss
  toprank  ranknet with pair weight exp(alpha * z_better): mistakes on good
           layouts cost more (the current model is weakest at the top)
  listnet  cross entropy between softmax(z_true / tau) and softmax(z_pred / tau)
  hybrid   huber + rank_weight * toprank

Target (--target):
  throughput  the label itself (as before)
  eta         label / free-flow bound, where the bound is N / mean Induct-Eject
              BFS distance (src/flow_cost.py, N = 30 as in the labels). GA
              layouts exceed the training labels in throughput but not in eta,
              so the model stays inside its training range and the analytic
              bound carries the extrapolation. SurrogateEvaluator multiplies
              the bound back (meta "target": "eta"); metrics are on throughput.

Extra data (Step 5): --extra DIR adds the RHCR-labelled layouts of a benchmark-format
directory (layouts.csv + results.csv, e.g. bench/data/ga_train) to the training set.
Layouts whose group_id matches --extra_holdout are kept out of training and
reported separately (the GA region, with the same label conditions).

Example:
  P=/home/suzlab/miniconda3/bin/python
  $P train/train_stage2_rank.py prepare
  $P train/train_stage2_rank.py train --name rank_toprank --loss toprank --local_frac 0.5
"""

import argparse
import csv
import json
import os
import pickle
import re
import sys
import time
from datetime import datetime

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

DATA_DIR = "/media/suzlab/SSD_2TB/ifloat/notebooks/data_set/training_label/from_grid"
CACHE_DIR = os.path.join(PROJECT_ROOT, "train", "cache")
SEED = 42
LABEL_AGENTS = 30  # agents behind the cached labels (one 30-agent RHCR run per layout)


def notebook_split(n, test_size=0.1, random_state=SEED):
    """sklearn train_test_split(np.arange(n), test_size, random_state) without
    sklearn (not installed here); identical output checked against sklearn
    1.7.1 for n=10013 and 28356."""
    perm = np.random.RandomState(random_state).permutation(n)
    n_test = int(np.ceil(test_size * n))
    return perm[n_test:], perm[:n_test]


def cache_path(heatmap_model):
    from src.ga import _file_digest
    return os.path.join(CACHE_DIR, f"stage2_inputs_{_file_digest(heatmap_model)}.npz")


def cmd_prepare(args):
    # The saved Keras 2 models only run reliably on CPU (see src/surrogate.py)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf
    from src.surrogate import SurrogateEvaluator

    def load(name):
        with open(os.path.join(args.data_dir, name), "rb") as f:
            return pickle.load(f)

    layouts = np.asarray(load("connect_all_layout_3ch.pkl"), dtype=np.float32)
    if layouts.shape[1] == 3:
        layouts = layouts.transpose(0, 2, 3, 1)
    labels = np.asarray(load("connect_throughput.pkl"), dtype=np.float32).ravel()
    flags = np.asarray(load("facility_labels.pkl")).ravel()
    n = min(len(layouts), len(labels), len(flags))
    if not len(layouts) == len(labels) == len(flags):
        print(f"Warning: lengths differ ({len(layouts)}, {len(labels)}, {len(flags)}); using the first {n}")
    layouts, labels, flags = layouts[:n], labels[:n], flags[:n]

    evaluator = SurrogateEvaluator(args.heatmap_model, args.throughput_model, target_step=1)
    evaluator._load_models()
    paths, stays = [], []
    for start in range(0, n, 256):
        with tf.device("/CPU:0"):
            p, s = evaluator._heatmap_model([layouts[start:start + 256]], training=False)
        paths.append(p.numpy())
        stays.append(s.numpy())
    out = cache_path(args.heatmap_model)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(out, layouts=layouts, path=np.concatenate(paths), stay=np.concatenate(stays),
                        labels=labels, flags=flags)
    print(f"Saved Stage 2 inputs for {n} layouts to {out}")


def uniform_sp_of(layouts, cache_file=None):
    """uniform_sp (mean Induct-Eject BFS distance) of each 3-channel layout,
    cached in cache_file since the 28k training layouts take a few minutes."""
    from src.flow_cost import uniform_sp_from_input
    if cache_file and os.path.exists(cache_file):
        usp = np.load(cache_file)
        if len(usp) == len(layouts):
            return usp
    usp = np.array([uniform_sp_from_input(img) for img in layouts])
    if cache_file:
        np.save(cache_file, usp)
    return usp


def load_extra(args):
    """Inputs (layouts + Stage 1 heatmaps + conflict), labels and group ids of
    the --extra directories. The label is the mean throughput over the RHCR
    seeds at --extra_agents agents and --extra_step steps."""
    import tensorflow as tf
    from bench.build_benchmark import build_layout_info, str_to_genes
    import src.facility as facility
    from src.surrogate import SurrogateEvaluator, layout_info_to_model_input

    facilities = facility.load_facilities_from_file(os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    layouts, labels, groups = [], [], []
    for d in args.extra:
        sums = {}
        with open(os.path.join(d, "results.csv")) as f:
            for r in csv.DictReader(f):
                if (r["status"] == "ok" and int(r["num_agents"]) == args.extra_agents
                        and int(r["target_step"]) == args.extra_step):
                    s = sums.setdefault(r["layout_id"], [0.0, 0])
                    s[0] += float(r["throughput"])
                    s[1] += 1
        with open(os.path.join(d, "layouts.csv")) as f:
            for r in csv.DictReader(f):
                if r["layout_id"] not in sums:
                    continue
                info = build_layout_info(facilities, flow, str_to_genes(r["genes"]))
                layouts.append(layout_info_to_model_input(info))
                labels.append(sums[r["layout_id"]][0] / sums[r["layout_id"]][1])
                groups.append(r["group_id"])
    layouts = np.stack(layouts).astype(np.float32)

    # Only Stage 1 is used; the throughput model is just needed by the loader
    evaluator = SurrogateEvaluator(args.heatmap_model, os.path.join(PROJECT_ROOT, "model/filtered_throughput_predictor.keras"),
                                   target_step=1)
    evaluator._load_models()
    heatmap_model = evaluator._heatmap_model
    paths, stays = [], []
    for start in range(0, len(layouts), 256):
        with tf.device("/CPU:0"):
            p, s = heatmap_model([layouts[start:start + 256]], training=False)
        paths.append(p.numpy())
        stays.append(s.numpy())
    path, stay = np.concatenate(paths), np.concatenate(stays)
    conflict = (2.0 * path * stay) / (path + stay + 1e-8)
    x = np.concatenate([layouts, path, stay, conflict], axis=-1).astype(np.float32)
    return x, np.asarray(labels, dtype=np.float32), np.asarray(groups)


def build_throughput_predictor(keras, layers, H, W, in_ch, base_ch=32, y_mean=0.0, y_std=1.0):
    """Copy of the notebook's Stage 2 architecture."""
    from src.surrogate_models import ReflectionPadding2D

    def conv_block(x, filters):
        for _ in range(2):
            x = ReflectionPadding2D(padding=(1, 1))(x)
            x = layers.Conv2D(filters, 3, padding='valid')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
        return x

    inputs = keras.Input(shape=(H, W, in_ch), name="combined_input")
    x = conv_block(inputs, base_ch)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block(x, base_ch * 2)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block(x, base_ch * 4)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dense(1, activation='linear', name='throughput_standardized')(x)
    out = layers.Rescaling(scale=float(y_std), offset=float(y_mean), name='throughput')(x)
    return keras.Model(inputs=inputs, outputs=out, name='ThroughputPredictorCNN')


def make_loss(tf, keras, args, y_mean, y_std):
    huber = keras.losses.Huber(delta=1.0)

    def pair_parts(y_true, y_pred):
        t = (tf.reshape(y_true, [-1]) - y_mean) / y_std
        s = (tf.reshape(y_pred, [-1]) - y_mean) / y_std
        better = tf.cast(t[:, None] - t[None, :] > args.margin / y_std, tf.float32)  # row i beats column j
        ds = s[:, None] - s[None, :]
        return t, s, better, ds

    def ranknet(y_true, y_pred):
        _, _, better, ds = pair_parts(y_true, y_pred)
        return tf.reduce_sum(better * tf.nn.softplus(-ds)) / (tf.reduce_sum(better) + 1e-8)

    def toprank(y_true, y_pred):
        t, _, better, ds = pair_parts(y_true, y_pred)
        w = better * tf.exp(args.alpha * t)[:, None]
        return tf.reduce_sum(w * tf.nn.softplus(-ds)) / (tf.reduce_sum(w) + 1e-8)

    def listnet(y_true, y_pred):
        t = (tf.reshape(y_true, [-1]) - y_mean) / y_std
        s = (tf.reshape(y_pred, [-1]) - y_mean) / y_std
        p_true = tf.nn.softmax(t / args.tau)
        return -tf.reduce_sum(p_true * tf.nn.log_softmax(s / args.tau))

    def huber_std(y_true, y_pred):
        return huber(y_true / y_std, y_pred / y_std)

    def hybrid(y_true, y_pred):
        return huber_std(y_true, y_pred) + args.rank_weight * toprank(y_true, y_pred)

    return {"huber": huber_std, "ranknet": ranknet, "toprank": toprank,
            "listnet": listnet, "hybrid": hybrid}[args.loss]


def batch_indices(rng, y, batch_size, local_frac, local_span):
    """One epoch of index batches. A "local" batch is drawn from a window of
    layouts with similar labels, so its pairs are hard to order; the others
    are uniform random (the notebook's shuffling)."""
    n = len(y)
    order = np.argsort(y)
    window = min(n, batch_size * local_span)
    for _ in range(n // batch_size):
        if rng.random() < local_frac:
            start = rng.integers(0, n - window + 1)
            yield order[start + rng.choice(window, batch_size, replace=False)]
        else:
            yield rng.choice(n, batch_size, replace=False)


def d4(x, k, flip):
    x = np.rot90(x, k, axes=(-3, -2))
    return x[..., ::-1, :] if flip else x


def predict_tta(model, x, tta=True, batch_size=512):
    transforms = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
    out = 0.0
    for k, f in transforms:
        out = out + model.predict(np.ascontiguousarray(d4(x, k, f)), batch_size=batch_size, verbose=0).ravel()
    return out / len(transforms)


def val_metrics(y_true, y_pred):
    from src.rank_metrics import evaluate_predictions, top_pairwise_accuracy
    groups = np.zeros(len(y_true), dtype=int)
    k = max(1, len(y_true) // 100)
    m = evaluate_predictions(y_true, y_pred, groups, topk=(k,))
    m[f"top1pct_prec"] = m.pop(f"top{k}_prec")
    m["pair_acc_top25"], _ = top_pairwise_accuracy(y_true, y_pred, groups, top_frac=0.25)
    return m


def cmd_train(args):
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = np.load(cache_path(args.heatmap_model))
    keep = data["flags"] == 1 if args.subset == "filtered" else np.ones(len(data["labels"]), dtype=bool)
    path, stay = data["path"][keep], data["stay"][keep]
    conflict = (2.0 * path * stay) / (path + stay + 1e-8)
    x_all = np.concatenate([data["layouts"][keep], path, stay, conflict], axis=-1).astype(np.float32)
    y_all = data["labels"][keep].astype(np.float32)
    # Free-flow bound of each layout; the model learns y / bound (ones for --target throughput)
    if args.target == "eta":
        usp = uniform_sp_of(data["layouts"], os.path.splitext(cache_path(args.heatmap_model))[0] + "_uniform_sp.npy")
        ff_all = (LABEL_AGENTS / usp[keep]).astype(np.float32)
        if not np.all(ff_all > 0):
            raise RuntimeError(f"{np.sum(ff_all <= 0)} training layouts have a disconnected Induct-Eject pair")
    else:
        ff_all = np.ones_like(y_all)

    # Same split as the notebook (split seed fixed to 42 regardless of --seed)
    idx_tr, idx_te = notebook_split(len(y_all))
    x_tr, y_tr, x_te, y_te = x_all[idx_tr], y_all[idx_tr], x_all[idx_te], y_all[idx_te]
    ff_tr, ff_te = ff_all[idx_tr], ff_all[idx_te]
    x_ho = y_ho = ff_ho = None
    if args.extra:
        x_ex, y_ex, g_ex = load_extra(args)
        if args.target == "eta":
            if args.extra_agents != LABEL_AGENTS:
                raise ValueError(f"--target eta assumes {LABEL_AGENTS}-agent labels")
            usp_ex = uniform_sp_of(x_ex[..., :3])
            keep_ex = np.isfinite(usp_ex)
            x_ex, y_ex, g_ex, usp_ex = x_ex[keep_ex], y_ex[keep_ex], g_ex[keep_ex], usp_ex[keep_ex]
            ff_ex = (LABEL_AGENTS / usp_ex).astype(np.float32)
        else:
            ff_ex = np.ones_like(y_ex)
        hold = np.array([bool(args.extra_holdout) and re.search(args.extra_holdout, g) is not None for g in g_ex])
        x_ho, y_ho, ff_ho = x_ex[hold], y_ex[hold], ff_ex[hold]
        x_tr = np.concatenate([x_tr] + [x_ex[~hold]] * args.extra_repeat)
        y_tr = np.concatenate([y_tr] + [y_ex[~hold]] * args.extra_repeat)
        ff_tr = np.concatenate([ff_tr] + [ff_ex[~hold]] * args.extra_repeat)
        print(f"extra: {len(y_ex)} layouts ({(~hold).sum()} x{args.extra_repeat} to train, {hold.sum()} held out), "
              f"label mean={y_ex.mean():.4f} max={y_ex.max():.4f}")
    # Training target: throughput, or eta = throughput / free-flow bound
    t_tr = y_tr / ff_tr
    if args.target == "eta":
        print(f"eta: train max={t_tr.max():.4f}"
              + (f", extra max={(y_ex / ff_ex).max():.4f}" if args.extra else ""))
    y_mean, y_std = float(t_tr.mean()), float(t_tr.std()) + 1e-8
    print(f"{args.subset}: train {len(y_tr)}, val {len(y_te)}, {args.target} mean={y_mean:.4f} std={y_std:.4f}")

    H, W, C = x_tr.shape[1:]
    model = build_throughput_predictor(keras, layers, H, W, C, y_mean=y_mean, y_std=y_std)
    if args.init_from:
        model.load_weights(args.init_from)

    def generator():
        while True:
            for idx in batch_indices(rng, t_tr, args.batch_size, args.local_frac, args.local_span):
                xb = x_tr[idx]
                if args.augment:
                    ks = rng.integers(0, 4, len(idx))
                    fl = rng.random(len(idx)) < 0.5
                    xb = np.stack([d4(x, k, f) for x, k, f in zip(xb, ks, fl)])
                yield np.ascontiguousarray(xb), t_tr[idx, None]

    ds = tf.data.Dataset.from_generator(
        generator,
        output_signature=(tf.TensorSpec((None, H, W, C), tf.float32), tf.TensorSpec((None, 1), tf.float32)),
    ).prefetch(4)
    steps = len(y_tr) // args.batch_size

    warmup_steps = args.warmup_epochs * steps
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-6, decay_steps=args.epochs * steps - warmup_steps, alpha=1e-2,
        warmup_target=args.lr, warmup_steps=warmup_steps)
    optimizer = keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay, clipnorm=1.0)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "batch_normalization"])
    model.compile(optimizer=optimizer, loss=make_loss(tf, keras, args, y_mean, y_std))

    run_dir = os.path.join(PROJECT_ROOT, "train", "runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "best.weights.h5")
    history = []
    best = {"score": -np.inf}

    class Select(keras.callbacks.Callback):
        """Keep the epoch with the best validation score (no TTA, for speed)."""
        def on_epoch_end(self, epoch, logs=None):
            m = val_metrics(y_te, predict_tta(model, x_te, tta=False) * ff_te)
            m.update(epoch=epoch + 1, loss=float(logs["loss"]))
            if y_ho is not None and len(y_ho):
                for k, v in val_metrics(y_ho, predict_tta(model, x_ho, tta=False) * ff_ho).items():
                    m[f"extra_{k}"] = v
            history.append(m)
            if m[args.select] > best["score"]:
                best.update(score=m[args.select], epoch=epoch + 1)
                model.save_weights(best_path)
            extra = (f" | GA holdout kendall={m['extra_kendall_tau']:.4f} top25_pair={m['extra_pair_acc_top25']:.4f}"
                     f" mae={m['extra_mae']:.4f}" if "extra_kendall_tau" in m else "")
            print(f"  val kendall={m['kendall_tau']:.4f} top25_pair={m['pair_acc_top25']:.4f} "
                  f"top1%={m['top1pct_prec']:.3f} mae={m['mae']:.4f}{extra}  (best {args.select}="
                  f"{best['score']:.4f} @ {best['epoch']})")

    start = time.time()
    model.fit(ds, epochs=args.epochs, steps_per_epoch=steps, callbacks=[Select()], verbose=2)
    model.load_weights(best_path)
    train_seconds = time.time() - start

    # Ranking losses fix only the order; map the score back to throughput with a
    # least-squares line on the training set (order is unchanged).
    scale, offset = 1.0, 0.0
    if args.loss in ("ranknet", "toprank", "listnet"):
        s_tr = predict_tta(model, x_tr, tta=False)
        scale, offset = np.polyfit(s_tr, t_tr, 1)
        if scale <= 0:
            raise RuntimeError(f"Calibration slope is not positive ({scale}); the model did not learn the order")
    final = model
    if (scale, offset) != (1.0, 0.0):
        final = keras.Model(model.input, layers.Rescaling(float(scale), float(offset), name="calibration")(model.output))

    val = val_metrics(y_te, predict_tta(final, x_te, tta=True) * ff_te)
    val_extra = (val_metrics(y_ho, predict_tta(final, x_ho, tta=True) * ff_ho)
                 if y_ho is not None and len(y_ho) else None)
    os.makedirs(os.path.join(PROJECT_ROOT, "model"), exist_ok=True)
    model_path = os.path.join(PROJECT_ROOT, "model", f"{args.name}_throughput_predictor.keras")
    final.save(model_path)
    meta = {
        "label": "throughput",
        "tta": True,
        "target": args.target,
        "source": f"train/train_stage2_rank.py: Stage 2 retrained with loss={args.loss}, target={args.target} on the {args.subset} "
                  f"training layouts (5000-step labels)"
                  + (f" + extra {args.extra}" if args.extra else "") + f". Use with {os.path.relpath(args.heatmap_model, PROJECT_ROOT)}.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "args": vars(args) | {"func": None},
        "best_epoch": best["epoch"],
        **({"free_flow_agents": LABEL_AGENTS} if args.target == "eta" else {}),
        "calibration": {"scale": float(scale), "offset": float(offset)},
        "val_metrics_tta": val,
        "extra_holdout_metrics_tta": val_extra,
        "train_seconds": round(train_seconds, 1),
    }
    with open(os.path.splitext(model_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved {model_path} (best epoch {best['epoch']}, {train_seconds:.0f}s)")
    print("val (TTA): " + ", ".join(f"{k}={v:.4f}" for k, v in val.items() if isinstance(v, float)))
    if val_extra:
        print("GA holdout (TTA): " + ", ".join(f"{k}={v:.4f}" for k, v in val_extra.items() if isinstance(v, float)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--heatmap_model", default=os.path.join(PROJECT_ROOT, "model/filtered_heatmap_predictor.keras"))

    p = sub.add_parser("prepare", parents=[common], help="Cache Stage 1 heatmaps for the training layouts")
    p.add_argument("--throughput_model", default=os.path.join(PROJECT_ROOT, "model/filtered_throughput_predictor.keras"),
                   help="Only needed to construct the loader")
    p.add_argument("--data_dir", default=DATA_DIR)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", parents=[common], help="Train Stage 2")
    p.add_argument("--name", required=True, help="Output model/<name>_throughput_predictor.keras")
    p.add_argument("--loss", choices=["huber", "ranknet", "toprank", "listnet", "hybrid"], required=True)
    p.add_argument("--target", choices=["throughput", "eta"], default="throughput",
                   help="eta: learn throughput / free-flow bound (see the module docstring)")
    p.add_argument("--subset", choices=["filtered", "all"], default="filtered")
    p.add_argument("--local_frac", type=float, default=0.0,
                   help="Share of batches drawn from layouts with similar labels (hard pairs)")
    p.add_argument("--local_span", type=int, default=4, help="Window of a local batch, in batch sizes")
    p.add_argument("--alpha", type=float, default=1.0, help="toprank: weight exp(alpha * z) of the better layout")
    p.add_argument("--tau", type=float, default=0.5, help="listnet temperature (standardized units)")
    p.add_argument("--rank_weight", type=float, default=1.0, help="hybrid: weight of the toprank term")
    p.add_argument("--margin", type=float, default=0.0, help="Ignore pairs whose labels differ by no more than this")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--no_augment", dest="augment", action="store_false")
    p.add_argument("--select", default="kendall_tau",
                   choices=["kendall_tau", "spearman", "pair_acc_top25", "top1pct_prec"],
                   help="Validation metric used to keep the best epoch")
    p.add_argument("--init_from", default=None, help="Start from these Stage 2 weights (.weights.h5)")
    p.add_argument("--extra", nargs="*", default=[],
                   help="Benchmark-format dirs with RHCR labels to add to the training set (Step 5)")
    p.add_argument("--extra_agents", type=int, default=30)
    p.add_argument("--extra_step", type=int, default=5000, help="Label horizon of the extra data (training labels use 5000)")
    p.add_argument("--extra_holdout", default="", help="Regex on group_id: those extra layouts are held out")
    p.add_argument("--extra_repeat", type=int, default=1, help="Oversample the extra training layouts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    p.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
