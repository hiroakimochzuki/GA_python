"""Direction-aware Stage 2: the 30-agent Stage 2 with 4 extra input channels,
the moves a one-way aisle forbids (src/direction.blocked_moves), so the
surrogate can score layouts with one-way aisles.

The model is s5_huber_ft's architecture (train_stage2_rank.build_throughput_predictor)
with 10 input channels instead of 6. All weights are copied from
--init_from_model; the first convolution gets zero weights for the 4 new
channels, so before training the model equals that model, and a two-way
layout (all new channels zero) is scored exactly as before. Fine-tuned with
Huber on standardized labels (the model's own output scaling), D4
augmentation that permutes the move channels with the grid
(src/direction.d4_allow).

Data: benchmark-format dirs (layouts.csv with an optional "directions"
column, results.csv), labels = mean throughput over the RHCR seeds at
--agents / --target_step. Layouts whose group_id matches --holdout are kept for
validation, where besides the usual metrics the order of the direction
variants of one layout is scored ("within": Kendall tau / pair accuracy over
the variants of each layout, averaged).

Example:
  P=/home/suzlab/miniconda3/bin/python
  $P train/train_stage2_dir.py --name dir_ft --data bench/data/ga_train bench/data/oneway_train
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

from train_stage2_rank import build_throughput_predictor, d4, val_metrics  # noqa: E402


def load_data(args):
    """x (layout + Stage 1 heatmaps + conflict + blocked moves), label, group, parent per row."""
    import tensorflow as tf
    from bench.build_benchmark import layout_info_of
    import src.facility as facility
    from src.direction import blocked_moves
    from src.surrogate import SurrogateEvaluator, layout_info_to_model_input

    facilities = facility.load_facilities_from_file(os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    base, base_index, blocked, rows, labels, groups, parents = [], {}, [], [], [], [], []
    for d in args.data:
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        sums = {}
        with open(os.path.join(d, "results.csv")) as f:
            for r in csv.DictReader(f):
                if (r["status"] == "ok" and int(r["num_agents"]) == args.agents
                        and int(r["target_step"]) == args.target_step):
                    s = sums.setdefault(r["layout_id"], [0.0, 0])
                    s[0] += float(r["throughput"])
                    s[1] += 1
        with open(os.path.join(d, "layouts.csv")) as f:
            for r in csv.DictReader(f):
                if r["layout_id"] not in sums:
                    continue
                info = layout_info_of(r, facilities, flow, meta)
                if r["genes"] not in base_index:
                    base_index[r["genes"]] = len(base)
                    base.append(layout_info_to_model_input(info))
                rows.append(base_index[r["genes"]])
                blocked.append(blocked_moves(info))
                t, c = sums[r["layout_id"]]
                labels.append(t / c)
                groups.append(r["group_id"])
                parents.append(r.get("parent_id") or r["layout_id"])
    layouts = np.stack(base).astype(np.float32)

    evaluator = SurrogateEvaluator(args.heatmap_model, os.path.join(PROJECT_ROOT, "model/filtered_throughput_predictor.keras"),
                                   target_step=1)
    evaluator._load_models()
    paths, stays = [], []
    for start in range(0, len(layouts), 256):
        with tf.device("/CPU:0"):
            p, s = evaluator._heatmap_model([layouts[start:start + 256]], training=False)
        paths.append(p.numpy())
        stays.append(s.numpy())
    path, stay = np.concatenate(paths), np.concatenate(stays)
    conflict = (2.0 * path * stay) / (path + stay + 1e-8)
    x = np.concatenate([layouts, path, stay, conflict], axis=-1).astype(np.float32)
    return (x, np.asarray(rows), np.stack(blocked), np.asarray(labels, dtype=np.float32),
            np.asarray(groups), np.asarray(parents))


def transform(x, b, k, flip):
    """D4 transform of the 6 base channels and the 4 move channels together."""
    from src.direction import d4_allow
    return np.concatenate([d4(x, k, flip), d4_allow(b, k, flip)], axis=-1)


def predict_tta(model, x, b, tta=True, batch_size=512):
    transforms = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
    out = 0.0
    for k, f in transforms:
        out = out + model.predict(np.ascontiguousarray(transform(x, b, k, f)), batch_size=batch_size,
                                  verbose=0).ravel()
    return out / len(transforms)


def within_metrics(y, p, parents):
    """Mean Kendall tau and pair accuracy over the direction variants of each layout."""
    from scipy.stats import kendalltau
    taus, hits, pairs = [], 0, 0
    for par in np.unique(parents):
        m = parents == par
        if m.sum() < 3:
            continue
        yt, yp = y[m], p[m]
        taus.append(kendalltau(yt, yp).statistic)
        for i in range(len(yt)):
            for j in range(i + 1, len(yt)):
                if yt[i] != yt[j]:
                    pairs += 1
                    hits += (yt[i] - yt[j]) * (yp[i] - yp[j]) > 0
    return {"within_tau": float(np.nanmean(taus)), "within_pair_acc": hits / max(pairs, 1),
            "within_layouts": len(taus)}


def load_source(keras, path):
    from src.surrogate_models import CUSTOM_OBJECTS, ReflectionPadding2D
    return keras.models.load_model(path, custom_objects={**CUSTOM_OBJECTS, "ReflectionPadding2D": ReflectionPadding2D},
                                   compile=False, safe_mode=False)


def build_from_source(keras, layers, src, H, W, C, new_ch):
    """The 6-channel source model with new_ch extra input channels: same output
    scaling (its Rescaling layer holds that in its config, not as weights), all
    weights copied, zero first-conv weights for the extra channels."""
    scaling = src.get_layer("throughput")
    model = build_throughput_predictor(keras, layers, H, W, C + new_ch,
                                       y_mean=float(scaling.offset), y_std=float(scaling.scale))
    src_w = [l for l in src.layers if l.get_weights()]
    dst_w = [l for l in model.layers if l.get_weights()]
    assert len(src_w) == len(dst_w), (len(src_w), len(dst_w))
    first = True
    for a, b in zip(src_w, dst_w):
        w = a.get_weights()
        if first and isinstance(a, keras.layers.Conv2D):
            k = w[0]
            w[0] = np.concatenate([k, np.zeros(k.shape[:2] + (new_ch,) + k.shape[3:], k.dtype)], axis=2)
            first = False
        b.set_weights(w)
    return model, float(scaling.scale), float(scaling.offset)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", nargs="+", default=[os.path.join(PROJECT_ROOT, "bench/data/ga_train"),
                                                      os.path.join(PROJECT_ROOT, "bench/data/oneway_train")])
    parser.add_argument("--agents", type=int, default=30)
    parser.add_argument("--target_step", type=int, default=1000)
    parser.add_argument("--holdout", default=r"gadata_s(19|20)$", help="Regex on group_id kept for validation")
    parser.add_argument("--heatmap_model", default=os.path.join(PROJECT_ROOT, "model/filtered_heatmap_predictor.keras"))
    parser.add_argument("--init_from_model", default=os.path.join(PROJECT_ROOT, "model/s5_huber_ft_throughput_predictor.keras"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPU's cuDNN fails to initialize
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from src.direction import d4_allow

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    x, row, bl, y, groups, parents = load_data(args)
    hold = np.array([re.search(args.holdout, g) is not None for g in groups]) if args.holdout else np.zeros(len(y), bool)
    tr, va = np.where(~hold)[0], np.where(hold)[0]
    one_way = bl.reshape(len(bl), -1).any(axis=1)
    print(f"{len(x)} layouts, {len(y)} samples ({one_way.sum()} with one-way aisles): train {len(tr)}, holdout {len(va)}")

    H, W, C = x.shape[1:]
    model, y_std, y_mean = build_from_source(keras, layers, load_source(keras, args.init_from_model), H, W, C, 4)
    print(f"Copied weights from {args.init_from_model} (output scale {y_std:.4f}, offset {y_mean:.4f})")
    p0 = predict_tta(model, x[row[va]], bl[va], tta=False)

    def generator():
        while True:
            order = rng.permutation(tr)
            for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
                idx = order[start:start + args.batch_size]
                ks = rng.integers(0, 4, len(idx))
                fl = rng.random(len(idx)) < 0.5
                xb = np.stack([transform(x[row[i]], bl[i], k, f) for i, k, f in zip(idx, ks, fl)])
                yield np.ascontiguousarray(xb), y[idx, None]

    ds = tf.data.Dataset.from_generator(
        generator, output_signature=(tf.TensorSpec((None, H, W, C + 4), tf.float32),
                                     tf.TensorSpec((None, 1), tf.float32))).prefetch(4)
    steps = len(tr) // args.batch_size
    warmup = args.warmup_epochs * steps
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-6, decay_steps=args.epochs * steps - warmup, alpha=1e-2,
        warmup_target=args.lr, warmup_steps=warmup)
    optimizer = keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay, clipnorm=1.0)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "batch_normalization"])
    huber = keras.losses.Huber(delta=1.0)

    @tf.function
    def train_step(xb, yb):
        with tf.GradientTape() as tape:
            l = huber(yb / y_std, model(xb, training=True) / y_std)
        grads = tape.gradient(l, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return l

    def metrics(pred):
        m = val_metrics(y[va], pred)
        m.update(within_metrics(y[va], pred, parents[va]))
        ow = one_way[va]
        if ow.sum() > 2:
            m["tau_one_way"] = val_metrics(y[va][ow], pred[ow])["kendall_tau"]
        return m

    m0 = metrics(p0)
    print("before training: " + " ".join(f"{k}={v:.3f}" for k, v in m0.items() if isinstance(v, float)))
    run_dir = os.path.join(PROJECT_ROOT, "train", "runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "best.weights.h5")
    history, best = [], {"score": -np.inf, "epoch": 0}
    it = iter(ds)
    start = time.time()
    for epoch in range(args.epochs):
        losses = [float(train_step(*next(it))) for _ in range(steps)]
        m = metrics(predict_tta(model, x[row[va]], bl[va], tta=False))
        # overall order and the order of directions within a layout both matter
        score = m["kendall_tau"] + m["within_tau"]
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), **{k: v for k, v in m.items()}})
        if score > best["score"]:
            best.update(score=score, epoch=epoch + 1)
            model.save_weights(best_path)
        print(f"epoch {epoch + 1}/{args.epochs} loss={np.mean(losses):.4f} tau={m['kendall_tau']:.3f} "
              f"tau_one_way={m.get('tau_one_way', np.nan):.3f} within_tau={m['within_tau']:.3f} "
              f"within_pair={m['within_pair_acc']:.3f} mae={m['mae']:.3f}  (best {best['score']:.4f} @ {best['epoch']})",
              flush=True)
    model.load_weights(best_path)
    train_seconds = time.time() - start

    final = metrics(predict_tta(model, x[row[va]], bl[va], tta=True))
    model_path = os.path.join(PROJECT_ROOT, "model", f"{args.name}_throughput_predictor.keras")
    model.save(model_path)
    meta = {
        "label": "throughput",
        "tta": True,
        "direction_input": True,
        "source": f"train/train_stage2_dir.py: Stage 2 with 4 extra channels (moves forbidden by one-way aisles), "
                  f"fine-tuned from {os.path.relpath(args.init_from_model, PROJECT_ROOT)} on {args.data} at "
                  f"N={args.agents}, {args.target_step}-step labels. Use with "
                  f"{os.path.relpath(args.heatmap_model, PROJECT_ROOT)}.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "args": vars(args),
        "best_epoch": best["epoch"],
        "holdout_metrics_before": m0,
        "holdout_metrics_tta": final,
        "train_seconds": round(train_seconds, 1),
    }
    with open(os.path.splitext(model_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2, default=str)
    print(f"\nSaved {model_path} (best epoch {best['epoch']}, {train_seconds:.0f}s)")
    print("holdout (TTA): " + ", ".join(f"{k}={v:.4f}" for k, v in final.items() if isinstance(v, float)))


if __name__ == "__main__":
    main()
