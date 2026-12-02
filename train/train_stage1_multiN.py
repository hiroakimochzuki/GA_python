"""Stage 1 (path / stay heatmaps) that takes the number of agents N as a second
input, so the predicted congestion maps change with the fleet size.

The network is the notebook's Stage 1 U-Net (ifloat/notebooks/model/task/
heatmap_path.ipynb, build_heatmap_predictor: one encoder, a path and a stay
decoder, softplus outputs times the passable mask, the path map also times the
edge-fade mask). N modulates the features after each of the ten conv blocks:

    e = Dense(32, relu)((N - 30) / 20)
    x <- x * (1 + gamma(e)) + beta(e)       (per channel, FiLM)

with gamma/beta Dense layers that start at zero, and the conv/BN/output weights
copied from a trained single-N Stage 1 (--init_from), so before training the
model gives exactly the single-N maps at every N.

Labels: the path/stay heatmaps of the multi-N RHCR runs
(bench/run_heatmap_labels.sh -> <data>/heatmaps/a<N>_s<seed>/<layout_id>.npy,
src/heatmap_labels.py), at 1000 steps. Losses as in the notebook: SSIM +
weighted log-cosh for the path map, weighted MSE (x5) for the stay map. The
same D4 transform is applied to the input and both maps (the edge-fade and the
spatial loss weights are D4-symmetric).

Validation per held-out set (D = notebook's validation split, GA = GA runs
19-20) and N; epoch 0 is the single-N model, i.e. the baseline.

Example:
  P=/home/suzlab/miniconda3/bin/python
  $P train/train_stage1_multiN.py --name s1N --data bench/data/ga_train bench/data/trainset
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

from train_stage2_multiN import N_CENTER, N_SCALE, held_set
from train_stage2_rank import d4


def load_data(args):
    """x (layout images), path, stay labels, N, group id per (layout, N) sample;
    row = index of the sample's layout in x."""
    from bench.build_benchmark import layout_info_of
    import src.facility as facility
    from src.surrogate import layout_info_to_model_input

    facilities = facility.load_facilities_from_file(os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    inputs, rows, paths, stays, ns, groups = [], [], [], [], [], []
    for d in args.data:
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        with open(os.path.join(d, "layouts.csv")) as f:
            for r in csv.DictReader(f):
                files = [(n, os.path.join(d, "heatmaps", f"a{n}_s{args.rhcr_seed}", f"{r['layout_id']}.npy"))
                         for n in args.agents]
                files = [(n, p) for n, p in files if os.path.exists(p)]
                if not files:
                    continue
                inputs.append(layout_info_to_model_input(layout_info_of(r, facilities, flow, meta)))
                for n, p in files:
                    path, stay = np.load(p)
                    rows.append(len(inputs) - 1)
                    paths.append(path)
                    stays.append(stay)
                    ns.append(n)
                    groups.append(r["group_id"])
    return (np.stack(inputs).astype(np.float32), np.asarray(rows), np.stack(paths)[..., None].astype(np.float32),
            np.stack(stays)[..., None].astype(np.float32), np.asarray(ns, dtype=np.float32), np.asarray(groups))


def build_model(keras, layers, H, W, base_ch=32, film=True):
    """The notebook's Stage 1 with N as a second input. Conv/BN layers get the
    names Keras gave the notebook model (conv2d, conv2d_1, ...: encoder, path
    decoder, stay decoder) so that copy_pretrained can match them by name."""
    from src.surrogate_models import EdgeFadeMask, PassableMask, ReflectionPadding2D

    count = {"conv2d": 0, "batch_normalization": 0}

    def name(kind):
        i = count[kind]
        count[kind] += 1
        return kind if i == 0 else f"{kind}_{i}"

    x_in = keras.Input(shape=(H, W, 3), name="layout_input")
    n_in = keras.Input(shape=(1,), name="num_agents")
    n = layers.Rescaling(1.0 / N_SCALE, offset=-N_CENTER / N_SCALE, name="n_scaled")(n_in)
    e = layers.Dense(32, activation="relu", name="n_embed")(n)
    blocks = []

    def conv_block(x, filters):
        for _ in range(2):
            x = ReflectionPadding2D(padding=(1, 1))(x)
            x = layers.Conv2D(filters, 3, padding="valid", name=name("conv2d"))(x)
            x = layers.BatchNormalization(name=name("batch_normalization"))(x)
            x = layers.Activation("relu")(x)
        if film:
            i = len(blocks)
            gamma = layers.Dense(filters, kernel_initializer="zeros", name=f"film{i}_gamma")(e)
            beta = layers.Dense(filters, kernel_initializer="zeros", name=f"film{i}_beta")(e)
            scale = layers.Reshape((1, 1, filters))(layers.Rescaling(1.0, offset=1.0)(gamma))
            x = layers.Add()([layers.Multiply()([x, scale]), layers.Reshape((1, 1, filters))(beta)])
        blocks.append(x)
        return x

    e1 = conv_block(x_in, base_ch)
    e2 = conv_block(layers.MaxPooling2D(2)(e1), base_ch * 2)
    e3 = conv_block(layers.MaxPooling2D(2)(e2), base_ch * 4)
    b = conv_block(layers.MaxPooling2D(2)(e3), base_ch * 8)

    def decoder(b):
        x = b
        for skip, filters in ((e3, base_ch * 4), (e2, base_ch * 2), (e1, base_ch)):
            x = layers.UpSampling2D(2)(x)
            x = layers.Resizing(skip.shape[1], skip.shape[2])(x)
            x = conv_block(layers.Concatenate()([x, skip]), filters)
        return layers.Resizing(H, W)(x)

    d_path, d_stay = decoder(b), decoder(b)
    passable = PassableMask(name="passable_mask")(x_in)
    out_path = layers.Activation("softplus")(layers.Conv2D(1, 1, name="out_path_raw")(d_path))
    out_path = layers.Multiply()([out_path, passable])
    edge = EdgeFadeMask(H, W, fade_width=2, name="edge_fade_mask")(x_in)
    out_path = layers.Multiply(name="path_heatmap")([out_path, edge])
    out_stay = layers.Activation("softplus")(layers.Conv2D(1, 1, name="out_stay_raw")(d_stay))
    out_stay = layers.Multiply(name="stay_heatmap")([out_stay, passable])
    return keras.Model([x_in, n_in], [out_path, out_stay], name="HeatmapPredictorCNN_N")


def copy_pretrained(model, src):
    kinds = ("Conv2D", "BatchNormalization")
    copied = 0
    for layer in src.layers:
        if type(layer).__name__ in kinds or "BatchNormalization" in type(layer).__name__:
            model.get_layer(layer.name).set_weights(layer.get_weights())
            copied += 1
    return copied


def path_loss(tf, y_true, y_pred):
    """Notebook's ssim_logcosh_path_loss"""
    H, W = tf.shape(y_true)[1], tf.shape(y_true)[2]
    log_cosh = tf.math.log(tf.math.cosh(y_pred - y_true))
    active = 1.0 + 4.0 * tf.cast(y_true > 0, tf.float32)
    hc = tf.cast(tf.range(H), tf.float32)
    wc = tf.cast(tf.range(W), tf.float32)
    hw = 1.0 - 0.5 * tf.exp(-((hc - tf.cast(H - 1, tf.float32) / 2.0) ** 2) / (2.0 * (tf.cast(H, tf.float32) / 4.0) ** 2))
    ww = 1.0 - 0.5 * tf.exp(-((wc - tf.cast(W - 1, tf.float32) / 2.0) ** 2) / (2.0 * (tf.cast(W, tf.float32) / 4.0) ** 2))
    spatial = tf.reshape(hw, [1, -1, 1, 1]) * tf.reshape(ww, [1, 1, -1, 1])
    ssim = tf.image.ssim(y_true, y_pred, max_val=1.0)
    return tf.reduce_mean(active * spatial * log_cosh) + 0.5 * (1.0 - tf.reduce_mean(ssim))


def stay_loss(tf, y_true, y_pred):
    """Notebook's weighted_mse_stay"""
    return tf.reduce_mean((1.0 + 10.0 * tf.cast(y_true > 0, tf.float32)) * tf.square(y_true - y_pred))


def map_metrics(true, pred):
    """Mean per-map Pearson correlation and mean absolute error (x1000)"""
    t = true.reshape(len(true), -1)
    p = pred.reshape(len(pred), -1)
    tc, pc = t - t.mean(1, keepdims=True), p - p.mean(1, keepdims=True)
    corr = (tc * pc).sum(1) / (np.sqrt((tc ** 2).sum(1) * (pc ** 2).sum(1)) + 1e-12)
    return {"corr": float(corr.mean()), "mae_x1000": float(np.abs(t - p).mean() * 1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Output model/<name>_heatmap_predictor.keras")
    parser.add_argument("--data", nargs="+", default=[os.path.join(PROJECT_ROOT, "bench/data/ga_train"),
                                                      os.path.join(PROJECT_ROOT, "bench/data/trainset")])
    parser.add_argument("--agents", type=int, nargs="+", default=[10, 30, 50])
    parser.add_argument("--rhcr_seed", type=int, default=1)
    parser.add_argument("--holdout", default=r"gadata_s(19|20)$|^D_val$",
                        help="Regex on group_id kept for validation (D_val = the notebook's validation split)")
    parser.add_argument("--init_from", default=os.path.join(PROJECT_ROOT, "model/filtered_heatmap_predictor.keras"),
                        help="Single-N Stage 1 whose weights start the model ('' = from scratch)")
    parser.add_argument("--no_film", dest="film", action="store_false",
                        help="Without the N input's FiLM layers (single-N model retrained on the same labels)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--stay_weight", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPU's cuDNN fails to initialize
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    x, row, path, stay, ns, groups = load_data(args)
    hold = np.array([re.search(args.holdout, g) is not None for g in groups]) if args.holdout else np.zeros(len(ns), bool)
    tr, va = np.where(~hold)[0], np.where(hold)[0]
    sets = np.array([held_set(g) for g in groups])
    print(f"{len(x)} layouts, {len(ns)} (layout, N) samples: train {len(tr)}, holdout {len(va)}")
    for n in args.agents:
        print(f"  N={n}: {int((ns[tr] == n).sum())} train, {int((ns[va] == n).sum())} holdout")

    H, W = x.shape[1:3]
    model = build_model(keras, layers, H, W, film=args.film)
    if args.init_from:
        from src.surrogate import SurrogateEvaluator
        ev = SurrogateEvaluator(args.init_from, os.path.join(PROJECT_ROOT, "model/filtered_throughput_predictor.keras"),
                                target_step=1)
        ev._load_models()
        print(f"Copied {copy_pretrained(model, ev._heatmap_model)} layers from {args.init_from}")
        # Check: with zero FiLM the model must reproduce the single-N maps
        k = min(8, len(x))
        p0, s0 = ev._heatmap_model([x[:k]], training=False)
        p1, s1 = model([x[:k], np.full((k, 1), 50.0, np.float32)], training=False)
        diff = max(float(np.abs(p0 - p1).max()), float(np.abs(s0 - s1).max()))
        print(f"  start == single-N model: max |diff| = {diff:.2e}")
        if diff > 1e-5:
            raise RuntimeError("The copied model does not reproduce the single-N Stage 1")

    def generator():
        while True:
            order = rng.permutation(tr)
            for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
                idx = order[start:start + args.batch_size]
                ks = rng.integers(0, 4, len(idx))
                fl = rng.random(len(idx)) < 0.5
                xb = np.stack([d4(v, k, f) for v, k, f in zip(x[row[idx]], ks, fl)])
                pb = np.stack([d4(v, k, f) for v, k, f in zip(path[idx], ks, fl)])
                sb = np.stack([d4(v, k, f) for v, k, f in zip(stay[idx], ks, fl)])
                yield (np.ascontiguousarray(xb), ns[idx, None]), (np.ascontiguousarray(pb), np.ascontiguousarray(sb))

    spec = tf.TensorSpec((None, H, W, 1), tf.float32)
    ds = tf.data.Dataset.from_generator(
        generator,
        output_signature=((tf.TensorSpec((None, H, W, 3), tf.float32), tf.TensorSpec((None, 1), tf.float32)),
                          (spec, spec)),
    ).prefetch(4)
    steps = len(tr) // args.batch_size
    warmup = args.warmup_epochs * steps
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-6, decay_steps=args.epochs * steps - warmup, alpha=1e-2,
        warmup_target=args.lr, warmup_steps=warmup)
    optimizer = keras.optimizers.Adam(learning_rate=schedule, clipnorm=1.0)

    @tf.function
    def train_step(xb, nb, pb, sb):
        with tf.GradientTape() as tape:
            pp, sp = model([xb, nb], training=True)
            lp, ls = path_loss(tf, pb, pp), stay_loss(tf, sb, sp)
            loss = lp + args.stay_weight * ls
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    def predict(idx, batch_size=256):
        pp, sp = [], []
        for start in range(0, len(idx), batch_size):
            j = idx[start:start + batch_size]
            p, s = model([x[row[j]], ns[j, None]], training=False)
            pp.append(np.asarray(p))
            sp.append(np.asarray(s))
        return np.concatenate(pp), np.concatenate(sp)

    def evaluate():
        pp, sp = predict(va)
        out = {"loss": float(path_loss(tf, path[va], pp) + args.stay_weight * stay_loss(tf, stay[va], sp))}
        for st in sorted(set(sets[va].tolist())):
            for n in args.agents:
                m = (sets[va] == st) & (ns[va] == n)
                if m.sum():
                    for k, v in map_metrics(path[va][m], pp[m]).items():
                        out[f"{st}@N{n}_path_{k}"] = v
                    for k, v in map_metrics(stay[va][m], sp[m]).items():
                        out[f"{st}@N{n}_stay_{k}"] = v
        return out

    def show(m):
        return " ".join(f"{k.split('_')[0]}:{m[k]:.3f}" for k in m if k.endswith("path_corr")) + \
            " | stay " + " ".join(f"{k.split('_')[0]}:{m[k]:.3f}" for k in m if k.endswith("stay_corr"))

    run_dir = os.path.join(PROJECT_ROOT, "train", "runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "best.weights.h5")
    baseline = evaluate()
    print(f"epoch 0 (start) holdout loss={baseline['loss']:.5f}  path corr {show(baseline)}", flush=True)
    history = [{"epoch": 0, **baseline}]
    best = {"loss": baseline["loss"], "epoch": 0}
    model.save_weights(best_path)
    it = iter(ds)
    start = time.time()
    for epoch in range(args.epochs):
        losses = []
        for _ in range(steps):
            (xb, nb), (pb, sb) = next(it)
            losses.append(float(train_step(xb, nb, pb, sb)))
        m = evaluate()
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), **m})
        if m["loss"] < best["loss"]:
            best.update(loss=m["loss"], epoch=epoch + 1)
            model.save_weights(best_path)
        print(f"epoch {epoch + 1}/{args.epochs} train={np.mean(losses):.5f} holdout loss={m['loss']:.5f}  "
              f"path corr {show(m)}  (best @ {best['epoch']})", flush=True)
    model.load_weights(best_path)
    train_seconds = time.time() - start
    final = evaluate()

    model_path = os.path.join(PROJECT_ROOT, "model", f"{args.name}_heatmap_predictor.keras")
    # Without FiLM the N input is not connected to the outputs, and Keras cannot
    # load such a model; save the image-only model instead (agents_input false).
    (model if args.film else keras.Model(model.inputs[0], model.outputs, name=model.name)).save(model_path)
    meta = {
        "agents_input": bool(args.film),
        "source": f"train/train_stage1_multiN.py: Stage 1 with the number of agents as an input"
                  f"{' (FiLM)' if args.film else ' (no FiLM: N is ignored)'}, trained on the heatmaps of "
                  f"{args.data} at N={args.agents}, RHCR seed {args.rhcr_seed}, 1000 steps"
                  + (f", starting from {os.path.relpath(args.init_from, PROJECT_ROOT)}" if args.init_from else "") + ".",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "args": vars(args),
        "best_epoch": best["epoch"],
        "holdout_start": baseline,
        "holdout_final": final,
        "train_seconds": round(train_seconds, 1),
    }
    with open(os.path.splitext(model_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved {model_path} (best epoch {best['epoch']}, {train_seconds:.0f}s)")
    print("holdout, start -> final:")
    for k in final:
        print(f"  {k}: {baseline[k]:.4f} -> {final[k]:.4f}")


if __name__ == "__main__":
    main()
