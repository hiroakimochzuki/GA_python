"""Direction proposal model (src/direction_proposal.py): pseudo labels from
the direction search on the direction-aware surrogate, then training.

  label  for every layout of --src_dir, start from the fixed rule (--start_rule)
         and run src/direction.local_search on the surrogate (--surrogate) for
         --rounds x --proposals; write the directions found and the predicted
         throughput of the start and of the result to <labels>
         (--shard i --shards n splits the layouts over processes)
  train  fit the proposal model to those directions (per-cell blocked moves,
         masked binary cross-entropy, D4 augmentation), keep --holdout groups
         for validation, and report there the predicted throughput reached by
         the rule, the proposal and the search

Example:
  P=/home/suzlab/miniconda3/bin/python
  for i in 0 1 2 3; do $P train/train_direction_proposal.py label --shard $i --shards 4 & done; wait
  $P train/train_direction_proposal.py train --name dirprop
"""

import argparse
import csv
import glob
import json
import os
import random
import re
import sys
import time
from datetime import datetime

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "bench"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RULE = "rule:frac=0.25,min_len=3,phase_h=0,phase_v=0,axes=hv"
LABEL_FIELDS = ["layout_id", "group_id", "genes", "start_pred", "search_pred", "directions"]


def load_infos(src_dir):
    import src.facility as facility
    from build_benchmark import build_layout_info, str_to_genes
    with open(os.path.join(src_dir, "meta.json")) as f:
        meta = json.load(f)
    fac = facility.load_facilities_from_file(meta["args"]["facilities"])
    flow = facility.load_flow_pair_from_file(meta["args"]["flows"])
    with open(os.path.join(src_dir, "layouts.csv")) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        info = build_layout_info(fac, flow, str_to_genes(r["genes"]))
        if info is not None:
            out.append((r, info))
    return out


def surrogate(path, heatmap_model):
    from src.surrogate import SurrogateEvaluator
    return SurrogateEvaluator(heatmap_model, path, target_step=1000, num_agents=30)


def cmd_label(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from src import direction
    rows = load_infos(args.src_dir)[args.shard::args.shards]
    ev = surrogate(args.surrogate, args.heatmap_model)
    rule = direction.parse_spec(args.start_rule)
    rng = random.Random(args.seed + args.shard)
    out_path = f"{args.labels}.shard{args.shard}"
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {r["layout_id"] for r in csv.DictReader(f)}
    f = open(out_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
    if not done:
        w.writeheader()
    todo = [(r, info) for r, info in rows if r["layout_id"] not in done]
    start = time.time()
    for k in range(0, len(todo), args.chunk):
        chunk = todo[k:k + args.chunk]
        dls = [direction.DirectedLayout(info) for _, info in chunk]
        infos = []
        for (_, info), dl in zip(chunk, dls):
            seg_dirs, allow = dl.rule(rule)
            infos.append(direction.with_directions(info, seg_dirs, allow))
        res = ev.evaluate_batch(infos)
        found = direction.local_search(ev.evaluate_batch,
                                       [(i, dl, r["completed_tasks"], r) for i, dl, r in zip(infos, dls, res)],
                                       args.rounds, args.proposals, rng)
        for (r, _), r0, (dirs, score, _) in zip(chunk, res, found):
            w.writerow({"layout_id": r["layout_id"], "group_id": r["group_id"], "genes": r["genes"],
                        "start_pred": r0["completed_tasks"] / 1000, "search_pred": score / 1000,
                        "directions": "segs:" + " ".join(map(str, dirs))})
        f.flush()
        n = k + len(chunk)
        print(f"shard {args.shard}: {n}/{len(todo)} layouts, {time.time() - start:.0f}s", flush=True)
    f.close()


def read_labels(path):
    rows = []
    for p in sorted(glob.glob(f"{path}.shard*")):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def cmd_train(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    import src.facility as facility
    from build_benchmark import build_layout_info, str_to_genes
    from src import direction
    from src import direction_proposal as dp
    from src.surrogate import SurrogateEvaluator
    from train_stage2_rank import d4

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    labels = read_labels(args.labels)
    fac = facility.load_facilities_from_file(os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    infos, dls, targets, masks = [], [], [], []
    for r in labels:
        info = build_layout_info(fac, flow, str_to_genes(r["genes"]))
        dl = direction.DirectedLayout(info)
        dirs, allow = dl.apply(direction.parse_spec(r["directions"]))
        infos.append(info)
        dls.append(dl)
        targets.append(direction.blocked_moves(direction.with_directions(info, dirs, allow)))
        # moves inside eligible segments (the only ones a direction can change)
        el = direction.permissions(dl.free, dl.segs, [0] * len(dl.segs))
        el_cells = np.zeros(dl.free.shape, bool)
        for (_, _, cells), ok in zip(dl.segs, dl.eligible):
            if ok:
                for c in cells:
                    el_cells[c] = True
        masks.append((el & el_cells[..., None]).astype(np.float32))
    stage1 = SurrogateEvaluator(args.heatmap_model, os.path.join(PROJECT_ROOT, "model/filtered_throughput_predictor.keras"),
                                target_step=1)
    x = np.concatenate([dp.features(stage1, infos[i:i + 256], dls[i:i + 256]) for i in range(0, len(infos), 256)])
    t, m = np.stack(targets), np.stack(masks)
    hold = np.array([re.search(args.holdout, r["group_id"]) is not None for r in labels])
    tr, va = np.where(~hold)[0], np.where(hold)[0]
    print(f"{len(labels)} layouts: train {len(tr)}, holdout {len(va)}; blocked share {t.sum() / m.sum():.3f}")

    H, W_ = x.shape[1:3]
    model = dp.build_model(keras, layers, H, W_)

    def aug(i, k, f):
        xi = d4(x[i], k, f)
        return xi, direction.d4_allow(t[i], k, f), direction.d4_allow(m[i], k, f)

    def generator():
        while True:
            order = rng.permutation(tr)
            for s in range(0, len(order) - args.batch_size + 1, args.batch_size):
                idx = order[s:s + args.batch_size]
                b = [aug(i, k, f) for i, k, f in zip(idx, rng.integers(0, 4, len(idx)), rng.random(len(idx)) < 0.5)]
                yield (np.ascontiguousarray(np.stack([v[0] for v in b])),
                       np.ascontiguousarray(np.stack([np.concatenate([v[1], v[2]], -1) for v in b])))

    def masked_bce(ym, p):
        y, mk = ym[..., :4], ym[..., 4:]
        p = tf.clip_by_value(p, 1e-6, 1 - 1e-6)
        l = -(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
        return tf.reduce_sum(l * mk) / (tf.reduce_sum(mk) + 1e-8)

    ds = tf.data.Dataset.from_generator(generator, output_signature=(
        tf.TensorSpec((None, H, W_, x.shape[-1]), tf.float32), tf.TensorSpec((None, H, W_, 8), tf.float32))).prefetch(4)
    steps = len(tr) // args.batch_size
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=keras.optimizers.schedules.CosineDecay(
        args.lr, args.epochs * steps, alpha=1e-2), weight_decay=1e-4), loss=masked_bce)

    def val_acc():
        p = model.predict(x[va], verbose=0)
        mk = m[va] > 0
        return float(((p > 0.5) == (t[va] > 0.5))[mk].mean())

    start = time.time()
    for epoch in range(args.epochs):
        h = model.fit(ds, epochs=1, steps_per_epoch=steps, verbose=0)
        print(f"epoch {epoch + 1}/{args.epochs} loss={h.history['loss'][0]:.4f} holdout move acc={val_acc():.3f}",
              flush=True)
    train_seconds = time.time() - start
    model_path = os.path.join(PROJECT_ROOT, "model", f"{args.name}_direction_proposal.keras")
    model.save(model_path)

    # Holdout: predicted throughput of the rule, the proposal (repaired) and the search
    ev = surrogate(args.surrogate, args.heatmap_model)
    prob = model.predict(x[va], verbose=0)
    rule = direction.parse_spec(RULE)
    prop_infos, rule_infos = [], []
    for i, p in zip(va, prob):
        dirs, allow = dls[i].apply(dp.decode(p, dls[i]))
        prop_infos.append(direction.with_directions(infos[i], dirs, allow))
        dirs, allow = dls[i].rule(rule)
        rule_infos.append(direction.with_directions(infos[i], dirs, allow))
    pred_prop = np.array([r["completed_tasks"] / 1000 for r in ev.evaluate_batch(prop_infos)])
    pred_rule = np.array([r["completed_tasks"] / 1000 for r in ev.evaluate_batch(rule_infos)])
    pred_two = np.array([r["completed_tasks"] / 1000 for r in ev.evaluate_batch([infos[i] for i in va])])
    pred_search = np.array([float(labels[i]["search_pred"]) for i in va])
    summary = {"two_way": float(pred_two.mean()), "rule": float(pred_rule.mean()),
               "proposal": float(pred_prop.mean()), "search": float(pred_search.mean()),
               "move_acc": val_acc()}
    print("holdout mean predicted throughput: " + ", ".join(f"{k}={v:.4f}" for k, v in summary.items()))
    meta = {"source": "train/train_direction_proposal.py: per-cell blocked-move probabilities, "
                      f"pseudo labels = direction search on {os.path.relpath(args.surrogate, PROJECT_ROOT)}",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join([sys.executable] + sys.argv),
            "args": {k: v for k, v in vars(args).items() if k != "func"},
            "holdout": summary, "train_seconds": round(train_seconds, 1)}
    with open(os.path.splitext(model_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Saved {model_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("label", cmd_label), ("train", cmd_train)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--labels", default=os.path.join(PROJECT_ROOT, "bench/data/oneway_labels/labels.csv"))
        p.add_argument("--surrogate", default=os.path.join(PROJECT_ROOT, "model/dir_ft_throughput_predictor.keras"))
        p.add_argument("--heatmap_model", default=os.path.join(PROJECT_ROOT, "model/filtered_heatmap_predictor.keras"))
        p.add_argument("--seed", type=int, default=0)
    lab = sub.choices["label"]
    lab.add_argument("--src_dir", default=os.path.join(PROJECT_ROOT, "bench/data/ga_train"))
    lab.add_argument("--start_rule", default=RULE)
    lab.add_argument("--rounds", type=int, default=10)
    lab.add_argument("--proposals", type=int, default=24)
    lab.add_argument("--chunk", type=int, default=50)
    lab.add_argument("--shard", type=int, default=0)
    lab.add_argument("--shards", type=int, default=1)
    tr = sub.choices["train"]
    tr.add_argument("--name", default="dirprop")
    tr.add_argument("--holdout", default=r"gadata_s(19|20)$")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch_size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if args.command == "label":
        os.makedirs(os.path.dirname(args.labels), exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
