"""Direction proposal model: layout -> one-way pattern, to start the GA's
direction search (src/direction.local_search) from a learned guess instead of
a fixed rule.

The model is a small fully convolutional net (two levels, U-Net style). Input
per cell: the 6 Stage 2 channels (obstacle / source / goal, Stage 1 path and
stay heatmaps, conflict) and the traffic of the segments through the cell.
Output per cell: for each of the 4 moves (N, W, S, E) the probability that a
one-way aisle forbids it, i.e. the same encoding as the direction-aware
Stage 2's extra channels (src/direction.blocked_moves), so D4 augmentation
just permutes the 4 channels (src/direction.d4_allow).

Decoding to segment directions: for a horizontal segment, average the
predicted probability that E and that W is blocked over its cells; if neither
reaches 0.5 the segment stays two-way, otherwise the less blocked direction
is the allowed one (W blocked -> +1 = eastwards). Same for vertical segments
with S / N. Then the usual repair (strong connectivity).
"""

import os

import numpy as np

from src.direction import E, N, S, W

IN_CHANNELS = 7


def traffic_map(dl):
    """(X, Y) traffic of the busiest segment through each cell, scaled to [0, 1]."""
    out = np.zeros(dl.free.shape, dtype=np.float32)
    top = max(float(np.max(dl.traffic)), 1e-8) if len(dl.traffic) else 1.0
    for (_, _, cells), t in zip(dl.segs, dl.traffic):
        for c in cells:
            out[c] = max(out[c], t / top)
    return out


def build_model(keras, layers, H, W_, base_ch=32):
    from src.surrogate_models import ReflectionPadding2D

    def conv(x, filters):
        for _ in range(2):
            x = ReflectionPadding2D(padding=(1, 1))(x)
            x = layers.Conv2D(filters, 3, padding="valid")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return x

    x_in = keras.Input(shape=(H, W_, IN_CHANNELS), name="proposal_input")
    c1 = conv(x_in, base_ch)
    c2 = conv(layers.MaxPooling2D(2)(c1), base_ch * 2)
    c3 = conv(layers.MaxPooling2D(2)(c2), base_ch * 4)
    # 18 -> 9 -> 4: upsample back with explicit sizes (9 and 18 are not powers of 2)
    u2 = layers.Resizing(c2.shape[1], c2.shape[2], interpolation="nearest")(c3)
    d2 = conv(layers.Concatenate()([u2, c2]), base_ch * 2)
    u1 = layers.Resizing(c1.shape[1], c1.shape[2], interpolation="nearest")(d2)
    d1 = conv(layers.Concatenate()([u1, c1]), base_ch)
    out = layers.Conv2D(4, 1, activation="sigmoid", name="blocked_prob")(d1)
    return keras.Model(x_in, out, name="DirectionProposal")


def decode(prob, dl):
    """Segment directions from per-cell blocked probabilities (X, Y, 4)."""
    dirs = []
    for (axis, _, cells), ok in zip(dl.segs, dl.eligible):
        if not ok:
            dirs.append(0)
            continue
        fwd_blocked, bwd_blocked = (E, W) if axis == "h" else (S, N)
        pf = float(np.mean([prob[c][fwd_blocked] for c in cells]))
        pb = float(np.mean([prob[c][bwd_blocked] for c in cells]))
        if max(pf, pb) < 0.5:
            dirs.append(0)
        else:
            dirs.append(1 if pb > pf else -1)  # backward blocked -> forward allowed
    return dirs


class DirectionProposer:
    """Loads a trained proposal model; propose() gives segment directions."""

    def __init__(self, model_path, heatmap_model_path):
        from src.surrogate import SurrogateEvaluator
        self.model_path = os.path.abspath(model_path)
        # only Stage 1 is used; the throughput model path is a placeholder
        self.stage1 = SurrogateEvaluator(heatmap_model_path, model_path, target_step=1)
        self._model = None

    def _load(self):
        if self._model is None:
            from tensorflow import keras
            from src.surrogate_models import CUSTOM_OBJECTS, ReflectionPadding2D
            self._model = keras.models.load_model(
                self.model_path, custom_objects={**CUSTOM_OBJECTS, "ReflectionPadding2D": ReflectionPadding2D},
                compile=False, safe_mode=False)

    def features(self, layout_infos, dls):
        return features(self.stage1, layout_infos, dls)

    def propose_batch(self, layout_infos, dls):
        self._load()
        x = self.features(layout_infos, dls)
        prob = self._model.predict(x, verbose=0)
        return [decode(p, dl) for p, dl in zip(prob, dls)]

    def propose(self, layout_info, dl):
        return self.propose_batch([layout_info], [dl])[0]


def stage1_maps(stage1, layout_infos):
    """(n, X, Y, 6): layout channels, Stage 1 path / stay heatmaps, conflict."""
    import tensorflow as tf
    from src.surrogate import _conflict_map, layout_info_to_model_input
    if stage1._heatmap_model is None:
        _load_heatmap_only(stage1)
    layouts = np.stack([layout_info_to_model_input(li) for li in layout_infos])
    with tf.device("/CPU:0"):
        path, stay = stage1._heatmap_model([layouts], training=False)
    path, stay = path.numpy(), stay.numpy()
    return np.concatenate([layouts, path, stay, _conflict_map(path, stay)], axis=-1).astype(np.float32)


def _load_heatmap_only(stage1):
    """Load just the Stage 1 model of a SurrogateEvaluator."""
    real = stage1.throughput_model_path
    stage1.throughput_model_path = os.path.join(os.path.dirname(stage1.heatmap_model_path),
                                                "filtered_throughput_predictor.keras")
    try:
        stage1._load_models()
    finally:
        stage1.throughput_model_path = real


def features(stage1, layout_infos, dls):
    base = stage1_maps(stage1, layout_infos)
    traffic = np.stack([traffic_map(dl) for dl in dls])[..., None]
    return np.concatenate([base, traffic], axis=-1)
