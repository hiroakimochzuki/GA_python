"""RHCR completed-task surrogate model inference."""

import json
import os
import sys
import tempfile
import zipfile

# The installed CUDA/cuDNN runtime cannot execute these saved models reliably.
# Set this before importing TensorFlow so model variables are created on CPU.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np


def build_edge_fade_mask(height, width, fade_width=2):
    """Recreate the helper referenced by the saved heatmap Lambda layer."""
    import tensorflow as tf
    h_ramp = tf.linspace(0.0, 1.0, fade_width + 1)[1:]
    w_ramp = tf.linspace(0.0, 1.0, fade_width + 1)[1:]
    h_mask = tf.concat(
        [h_ramp, tf.ones([height - 2 * fade_width]), tf.reverse(h_ramp, [0])],
        axis=0,
    )
    w_mask = tf.concat(
        [w_ramp, tf.ones([width - 2 * fade_width]), tf.reverse(w_ramp, [0])],
        axis=0,
    )
    mask = tf.reshape(h_mask, [height, 1]) * tf.reshape(w_mask, [1, width])
    return tf.reshape(mask, [1, height, width, 1])


def _normalize_batch_norm_config(config):
    config = dict(config)
    axis = config.get("axis")
    if isinstance(axis, (list, tuple)) and len(axis) == 1:
        config["axis"] = axis[0]
    return config


class _LegacyBatchNormalization:
    @classmethod
    def from_config(cls, config):
        from tensorflow import keras
        return keras.layers.BatchNormalization(
            **_normalize_batch_norm_config(config)
        )


def _legacy_batch_normalization_from_config(config):
    """Build a Keras 3 BatchNormalization from an old axis-list config."""
    config = dict(config)
    axis = config.get("axis")
    if isinstance(axis, (list, tuple)) and len(axis) == 1:
        config["axis"] = axis[0]
    return _original_batch_normalization_from_config(config)


def _legacy_lambda_from_config(config):
    """Drop legacy Lambda metadata no longer accepted by Keras 3."""
    config = dict(config)
    function = config.get("function")
    if isinstance(function, list) and len(function) == 3:
        from keras.src.utils import python_utils
        config["function"] = python_utils.func_load(
            function[0],
            defaults=function[1],
            closure=function[2],
            globs={"build_edge_fade_mask": build_edge_fade_mask},
        )
    if config.get("output_shape") is None:
        if config.get("name") == "passable_mask":
            config["output_shape"] = (18, 18, 1)
        elif config.get("name") == "edge_fade_mask":
            # The saved helper returns a fixed leading batch dimension.
            config["output_shape"] = (1, 18, 18, 1)
    for key in ("function_type", "module", "output_shape_type", "output_shape_module"):
        config.pop(key, None)
    from tensorflow import keras
    return keras.layers.Lambda(**config)


def _is_legacy_tensor_ref(value):
    return (isinstance(value, list) and len(value) == 3 and isinstance(value[0], str)
            and isinstance(value[1], int) and isinstance(value[2], int))


def _legacy_tensor_placeholder(ref):
    # The shape is a placeholder; Keras replaces it with the real tensor.
    return {
        "class_name": "__keras_tensor__",
        "config": {"shape": [], "dtype": "float32", "keras_history": list(ref[:3])},
    }


def _convert_legacy_tensor_kwargs(model_config):
    """Rewrite Keras 2 node data that Keras 3 cannot rebuild.

    - Keras 2 gives a nested Sequential an extra internal node 0, so calls on
      it are saved as node 1; Keras 3 only creates the call node. Without the
      shift, Keras 3 keeps re-queuing the node and never finishes loading.
    - Keras 3 passes legacy node kwargs through unchanged, so the `value`
      input of a self-attention layer would arrive as ['layer_name', 0, 0]
      instead of a tensor.
    Returns True when the config was changed.
    """
    changed = False
    layers = model_config.get("config", {}).get("layers", [])
    sequential_names = {
        layer["name"] for layer in layers if layer.get("class_name") == "Sequential"
    }
    for layer in layers:
        for node in layer.get("inbound_nodes", []):
            if not isinstance(node, list):
                continue
            for input_data in node:
                if input_data[0] in sequential_names and input_data[1] > 0:
                    input_data[1] -= 1
                    changed = True

    for layer in layers:
        nodes = layer.get("inbound_nodes", [])
        for i, node in enumerate(nodes):
            if not (isinstance(node, list) and len(node) == 1 and len(node[0]) == 4):
                continue
            kwargs = node[0][3]
            if not any(_is_legacy_tensor_ref(v) for v in kwargs.values()):
                continue
            nodes[i] = {
                "args": [_legacy_tensor_placeholder(node[0])],
                "kwargs": {
                    key: _legacy_tensor_placeholder(value)
                    if _is_legacy_tensor_ref(value) else value
                    for key, value in kwargs.items()
                },
            }
            changed = True
    return changed


_LEGACY_MHA_WEIGHT_GROUPS = ("_query_dense", "_key_dense", "_value_dense", "_output_dense")


def _rename_legacy_weight_groups(weights_path):
    """Rename Keras 2 MultiHeadAttention weight groups to their Keras 3 names."""
    import h5py
    renames = []
    with h5py.File(weights_path, "r+") as weights:
        weights.visit(
            lambda name: renames.append(name)
            if name.rsplit("/", 1)[-1] in _LEGACY_MHA_WEIGHT_GROUPS else None
        )
        for name in renames:
            parent, child = name.rsplit("/", 1)
            weights.move(name, f"{parent}/{child[1:]}")
    return bool(renames)


def _load_legacy_model(keras, path, **kwargs):
    """Load a Keras 2.15 .keras file with Keras 3, converting what differs."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        with zipfile.ZipFile(path) as archive:
            config = json.loads(archive.read("config.json"))
            weights_path = os.path.join(tmp_dir, "model.weights.h5")
            with open(weights_path, "wb") as weights_file:
                weights_file.write(archive.read("model.weights.h5"))
            changed = _convert_legacy_tensor_kwargs(config)
            changed = _rename_legacy_weight_groups(weights_path) or changed
            if not changed:
                return keras.models.load_model(path, **kwargs)

            patched_path = os.path.join(tmp_dir, os.path.basename(path))
            with zipfile.ZipFile(patched_path, "w") as patched:
                for item in archive.infolist():
                    if item.filename == "config.json":
                        patched.writestr(item, json.dumps(config))
                    elif item.filename == "model.weights.h5":
                        with open(weights_path, "rb") as weights_file:
                            patched.writestr(item, weights_file.read())
                    else:
                        patched.writestr(item, archive.read(item.filename))
        return keras.models.load_model(patched_path, **kwargs)


def layout_info_to_model_input(layout_info):
    """Convert a MAPF layout to obstacle/source/goal channels."""
    height, width = layout_info["grid_size"]
    model_input = np.zeros((height, width, 3), dtype=np.float32)

    for x, y in layout_info["obstacles"]:
        if 0 <= x < height and 0 <= y < width:
            model_input[x, y, 0] = 1.0

    for source, goal in layout_info["agents"]:
        sx, sy = source
        gx, gy = goal
        if 0 <= sx < height and 0 <= sy < width:
            model_input[sx, sy, 1] = 1.0
        if 0 <= gx < height and 0 <= gy < width:
            model_input[gx, gy, 2] = 1.0

    return model_input


def _conflict_map(path_heatmap, stay_heatmap):
    return (2.0 * path_heatmap * stay_heatmap) / (
        path_heatmap + stay_heatmap + 1e-8
    )


class SurrogateEvaluator:
    """Evaluate a layout with the saved Stage1 and Stage2 Keras models."""

    def __init__(self, heatmap_model_path, throughput_model_path,
                 target_step=None, batch_size=32, num_agents=None,
                 objective_agents=None, objective_refs=None, objective_agg="mean"):
        self.heatmap_model_path = os.path.abspath(heatmap_model_path)
        self.throughput_model_path = os.path.abspath(throughput_model_path)
        self.target_step = target_step
        self.batch_size = batch_size
        # Fed to throughput models that take the number of agents as a second
        # input (train/train_stage2_multiN.py); ignored by the others
        self.num_agents = num_agents
        # Multi-N objective (models with agents_input only): predict at every N
        # in objective_agents and report agg_N(pred_N / ref_N) instead of one
        # throughput; agg is "mean" or "min" (worst case). The score is still
        # reported as completed tasks (score * target_step), so the GA treats it
        # like a throughput. ref_N defaults to the training label mean at N.
        self.objective_agents = list(objective_agents) if objective_agents else None
        self.objective_refs = dict(objective_refs) if objective_refs else {}
        self.objective_agg = objective_agg
        self._heatmap_model = None
        self._throughput_model = None
        self._load_label_metadata()

    def _load_label_metadata(self):
        """Read how the throughput model's output maps back to its label.

        A JSON file next to the model (same name, .json) may give the label
        kind ("completed_tasks" or "throughput") and the mean/std used to
        standardize it during training. Without it, the output is taken as
        completed tasks as-is.
        """
        self.label = "completed_tasks"
        self.label_mean = 0.0
        self.label_std = 1.0
        self.tta = False
        self.agents_input = False
        self.target = "throughput"
        # Stage 1 that takes the number of agents (train/train_stage1_multiN.py):
        # its heatmaps are predicted at the N being scored
        self.heatmap_agents_input = False
        heatmap_meta_path = os.path.splitext(self.heatmap_model_path)[0] + ".json"
        if os.path.isfile(heatmap_meta_path):
            with open(heatmap_meta_path) as f:
                self.heatmap_agents_input = bool(json.load(f).get("agents_input", False))
        if self.heatmap_agents_input and not (self.num_agents or self.objective_agents):
            raise ValueError(f"{self.heatmap_model_path} takes the number of agents; pass num_agents.")
        meta_path = os.path.splitext(self.throughput_model_path)[0] + ".json"
        if not os.path.isfile(meta_path):
            return
        with open(meta_path) as f:
            meta = json.load(f)
        self.label = meta.get("label", self.label)
        self.label_mean = float(meta.get("label_mean", self.label_mean))
        self.label_std = float(meta.get("label_std", self.label_std))
        self.tta = bool(meta.get("tta", self.tta))
        # Direction-aware Stage 2 (src/direction.py): 4 extra input channels,
        # the moves a one-way aisle forbids
        self.direction_input = bool(meta.get("direction_input", False))
        self.agents_input = bool(meta.get("agents_input", False))
        # target "eta": the model predicts throughput / free-flow bound
        # (num_agents / mean Induct-Eject distance, src/flow_cost.py), and the
        # bound is multiplied back here. Models without agents_input learned eta
        # at free_flow_agents agents, so that N is used for the bound.
        self.target = meta.get("target", "throughput")
        self.free_flow_agents = meta.get("free_flow_agents")
        if self.target not in ("throughput", "eta"):
            raise ValueError(f"Unknown surrogate target '{self.target}' in {meta_path}")
        if self.target == "eta" and self.label != "throughput":
            raise ValueError("An eta model must have label 'throughput'.")
        if self.objective_agents:
            if not self.agents_input:
                raise ValueError("A multi-N objective needs a model that takes the number of agents.")
            if self.objective_agg not in ("mean", "min"):
                raise ValueError(f"Unknown multi-N aggregation '{self.objective_agg}'")
            if self.label != "throughput":
                raise ValueError("A multi-N objective needs a throughput model.")
            label_means = {int(k): v for k, v in meta.get("label_mean_per_n", {}).items()}
            for n in self.objective_agents:
                self.objective_refs.setdefault(n, label_means.get(n))
                if not self.objective_refs[n]:
                    raise ValueError(f"No reference throughput for N={n}; pass objective_refs.")
            self.num_agents = self.num_agents or self.objective_agents[0]
        if self.agents_input and not self.num_agents:
            raise ValueError(f"{self.throughput_model_path} takes the number of agents; pass num_agents.")
        if self.label not in ("completed_tasks", "throughput"):
            raise ValueError(f"Unknown surrogate label '{self.label}' in {meta_path}")
        if self.label == "throughput" and not self.target_step:
            raise ValueError("A throughput surrogate needs target_step to report completed tasks.")

    def _load_models(self):
        if self._heatmap_model is not None:
            return
        try:
            from tensorflow import keras
        except ImportError as exc:
            raise RuntimeError(
                "Surrogate evaluation requires TensorFlow in the selected Python environment."
            ) from exc

        # Models saved by older Keras versions may serialize Functional as
        # keras.src.engine.functional; Keras 3 moved it to models.functional.
        from keras.src.models import functional as functional_module
        sys.modules.setdefault("keras.src.engine.functional", functional_module)

        missing = [
            path for path in (self.heatmap_model_path, self.throughput_model_path)
            if not os.path.isfile(path)
        ]
        if missing:
            raise FileNotFoundError(
                "Surrogate model file(s) not found: " + ", ".join(missing)
            )

        from . import surrogate_models
        custom_objects = {
            "BatchNormalization": _LegacyBatchNormalization,
            **surrogate_models.CUSTOM_OBJECTS,
        }
        global _original_batch_normalization_from_config
        global _original_lambda_from_config
        global _original_multi_head_attention_from_config
        _original_batch_normalization_from_config = keras.layers.BatchNormalization.from_config
        _original_lambda_from_config = keras.layers.Lambda.from_config
        _original_multi_head_attention_from_config = keras.layers.MultiHeadAttention.from_config
        keras.layers.BatchNormalization.from_config = staticmethod(
            _legacy_batch_normalization_from_config
        )
        keras.layers.Lambda.from_config = staticmethod(_legacy_lambda_from_config)
        keras.layers.MultiHeadAttention.from_config = staticmethod(
            surrogate_models.legacy_multi_head_attention_from_config
        )
        try:
            self._heatmap_model = _load_legacy_model(
                keras,
                self.heatmap_model_path,
                custom_objects=custom_objects,
                compile=False,
                safe_mode=False,
            )
            self._throughput_model = _load_legacy_model(
                keras,
                self.throughput_model_path,
                custom_objects=custom_objects,
                compile=False,
            )
        finally:
            keras.layers.BatchNormalization.from_config = (
                _original_batch_normalization_from_config
            )
            keras.layers.Lambda.from_config = _original_lambda_from_config
            keras.layers.MultiHeadAttention.from_config = (
                _original_multi_head_attention_from_config
            )

    def conflict_maps(self, layout_infos):
        """Stage 1 only: conflict map (N, H, W) of each layout, indexed [x, y]
        like layout_info cells. Used by the heatmap-guided mutation."""
        self._load_models()
        if not layout_infos:
            return np.zeros((0,) + tuple(self._heatmap_model.inputs[0].shape[1:3]))
        import tensorflow as tf
        layouts = np.stack([layout_info_to_model_input(li) for li in layout_infos])
        maps = []
        for start in range(0, len(layouts), self.batch_size):
            with tf.device("/CPU:0"):
                path_heatmap, stay_heatmap = self._heatmaps(
                    layouts[start:start + self.batch_size], self.num_agents or (self.objective_agents or [None])[0])
            maps.append(_conflict_map(path_heatmap.numpy(), stay_heatmap.numpy())[..., 0])
        return np.concatenate(maps)

    def _heatmaps(self, layout, n):
        """Stage 1 (path, stay) tensors of a layout batch, at n agents (a number,
        or one per layout) when the heatmap model takes the number of agents."""
        inputs = [layout]
        if self.heatmap_agents_input:
            n = np.asarray(n, dtype=np.float32).reshape(-1, 1)
            inputs.append(np.ascontiguousarray(np.broadcast_to(n, (len(layout), 1))))
        return self._heatmap_model(inputs, training=False)

    def stage2_inputs(self, layout_infos, n):
        """Stage 2 image input (layout, path, stay, conflict) at n agents, before
        TTA, and the mean Induct-Eject distance of each layout. Used to fine-tune
        Stage 2 during the GA (src/online_update.py)."""
        self._load_models()
        if getattr(self, "direction_input", False):
            raise NotImplementedError("Fine-tuning a direction-aware Stage 2 is not supported.")
        import tensorflow as tf
        from .flow_cost import uniform_sp_from_input
        layouts = np.stack([layout_info_to_model_input(li) for li in layout_infos])
        out = []
        for start in range(0, len(layouts), self.batch_size):
            layout = layouts[start:start + self.batch_size]
            with tf.device("/CPU:0"):
                path_heatmap, stay_heatmap = self._heatmaps(layout, n)
            path_heatmap, stay_heatmap = path_heatmap.numpy(), stay_heatmap.numpy()
            out.append(np.concatenate([layout, path_heatmap, stay_heatmap,
                                       _conflict_map(path_heatmap, stay_heatmap)], axis=-1))
        return np.concatenate(out).astype(np.float32), np.array([uniform_sp_from_input(img) for img in layouts])

    def evaluate(self, layout_info, individual_id=None, target_step=None,
                 save_paths_dir=None, solver_override=None):
        del individual_id, target_step, save_paths_dir, solver_override
        return self.evaluate_batch([layout_info])[0]

    def evaluate_batch(self, layout_infos):
        """Evaluate many layouts with one forward pass per chunk.

        Calling the models directly on a stacked batch avoids the per-call
        overhead of predict(), which dominates when layouts are evaluated
        one at a time.
        """
        if not layout_infos:
            return []
        self._load_models()

        layouts = np.stack([layout_info_to_model_input(li) for li in layout_infos])
        expected_shape = self._heatmap_model.inputs[0].shape[1:]
        if tuple(layouts.shape[1:]) != tuple(expected_shape):
            raise ValueError(
                f"Surrogate input shape mismatch: layout is {layouts.shape[1:]}, "
                f"model expects {expected_shape}."
            )

        import tensorflow as tf
        predictions = []
        for start in range(0, len(layouts), self.batch_size):
            layout = layouts[start:start + self.batch_size]

            def stage2_input(n):
                with tf.device("/CPU:0"):
                    path_heatmap, stay_heatmap = self._heatmaps(layout, n)
                path_heatmap = path_heatmap.numpy()
                stay_heatmap = stay_heatmap.numpy()
                return np.concatenate(
                    [layout, path_heatmap, stay_heatmap,
                     _conflict_map(path_heatmap, stay_heatmap)], axis=-1
                )

            combined = None
            blocked = None
            if self.direction_input:
                from .direction import blocked_moves, d4_allow
                blocked = np.stack([blocked_moves(li) for li in layout_infos[start:start + self.batch_size]])
            if self.target == "eta":
                from .flow_cost import uniform_sp_from_input
                uniform_sp = np.array([uniform_sp_from_input(img) for img in layout])
            # With TTA, average over the 8 rotations/flips of the grid, as the
            # model was trained with that augmentation.
            transforms = [(k, flip) for k in range(4) for flip in (False, True)] if self.tta else [(0, False)]
            per_n = []
            for n in self.objective_agents or [self.num_agents]:
                if combined is None or self.heatmap_agents_input:
                    combined = stage2_input(n)
                prediction = 0.0
                for k, flip in transforms:
                    x = np.rot90(combined, k, axes=(1, 2))
                    if flip:
                        x = x[:, :, ::-1]
                    if blocked is not None:
                        # move channels are permuted along with the grid
                        x = np.concatenate([x, d4_allow(blocked, k, flip)], axis=-1)
                    inputs = [np.ascontiguousarray(x)]
                    if self.agents_input:
                        inputs.append(np.full((len(x), 1), float(n), dtype=np.float32))
                    with tf.device("/CPU:0"):
                        out = self._throughput_model(inputs, training=False)
                    prediction = prediction + np.asarray(out).reshape(-1)
                prediction = prediction / len(transforms)
                if self.target == "eta":
                    prediction = prediction * (float(n if self.agents_input else self.free_flow_agents) / uniform_sp)
                per_n.append(prediction)
            predictions.append(np.stack(per_n, axis=1))
        predictions = np.maximum(
            0.0, np.concatenate(predictions) * self.label_std + self.label_mean
        )  # (layouts, number of N)
        per_agents = None
        if self.objective_agents:
            per_agents = predictions
            ratios = predictions / np.array([self.objective_refs[n] for n in self.objective_agents])
            predictions = ratios.mean(axis=1) if self.objective_agg == "mean" else ratios.min(axis=1)
        else:
            predictions = predictions[:, 0]
        if self.label == "throughput":
            # Report completed tasks over the surrogate horizon so the GA's
            # metrics treat both kinds of surrogate the same way.
            predictions = predictions * self.target_step

        results = [
            {
                "completed_tasks": float(prediction),
                "total_runtime": 0.0,
                "total_cost": 0.0,
            }
            for prediction in predictions
        ]
        if per_agents is not None:
            # Predicted throughput at each N behind the multi-N score
            for r, row in zip(results, per_agents):
                r["pred_throughput_per_agents"] = {int(n): float(v) for n, v in zip(self.objective_agents, row)}
        return results