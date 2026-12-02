"""Custom Keras objects needed when loading the saved heatmap model."""

import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable()
class ReflectionPadding2D(keras.layers.Layer):
    def __init__(self, padding=(1, 1), **kwargs):
        super().__init__(**kwargs)
        self.padding = tuple(padding)

    def call(self, inputs):
        pad_h, pad_w = self.padding
        return tf.pad(
            inputs,
            [[0, 0], [pad_h, pad_h], [pad_w, pad_w], [0, 0]],
            mode="REFLECT",
        )

    def get_config(self):
        config = super().get_config()
        config.update({"padding": self.padding})
        return config

@keras.utils.register_keras_serializable()
class PassableMask(keras.layers.Layer):
    """1 - obstacle channel of the layout input (the notebook's passable_mask Lambda)."""

    def call(self, inputs):
        return 1.0 - inputs[:, :, :, 0:1]


@keras.utils.register_keras_serializable()
class EdgeFadeMask(keras.layers.Layer):
    """Constant (1, H, W, 1) mask rising linearly over the outer fade_width cells
    (the notebook's edge_fade_mask Lambda, build_edge_fade_mask)."""

    def __init__(self, height=18, width=18, fade_width=2, **kwargs):
        super().__init__(**kwargs)
        self.height, self.width, self.fade_width = height, width, fade_width

    def call(self, inputs):
        f = self.fade_width
        ramp = tf.linspace(0.0, 1.0, f + 1)[1:]
        h = tf.concat([ramp, tf.ones([self.height - 2 * f]), tf.reverse(ramp, [0])], axis=0)
        w = tf.concat([ramp, tf.ones([self.width - 2 * f]), tf.reverse(ramp, [0])], axis=0)
        mask = tf.reshape(h, [self.height, 1]) * tf.reshape(w, [1, self.width])
        return tf.reshape(mask, [1, self.height, self.width, 1])

    def get_config(self):
        config = super().get_config()
        config.update({"height": self.height, "width": self.width, "fade_width": self.fade_width})
        return config


# Layers used by the transformer models. They were saved without a
# registration package, so they are passed to load_model via CUSTOM_OBJECTS.
# Definitions follow heatmap_path_transformer.ipynb.

class TransformerBlock2D(keras.layers.Layer):
    """Multi-head self-attention block over a 2D feature map."""

    def __init__(self, num_heads=4, key_dim=32, mlp_dim=128, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout

    def build(self, input_shape):
        _, h, w, c = input_shape
        self.pos_emb = self.add_weight(
            name="pos_emb",
            shape=(1, h * w, c),
            initializer="truncated_normal",
            trainable=True,
        )
        self.norm1 = keras.layers.LayerNormalization(epsilon=1e-6)
        self.mha = keras.layers.MultiHeadAttention(
            num_heads=self.num_heads, key_dim=self.key_dim
        )
        self.norm2 = keras.layers.LayerNormalization(epsilon=1e-6)
        self.mlp = keras.Sequential([
            keras.layers.Dense(self.mlp_dim, activation=tf.nn.gelu),
            keras.layers.Dropout(self.dropout_rate),
            keras.layers.Dense(c),
            keras.layers.Dropout(self.dropout_rate),
        ])

    def call(self, x):
        batch = tf.shape(x)[0]
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        c = x.shape[-1]

        x_flat = tf.reshape(x, [batch, h * w, c])
        x_flat = x_flat + self.pos_emb

        norm_x = self.norm1(x_flat)
        x_flat = x_flat + self.mha(query=norm_x, value=norm_x, key=norm_x)

        norm_x2 = self.norm2(x_flat)
        x_flat = x_flat + self.mlp(norm_x2)

        return tf.reshape(x_flat, [batch, h, w, c])


class Add2DPositionEmbedding(keras.layers.Layer):
    """Add a learnable 2D position embedding to a (B, H, W, C) tensor."""

    def build(self, input_shape):
        _, h, w, c = input_shape
        self.pos_emb = self.add_weight(
            name="pos_embedding_2d",
            shape=(1, h, w, c),
            initializer="truncated_normal",
            trainable=True,
        )

    def call(self, x):
        return x + self.pos_emb


class AttentionPooling(keras.layers.Layer):
    """Attention-weighted pooling over the sequence axis."""

    def build(self, input_shape):
        self.score_dense = keras.layers.Dense(1)

    def call(self, x):
        attn_weights = tf.nn.softmax(self.score_dense(x), axis=1)
        return tf.reduce_sum(x * attn_weights, axis=1)


def legacy_multi_head_attention_from_config(config):
    """Restore a MultiHeadAttention layer from a Keras 2.15 config.

    Keras 2.15 stores the query/key/value shapes in the layer config, while
    the build config only holds a single input shape that Keras 3 cannot pass
    to MultiHeadAttention.build(). The layer stays a plain MultiHeadAttention
    because Keras 3 derives weight paths from the class name.
    """
    config = dict(config)
    shapes = {key: config.pop(key, None)
              for key in ("query_shape", "key_shape", "value_shape")}
    layer = keras.layers.MultiHeadAttention(**config)
    if shapes["query_shape"] and shapes["value_shape"]:
        def build_from_config(build_config):
            layer.build(shapes["query_shape"], shapes["value_shape"], shapes["key_shape"])
        layer.build_from_config = build_from_config
    return layer


CUSTOM_OBJECTS = {
    "ReflectionPadding2D": ReflectionPadding2D,
    "PassableMask": PassableMask,
    "EdgeFadeMask": EdgeFadeMask,
    "TransformerBlock2D": TransformerBlock2D,
    "Add2DPositionEmbedding": Add2DPositionEmbedding,
    "AttentionPooling": AttentionPooling,
}
