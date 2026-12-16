"""Tests for codebook-based activation and embedding compression."""

import keras
import numpy as np
from keras import layers

from qkeras import QActivation
from qkeras.codebook import activation_compression, two_tier_embedding_compression


def _model():
    inputs = layers.Input((6,))
    x = layers.Dense(8, activation="relu", name="d1")(inputs)
    x = QActivation("quantized_relu(4)", name="act")(x)
    x = layers.Dense(2, name="d2")(x)
    return keras.Model(inputs, x)


def test_activation_compression_builds_codebook():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(32, 6)).astype("float32")
    y = rng.uniform(size=(32, 2)).astype("float32")
    bits = 2

    tables, models, km_models = activation_compression(
        _model(), {"loss": "mse", "optimizer": "sgd"}, [2], bits, x, y, x, y
    )

    assert len(tables) == len(km_models) == 1
    assert len(models) == 2  # the model is split around the compressed layer
    codebook, in_out = tables[0]
    assert len(codebook) == 2**bits
    # every input code maps to a valid codebook index
    assert in_out.min() >= 0 and in_out.max() < 2**bits
    # the codebook values are representable by the layer's quantized_relu(4)
    assert np.all(codebook >= 0)


def test_two_tier_embedding_compression_tables_are_consistent():
    """index_table / cluster_index / codebook must reproduce the embeddings.

    Regression: index_table[row] was overwritten with the codes of the last row
    of its block, so it did not match the returned quantized embeddings.
    """
    rng = np.random.default_rng(1)
    # 4 values per row and bits=2 (4 centers) guarantees every block has enough
    # samples for the second-tier KMeans, whatever the first-tier split is.
    embeddings = rng.normal(size=(60, 4)).astype("float32")
    bits = 2

    index_table, cluster_index, codebook, new_embeddings = (
        two_tier_embedding_compression(embeddings, bits)
    )

    assert index_table.shape == embeddings.shape
    assert cluster_index.shape == (embeddings.shape[0],)
    assert codebook.shape == (2**bits, 2**bits)
    assert new_embeddings.shape == embeddings.shape

    # decoding the tables gives exactly the quantized embeddings
    decoded = codebook[cluster_index[:, None], index_table]
    np.testing.assert_allclose(decoded, new_embeddings, rtol=1e-6)
    # and the reconstruction is reasonably close to the original
    assert np.mean(np.abs(new_embeddings - embeddings)) < np.mean(np.abs(embeddings))
