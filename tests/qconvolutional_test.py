# Copyright 2019 Google LLC
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Test layers from qconvolutional.py."""

import os
import tempfile

import keras
import numpy as np
import pytest
from keras.backend import clear_session
from keras.layers import Activation, Flatten, Input
from keras.models import Model
from numpy.testing import assert_allclose, assert_array_equal, assert_equal

from qkeras import (
    QActivation,
    QConv1D,
    QConv1DTranspose,
    QConv2D,
    QConv2DTranspose,
    QDense,
    QSeparableConv1D,
    QSeparableConv2D,
    binary,
    extract_model_operations,
    print_qstats,
    quantized_bits,
    quantized_relu,
    ternary,
)
from qkeras.utils import (
    load_qmodel,
    model_save_quantized_weights,
    quantized_model_from_json,
)

# set random seed
keras.utils.set_random_seed(812)


def test_qnetwork():

    x = x_in = Input((28, 28, 1), name="input")

    x = QSeparableConv2D(
        32,
        (2, 2),
        strides=(2, 2),
        depthwise_quantizer=binary(alpha=1.0),
        pointwise_quantizer=quantized_bits(4, 0, 1, alpha=1.0),
        activation=quantized_bits(6, 2, 1, alpha=1.0),
        bias_quantizer=quantized_bits(4, 0, 1),
        name="conv2d_0_m",
    )(x)

    x = QActivation("quantized_relu(6,2,1)", name="act0_m")(x)

    x = QConv2D(
        64,
        (3, 3),
        strides=(2, 2),
        kernel_quantizer=ternary(alpha=1.0),
        bias_quantizer=quantized_bits(4, 0, 1),
        activation=quantized_relu(6, 3, 1),
        name="conv2d_1_m",
    )(x)

    x = QConv2D(
        64,
        (2, 2),
        strides=(2, 2),
        kernel_quantizer=quantized_bits(6, 2, 1, alpha=1.0),
        bias_quantizer=quantized_bits(4, 0, 1),
        name="conv2d_2_m",
    )(x)

    x = QActivation("quantized_relu(6,4,1)", name="act2_m")(x)

    x = Flatten(name="flatten")(x)

    x = QDense(
        10,
        kernel_quantizer=quantized_bits(6, 2, 1, alpha=1.0),
        bias_quantizer=quantized_bits(4, 0, 1),
        name="dense",
    )(x)

    x = Activation("softmax", name="softmax")(x)

    model = Model(inputs=[x_in], outputs=[x])

    # Reload model from JSON to check serialization/deserialization
    json_string = model.to_json()
    clear_session()
    model = quantized_model_from_json(json_string)

    np.random.seed(42)
    for layer in model.layers:
        all_weights = []
        for i, weights in enumerate(layer.get_weights()):
            input_shape = layer.input.shape
            input_size = np.prod(input_shape[1:]) if input_shape is not None else 1

            if len(layer.get_weights()) == 3 and i > 0:
                input_size = input_size // np.prod(layer.kernel_size)

            shape = weights.shape
            assert input_size > 0, f"input size for {layer.name} {i}"
            all_weights.append(
                10.0 * np.random.normal(0.0, np.sqrt(2 / input_size), shape)
            )

        if all_weights:
            layer.set_weights(all_weights)

    model_save_quantized_weights(model)

    all_weights = []
    for layer in model.layers:
        for weights in layer.get_weights():
            all_weights.append(np.sum(weights))
    all_weights = np.array(all_weights)

    expected_weights = np.array(
        [2.0, -6.75, -0.625, -2.0, -0.25, -56.0, 1.125, -1.625, -1.125]
    )
    assert np.size(all_weights) == np.size(expected_weights)
    assert np.all(all_weights == expected_weights)

    expected_output = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype="float16",
    )

    inputs = 2 * np.random.rand(10, 28, 28, 1)
    actual_output = model.predict(inputs, verbose=0)
    assert_allclose(actual_output, expected_output, rtol=1e-2, atol=1e-3)


def test_sequential_qnetwork():
    inputs = keras.Input(shape=(28, 28, 1), name="input")
    x = QConv2D(
        32,
        (2, 2),
        strides=(2, 2),
        kernel_quantizer=quantized_bits(4, 0, 1),
        bias_quantizer=quantized_bits(4, 0, 1),
        name="conv2d_0_m",
    )(inputs)
    x = QActivation(quantized_relu(4, 0), name="act0_m")(x)
    x = QConv2D(
        64,
        (3, 3),
        strides=(2, 2),
        kernel_quantizer=quantized_bits(4, 0, 1),
        bias_quantizer=quantized_bits(4, 0, 1),
        name="conv2d_1_m",
    )(x)
    x = QActivation(quantized_relu(4, 0), name="act1_m")(x)
    x = QConv2D(
        64,
        (2, 2),
        strides=(2, 2),
        kernel_quantizer=quantized_bits(4, 0, 1),
        bias_quantizer=quantized_bits(4, 0, 1),
        name="conv2d_2_m",
    )(x)
    x = QActivation(quantized_relu(4, 0), name="act2_m")(x)
    x = Flatten()(x)
    x = QDense(
        10,
        kernel_quantizer=quantized_bits(4, 0, 1),
        bias_quantizer=quantized_bits(4, 0, 1),
        name="dense",
    )(x)
    outputs = Activation("softmax", name="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)

    # Check that all model operation were found correctly
    model_ops = extract_model_operations(model)
    for layer in model_ops.keys():
        assert model_ops[layer]["type"][0] != "null"
    return model


@pytest.mark.parametrize("layer_cls", ["QConv1D", "QSeparableConv1D"])
def test_qconv1d(layer_cls):
    np.random.seed(33)

    if layer_cls == "QConv1D":
        x = Input(
            (
                4,
                4,
            )
        )
        y = QConv1D(
            2,
            1,
            kernel_quantizer=quantized_bits(6, 2, 1, alpha=1.0),
            bias_quantizer=quantized_bits(4, 0, 1),
            name="qconv1d",
        )(x)
        model = Model(inputs=x, outputs=y)
    else:
        x = Input(
            (
                4,
                4,
            )
        )
        y = QSeparableConv1D(
            2,
            2,
            depthwise_quantizer=quantized_bits(6, 2, 1, alpha=1.0),
            pointwise_quantizer=quantized_bits(4, 0, 1, alpha=1.0),
            bias_quantizer=quantized_bits(4, 0, 1),
            name="qconv1d",
        )(x)
        model = Model(inputs=x, outputs=y)

    # Extract model operations
    model_ops = extract_model_operations(model)

    # Check the input layer model operation was found correctly
    assert model_ops["qconv1d"]["type"][0] != "null"

    # Assertion about the number of operations for this (Separable)Conv1D layer
    if layer_cls == "QConv1D":
        assert model_ops["qconv1d"]["number_of_operations"] == 32
    else:
        assert model_ops["qconv1d"]["number_of_operations"] == 30

    # Print qstats to make sure it works with Conv1D layer
    print_qstats(model)

    # reload the model to ensure saving/loading works
    # json_string = model.to_json()
    # clear_session()
    # model = quantized_model_from_json(json_string)

    for layer in model.layers:
        all_weights = []
        for i, weights in enumerate(layer.get_weights()):
            input_size = np.prod(layer.input.shape[1:])
            if input_size is None:
                input_size = 10 * 10
            shape = weights.shape
            assert input_size > 0, f"input size for {layer.name} {i}"
            all_weights.append(
                10.0 * np.random.normal(0.0, np.sqrt(2 / input_size), shape)
            )
        if all_weights:
            layer.set_weights(all_weights)
    # Save the model as an keras file using Keras's model.save()
    fd, fname = tempfile.mkstemp(".keras")
    model.save(fname)
    del model  # Delete the existing model

    # Return a compiled model identical to the previous one
    model = load_qmodel(fname)

    # Clean the created keras file after loading the model
    os.close(fd)
    os.remove(fname)

    # apply quantizer to weights
    model_save_quantized_weights(model)

    inputs = np.random.rand(2, 4, 4)
    p = keras.ops.cast(model.predict(inputs), dtype="float16")
    p = keras.ops.convert_to_numpy(p)
    if layer_cls == "QConv1D":
        y = np.array(
            [
                [[-2.441, 3.816], [-3.807, -1.426], [-2.684, -1.317], [-1.659, 0.9834]],
                [[-4.99, 1.139], [-2.559, -1.216], [-2.285, 1.905], [-2.652, -0.467]],
            ], dtype="float16")
    else:
        y = np.array(
            [
                [[-2.275, -3.178], [-0.4358, -3.262], [1.987, 0.3987]],
                [[-0.01251, -0.376], [0.3928, -1.328], [-1.243, -2.43]],
            ], dtype="float16")
    assert_allclose(p, y, rtol=1e-4)


def test_qconv2dtranspose():
    x = Input(
        (
            4,
            4,
            1,
        )
    )
    y = QConv2DTranspose(
        1,
        kernel_size=(3, 3),
        kernel_quantizer=binary(),
        bias_quantizer=binary(),
        name="conv2d_tran",
    )(x)
    model = Model(inputs=x, outputs=y)
    data = np.ones(shape=(1, 4, 4, 1))
    kernel = np.ones(shape=(3, 3, 1, 1))
    bias = np.ones(shape=(1,))
    model.get_layer("conv2d_tran").set_weights([kernel, bias])
    actual_output = model.predict(data)
    expected_output = (
        np.array(
            [
                [2.0, 3.0, 4.0, 4.0, 3.0, 2.0],
                [3.0, 5.0, 7.0, 7.0, 5.0, 3.0],
                [4.0, 7.0, 10.0, 10.0, 7.0, 4.0],
                [4.0, 7.0, 10.0, 10.0, 7.0, 4.0],
                [3.0, 5.0, 7.0, 7.0, 5.0, 3.0],
                [2.0, 3.0, 4.0, 4.0, 3.0, 2.0],
            ], dtype="float16"
        )
        .reshape((1, 6, 6, 1))
    )
    assert_allclose(actual_output, expected_output, rtol=1e-4)



def test_qconv1dtranspose():
    x = Input((4, 1))
    y = QConv1DTranspose(
        1,
        kernel_size=3,
        kernel_quantizer=binary(),
        bias_quantizer=binary(),
        name="conv1d_tran",
    )(x)
    model = Model(inputs=x, outputs=y)
    data = np.ones(shape=(1, 4, 1))
    kernel = np.ones(shape=(3, 1, 1))
    bias = np.ones(shape=(1,))
    model.get_layer("conv1d_tran").set_weights([kernel, bias])
    actual_output = model.predict(data)
    expected_output = np.array([2.0, 3.0, 4.0, 4.0, 3.0, 2.0], dtype="float16").reshape(
        (1, 6, 1)
    )
    assert_allclose(actual_output, expected_output, rtol=1e-4)


@pytest.mark.parametrize(
    "qlayer,layer,input_shape,strides,padding,output_padding",
    [
        (QConv1DTranspose, keras.layers.Conv1DTranspose, (5, 2), 2, "same", 0),
        (QConv1DTranspose, keras.layers.Conv1DTranspose, (5, 2), 3, "valid", 2),
        (
            QConv2DTranspose,
            keras.layers.Conv2DTranspose,
            (5, 4, 2),
            (2, 3),
            "same",
            (0, 2),
        ),
    ],
)
def test_qconv_transpose_output_padding(
    qlayer, layer, input_shape, strides, padding, output_padding
):
    x = Input(input_shape)
    qconv = qlayer(
        3, 3, strides=strides, padding=padding, output_padding=output_padding
    )
    conv = layer(3, 3, strides=strides, padding=padding, output_padding=output_padding)
    qmodel = Model(inputs=x, outputs=qconv(x))
    model = Model(inputs=x, outputs=conv(x))
    conv.set_weights(qconv.get_weights())
    data = np.random.rand(2, *input_shape)
    assert_allclose(qmodel.predict(data), model.predict(data), rtol=1e-6)
    assert qconv.get_config()["output_padding"] == conv.get_config()["output_padding"]


def test_masked_qconv2d_creates_correct_parameters():
    mask = mask = np.ones((5, 5), dtype=keras.backend.floatx())
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(10, 10, 1)))
    model.add(QConv2D(mask=mask, filters=1, kernel_size=(5, 5), use_bias=False))

    # There should be no non-trainable params.
    assert_equal(len(model.non_trainable_weights), 0)

    # Validate number of trainable params. This should be equal to one (5,5)
    # kernel.
    assert_equal(len(model.trainable_weights), 1)
    num_trainable_params = np.prod(model.trainable_weights[0].shape)
    assert_equal(keras.ops.convert_to_numpy(num_trainable_params), 25)


def test_qconv2d_masks_weights():
    # Create an arbitrary mask.
    mask = np.array(
        [
            [1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 1.0],
        ], dtype=keras.backend.floatx()
    )
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(5, 5, 1)))
    model.add(QConv2D(mask=mask, filters=1, kernel_size=(5, 5), use_bias=False))

    # Set the weights to be all ones.
    model.layers[0].set_weights([np.ones((5, 5, 1, 1), dtype=keras.backend.floatx())])

    # Run inference on a all ones input.
    output = model.predict(np.ones((1, 5, 5, 1)))
    # Output should just be summation of number of ones in the mask.
    assert_array_equal(output, np.array([[[[11.0]]]], dtype=keras.backend.floatx()))


def test_masked_qconv2d_load_restore_works():
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(10, 10, 1)))
    model.add(
        QConv2D(
            mask=np.ones((5, 5), dtype=keras.backend.floatx()),
            filters=1,
            kernel_size=(5, 5),
            use_bias=False,
        )
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = os.path.join(temp_dir, "model.keras")
        # Can save the model.
        model.save(model_path)

        # Can load the model.
        custom_objects = {
            "QConv2D": QConv2D,
        }
        loaded_model = keras.models.load_model(
            model_path, custom_objects=custom_objects
        )

        assert_array_equal(
            model.layers[0].weights[0], loaded_model.layers[0].weights[0]
        )


def test_qconv2d_groups_works():
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(10, 10, 10)))
    model.add(
        QConv2D(
            filters=6,
            kernel_size=(1, 1),
            use_bias=True,
            groups=2,
        )
    )
    # Validate number of trainable params.
    assert_equal(len(model.trainable_weights), 2)
    num_trainable_params = np.prod(model.trainable_weights[0].shape) + np.prod(
        model.trainable_weights[1].shape
    )
    expected_trainable_params = 36  # (5*3)*2 + 6
    assert_equal(keras.ops.convert_to_numpy(num_trainable_params), expected_trainable_params)


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize("dilation", [1, 2])
def test_qconv1d_causal_padding(dilation):
    """QConv1D(padding="causal") must match keras.layers.Conv1D."""
    keras.utils.set_random_seed(0)
    x = np.random.default_rng(0).normal(size=(2, 16, 3)).astype("float32")
    qconv = QConv1D(4, 3, padding="causal", dilation_rate=dilation)
    conv = keras.layers.Conv1D(4, 3, padding="causal", dilation_rate=dilation)
    y_q = qconv(x)
    conv(x)
    conv.set_weights(qconv.get_weights())
    assert y_q.shape == (2, 16, 4)
    assert_allclose(
        keras.ops.convert_to_numpy(y_q), keras.ops.convert_to_numpy(conv(x)), rtol=1e-6
    )
    # output at t must not depend on inputs after t
    x2 = x.copy()
    x2[:, 10:] += 1.0
    y2 = keras.ops.convert_to_numpy(qconv(x2))
    assert_allclose(y2[:, :10], keras.ops.convert_to_numpy(y_q)[:, :10], rtol=1e-6)
