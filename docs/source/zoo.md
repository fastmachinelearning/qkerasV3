# Model zoo

`qkeras.zoo` contains quantized reference architectures for mobile and edge
devices. They are built so that the LiteRT export is provably bit-exact (see
{doc}`export`): the input is quantized, branches are re-quantized before
residual adds, weight scales are powers of two, and averages use a power-of-two
divisor or a QKeras `average_quantizer`.

| name | task | input | reference |
|---|---|---|---|
| `vww_mobilenet_v1` | person detection | 96×96×3 | MLPerf Tiny VWW |
| `kws_ds_cnn` | keyword spotting | 49×10×1 MFCC | MLPerf Tiny KWS |
| `ic_resnet8` | image classification | 32×32×3 | MLPerf Tiny IC |
| `ad_autoencoder` | acoustic anomaly detection | 640 | MLPerf Tiny AD |
| `mobilenet_v2` | vision backbone (α=0.35) | 128×128×3 | MobileNetV2 |
| `har_cnn1d` | human activity recognition (IMU) | 128×9 | UCI-HAR |
| `digits_cnn` | digits | 28×28×1 | MNIST |

```python
from qkeras import zoo

zoo.list_models()
model = zoo.get("kws_ds_cnn", w_bits=4, a_bits=4, a_int=2)
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
```

Builder arguments (`classes`, `input_shape`, `alpha`, ...) and the bit-width
fields of `qkeras.zoo.QCfg` (`w_bits`, `a_bits`, `a_int`, `in_bits`, `in_int`,
`b_bits`, `b_int`, `w_alpha`) can be passed as keywords. Weights are randomly
initialised; no pretrained checkpoints are shipped yet.
