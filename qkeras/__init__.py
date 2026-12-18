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
"""Exports qkeras modules to quantizer package."""

# Select the Keras backend before keras is imported anywhere below: no
# framework is a hard dependency, and TensorFlow (maintenance mode) warns.
from ._backend import (
    NoBackendWarning,
    TensorFlowMaintenanceWarning,
    installed_backends,
    select_backend,
)

select_backend()

# We use wildcard import for convenience at this moment, which will be later
# refactored and removed.

# The wildcard imports above re-export `keras.utils` under the name `utils`,
# which shadows the qkeras.utils submodule (so `import qkeras.utils as u` and
# `from qkeras import utils` returned keras.utils). Rebind it explicitly.
import importlib as _importlib  # noqa: E402  pylint: disable=wrong-import-position

from .b2t import *  # pylint: disable=wildcard-import
from .estimate import *  # pylint: disable=wildcard-import
from .pruning import (  # noqa: F401
    ConstantSparsity,
    MagnitudePruner,
    PolynomialDecay,
    UpdatePruningStep,
    prune_low_magnitude,
    strip_pruning,
)
from .qconv2d_batchnorm import QConv2DBatchnorm
from .qconvolutional import *  # pylint: disable=wildcard-import
from .qdense_batchnorm import QDenseBatchnorm
from .qdepthwise_conv2d_transpose import QDepthwiseConv2DTranspose
from .qdepthwiseconv2d_batchnorm import QDepthwiseConv2DBatchnorm
from .qlayers import *  # pylint: disable=wildcard-import
from .qmac import *  # pylint: disable=wildcard-import
from .qnormalization import *  # pylint: disable=wildcard-import
from .qoctave import *  # pylint: disable=wildcard-import
from .qpooling import *  # pylint: disable=wildcard-import
from .qrecurrent import *  # pylint: disable=wildcard-import
from .qseparable_conv2d_transpose import QSeparableConv2DTranspose

# from .qtools.run_qtools import QTools
# from .qtools.settings import cfg
from .quantizers import *  # pylint: disable=wildcard-import
from .range_analysis import (
    RangeAnalysisCallback,
    analyze_ranges,
    optimize_bitwidths,
    random_calibration_data,
)
from .registry import *  # pylint: disable=wildcard-import
from .safe_eval import *  # pylint: disable=wildcard-import

utils = _importlib.import_module(".utils", __name__)

__version__ = "1.2.1"
