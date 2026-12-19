# Copyright 2026 QKerasV3 authors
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
"""Keras backend selection for QKerasV3.

QKerasV3 does not depend on a specific deep-learning framework. The user
installs one of TensorFlow, JAX or PyTorch. This module runs before Keras is
imported and picks the backend:

1. ``KERAS_BACKEND`` if it is set,
2. otherwise the ``backend`` entry of ``$KERAS_HOME/keras.json`` (Keras' own
   config file), if that framework is installed (Keras writes this file with
   ``"tensorflow"`` by default, so an uninstalled entry is ignored),
3. otherwise the first installed framework of TensorFlow, JAX and PyTorch.

If no framework is installed (or the requested one is missing), a
:class:`NoBackendWarning` is issued and ``import qkeras`` raises an
:class:`ImportError` that says what to install. Keras 3 cannot be imported
without one of these frameworks (even its ``numpy`` backend imports JAX), so
there is nothing to fall back to.

When TensorFlow is the active backend, a :class:`TensorFlowMaintenanceWarning`
is issued, since TensorFlow is in maintenance mode since release 2.22.

This module must not import keras.
"""

import importlib.util
import json
import os
import warnings

# Keras backend name -> importable module providing it.
_BACKEND_MODULES = {
    "tensorflow": "tensorflow",
    "jax": "jax",
    "torch": "torch",
}
_INSTALL_HINT = (
    "Install one of them, e.g. `pip install qkeras-v3[jax]`, "
    "`pip install qkeras-v3[torch]` or `pip install qkeras-v3[tensorflow]`."
)


class NoBackendWarning(UserWarning):
    """No deep-learning framework (TensorFlow, JAX, PyTorch) is installed."""


class TensorFlowMaintenanceWarning(UserWarning):
    """TensorFlow is used as Keras backend, but is in maintenance mode."""


def _is_installed(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _backend_from_keras_config():
    keras_home = os.environ.get(
        "KERAS_HOME", os.path.join(os.path.expanduser("~"), ".keras")
    )
    config_path = os.path.join(keras_home, "keras.json")
    try:
        with open(config_path, encoding="utf-8") as f:
            backend = json.load(f).get("backend")
    except (OSError, ValueError, AttributeError):
        return None
    return backend if isinstance(backend, str) else None


def installed_backends():
    """Returns the Keras backends whose framework is installed."""
    return [name for name, mod in _BACKEND_MODULES.items() if _is_installed(mod)]


def _no_backend(message):
    warnings.warn(message, NoBackendWarning, stacklevel=4)
    raise ImportError(message)


def select_backend():
    """Sets ``KERAS_BACKEND`` and issues backend warnings.

    Must be called before keras is imported. Returns the selected backend.

    Raises:
        ImportError: if the framework of the selected backend is not installed.
    """
    available = installed_backends()
    requested = os.environ.get("KERAS_BACKEND")
    if not requested:
        configured = _backend_from_keras_config()
        if configured in available:
            requested = configured

    if requested:
        backend = requested.lower()
        module = _BACKEND_MODULES.get(backend)
        if module is not None and not _is_installed(module):
            _no_backend(
                f"Keras backend '{backend}' was requested (KERAS_BACKEND), but "
                f"'{module}' is not installed. Installed backends: "
                f"{', '.join(available) or 'none'}. " + _INSTALL_HINT
            )
    elif available:
        backend = available[0]
    else:
        _no_backend(
            "No Keras backend is installed: QKerasV3 needs TensorFlow, JAX or "
            "PyTorch, and none of them is installed (QKerasV3 does not install "
            "one itself). " + _INSTALL_HINT
        )

    os.environ["KERAS_BACKEND"] = backend

    if backend == "tensorflow":
        warnings.warn(
            "QKerasV3 is running on the TensorFlow backend. TensorFlow is in "
            "maintenance mode since release 2.22 (only critical bug fixes and "
            "dependency updates, no new features). Consider switching to JAX "
            "or PyTorch: set KERAS_BACKEND=jax or KERAS_BACKEND=torch before "
            "importing qkeras. To silence this warning use "
            "warnings.filterwarnings('ignore', "
            "category=qkeras.TensorFlowMaintenanceWarning).",
            TensorFlowMaintenanceWarning,
            stacklevel=3,
        )

    return backend
