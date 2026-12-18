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
"""Tests for Keras backend selection and backend warnings."""

import os
import warnings

import pytest

from qkeras import _backend


@pytest.fixture
def env(monkeypatch, tmp_path):
    # Isolate from the caller's KERAS_BACKEND and ~/.keras/keras.json; the
    # original KERAS_BACKEND is restored by monkeypatch afterwards.
    monkeypatch.delenv("KERAS_BACKEND", raising=False)
    monkeypatch.setenv("KERAS_HOME", str(tmp_path))

    def set_installed(*modules):
        monkeypatch.setattr(_backend, "_is_installed", lambda m: m in modules)

    return set_installed


def _select():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            backend = _backend.select_backend()
        except ImportError:
            backend = None
    return backend, [w.category for w in caught]


def test_no_backend_installed_warns_and_raises(env):
    env()
    backend, cats = _select()
    assert backend is None
    assert "KERAS_BACKEND" not in os.environ
    assert cats == [_backend.NoBackendWarning]


def test_first_installed_backend_is_used(env):
    env("torch")
    backend, cats = _select()
    assert backend == "torch"
    assert cats == []


def test_tensorflow_warns_maintenance_mode(env):
    env("tensorflow", "jax")
    backend, cats = _select()
    assert backend == "tensorflow"
    assert cats == [_backend.TensorFlowMaintenanceWarning]


def test_explicit_backend_is_respected(env, monkeypatch):
    env("tensorflow", "jax")
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    backend, cats = _select()
    assert backend == "jax"
    assert cats == []


def test_keras_json_backend_is_respected(env, tmp_path):
    env("tensorflow", "torch")
    (tmp_path / "keras.json").write_text('{"backend": "torch"}')
    backend, cats = _select()
    assert backend == "torch"
    assert cats == []


def test_keras_json_default_tensorflow_ignored_if_not_installed(env, tmp_path):
    env("jax")
    (tmp_path / "keras.json").write_text('{"backend": "tensorflow"}')
    backend, cats = _select()
    assert backend == "jax"
    assert cats == []


def test_requested_backend_not_installed_warns(env, monkeypatch):
    env("jax")
    monkeypatch.setenv("KERAS_BACKEND", "torch")
    backend, cats = _select()
    assert backend is None
    assert cats == [_backend.NoBackendWarning]
