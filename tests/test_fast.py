#!/usr/bin/env python3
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

"""Tests for the pure-PyTorch fast decoding path (omnivoice_fast).

Requires a local OmniVoice model directory, set via the
``OMNIVOICE_TEST_MODEL_PATH`` environment variable, and a CUDA device. Tests
are skipped otherwise, since they load the actual pretrained model.
"""

import dataclasses
import os

import numpy as np
import pytest
import torch

from omnivoice.models.omnivoice_fast import _bucket

MODEL_PATH = os.environ.get("OMNIVOICE_TEST_MODEL_PATH")

needs_model = pytest.mark.skipif(
    not MODEL_PATH or not os.path.isdir(MODEL_PATH) or not torch.cuda.is_available(),
    reason="Set OMNIVOICE_TEST_MODEL_PATH to a local OmniVoice model directory "
    "and run on a CUDA device to run these tests.",
)

TEXTS = ["Hello world, this is a short test.", "A second, somewhat longer sentence to batch."]


def test_bucket_rounds_up_with_bounded_waste():
    for n in range(1, 5000):
        b = _bucket(n)
        assert b >= n
        assert b - n < max(16, n / 8)
    assert _bucket(80) == 80 and _bucket(81) == 96


@pytest.fixture(scope="module")
def model():
    from omnivoice import OmniVoice

    return OmniVoice.from_pretrained(MODEL_PATH, device_map="cuda", dtype=torch.float16)


def _single_step_tokens(model, generate_iterative):
    """num_step=1 + position_temperature=0: every target token is the argmax
    of the first forward's CFG log-probs, a deterministic comparison."""
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    cfg = OmniVoiceGenerationConfig(num_step=1, position_temperature=0.0)
    with torch.inference_mode():
        task = model._preprocess_all(text=TEXTS, language="en")
        return generate_iterative(task, cfg)


@needs_model
def test_fast_matches_stock_single_step(model):
    from omnivoice.models.omnivoice_fast import apply_fast

    stock = _single_step_tokens(model, model._generate_iterative)
    apply_fast(model)
    for use_graph in (False, True):
        model._fast_enable_cuda_graph = use_graph
        fast = _single_step_tokens(model, model._generate_iterative)
        for s, f in zip(stock, fast):
            assert s.shape == f.shape
            # fp16 kernel differences flip a few low-confidence argmaxes
            assert (s == f).float().mean().item() > 0.9


@needs_model
def test_fast_generate_and_prewarm(model):
    from omnivoice.models.omnivoice_fast import apply_fast, prewarm

    if not hasattr(model, "_fast_graph_cache"):
        apply_fast(model)
    model._fast_enable_cuda_graph = True
    audios = model.generate(text=TEXTS, language="en", num_step=4)
    assert len(audios) == 2
    for a in audios:
        assert a.ndim == 1 and len(a) > model.sampling_rate // 2
        assert np.isfinite(a).all() and np.sqrt(np.mean(a**2)) > 1e-3

    with torch.inference_mode():
        audio = model.generate(text=TEXTS[0], language="en", num_step=4)[0]
    prompt = model.create_voice_clone_prompt(
        ref_audio=(torch.from_numpy(audio), model.sampling_rate), ref_text=TEXTS[0]
    )
    assert prewarm(model, prompt, "en", max_seconds=3.0) > 0
    n_graphs = len(model._fast_graph_cache)
    model.generate(text="Hello there.", language="en", voice_clone_prompt=prompt, num_step=4)
    assert len(model._fast_graph_cache) == n_graphs  # served by a prewarmed graph
