"""Tests for choosing the torch device and for extraction on the Apple GPU."""
import numpy as np
import pytest
import torch

from suite2p.extraction import extract
from suite2p.run_s2p import _assign_torch_device

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")


@needs_mps
@pytest.mark.parametrize("requested", ["cuda", "cuda:0", "mps"])
def test_apple_gpu_is_used_without_cuda(requested):
    assert _assign_torch_device(requested).type == "mps"


def test_cpu_request_is_kept():
    assert _assign_torch_device("cpu").type == "cpu"


def test_cuda_falls_back_to_cpu_without_any_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    if torch.version.cuda is not None:
        pytest.skip("torch was built with CUDA")
    assert _assign_torch_device("cuda").type == "cpu"


def _movie_and_masks():
    rng = np.random.default_rng(0)
    n_frames, Ly, Lx = 250, 64, 80
    movie = rng.integers(-200, 8000, (n_frames, Ly, Lx), dtype=np.int16)
    cell_masks, neuropil_masks = [], []
    for k in range(12):
        ipix = rng.choice(Ly * Lx, 60 + k, replace=False)
        lam = rng.random(len(ipix)).astype(np.float32)
        cell_masks.append((ipix, lam / lam.sum()))
        neuropil_masks.append(rng.choice(Ly * Lx, 400 + k, replace=False))
    return movie, cell_masks, neuropil_masks


@needs_mps
@pytest.mark.parametrize("sparse_works", [True, False])
def test_extract_traces_mps_matches_cpu(monkeypatch, sparse_works):
    if not sparse_works:
        monkeypatch.setattr(extract, "_mps_sparse_works", lambda: False)
    movie, cell_masks, neuropil_masks = _movie_and_masks()
    F, Fneu = extract.extract_traces(movie, cell_masks, neuropil_masks, batch_size=100,
                                     device=torch.device("cpu"))
    F_mps, Fneu_mps = extract.extract_traces(movie, cell_masks, neuropil_masks, batch_size=100,
                                             device=torch.device("mps"))
    np.testing.assert_allclose(F_mps, F, rtol=1e-5)
    np.testing.assert_allclose(Fneu_mps, Fneu, rtol=1e-5)
