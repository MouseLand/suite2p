import numpy as np
import pytest
import torch
from suite2p.registration import bidiphase
from suite2p.registration.nonrigid import transform_data


def test_positive_bidiphase_shift_shifts_every_other_line():
    orig = np.array([
        [[1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7]]
    ])
    expected = np.array([
        [[1, 2, 3, 4, 5, 6, 7],
         [1, 2, 1, 2, 3, 4, 5],
         [1, 2, 3, 4, 5, 6, 7],
         [1, 2, 1, 2, 3, 4, 5],
         [1, 2, 3, 4, 5, 6, 7]]
    ])

    shifted = orig.copy()
    bidiphase.shift(shifted, 2)
    assert np.allclose(shifted, expected)


def test_negative_bidiphase_shift_shifts_every_other_line():
    orig = np.array([
        [[1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7],
         [1, 2, 3, 4, 5, 6, 7]]
    ])
    expected = np.array([
        [[1, 2, 3, 4, 5, 6, 7],
         [3, 4, 5, 6, 7, 6, 7],
         [1, 2, 3, 4, 5, 6, 7],
         [3, 4, 5, 6, 7, 6, 7],
         [1, 2, 3, 4, 5, 6, 7]]
    ])

    shifted = orig.copy()
    bidiphase.shift(shifted, -2)
    assert np.allclose(shifted, expected)


def _make_bidi_movie(bidiphase_offset, n_frames=20, Ly=64, Lx=64, seed=0):
    """Smooth reference image, noisy static frames, and the same frames with a
    bidirectional scanning artifact (odd lines shifted left by bidiphase_offset)."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    ref = gaussian_filter(rng.standard_normal((Ly, Lx)), 2)
    ref = (1000 + 2000 * ref / np.abs(ref).max()).astype(np.float32)
    frames = (ref[np.newaxis] + 10 * rng.standard_normal((n_frames, Ly, Lx))).astype(np.int16)
    distorted = bidiphase.shift(frames.copy(), -bidiphase_offset)
    return ref, frames, distorted


@pytest.mark.parametrize("bidiphase_offset", [2, -2])
def test_register_frames_corrects_bidiphase_shift(bidiphase_offset):
    """register_frames with bidiphase should undo a bidirectional scanning offset."""
    from suite2p.registration.register import register_frames

    ref, frames, distorted = _make_bidi_movie(bidiphase_offset)
    b = abs(bidiphase_offset)
    interior = np.s_[:, 1::2, 2 * b : -2 * b]  # odd lines, away from edge columns lost by the shift

    def run(bidi):
        out = np.zeros_like(distorted)
        register_frames(distorted.copy(), ref, f_align_out=out, bidiphase=bidi,
                        nonrigid=False, batch_size=8, device=torch.device("cpu"))
        return out

    corrected = run(bidiphase_offset)
    uncorrected = run(0)

    err_corrected = np.abs(corrected[interior].astype(np.float32) - frames[interior]).mean()
    err_uncorrected = np.abs(uncorrected[interior].astype(np.float32) - frames[interior]).mean()
    assert err_corrected < 1e-3 * np.abs(frames[interior]).mean(), err_corrected
    assert err_corrected < err_uncorrected / 10, (err_corrected, err_uncorrected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_transform_data_mps_cpu_consistency():
    """Test that MPS and CPU code paths in transform_data produce similar results."""
    from suite2p.registration.nonrigid import make_blocks

    np.random.seed(42)
    torch.manual_seed(42)
    Ly, Lx, n_frames = 128, 128, 2
    yblock, xblock, nblocks, *_ = make_blocks(Ly, Lx, (32, 32))
    data_np = np.random.rand(n_frames, Ly, Lx).astype(np.float32) * 100
    ymax1 = torch.randn(nblocks[0] * nblocks[1], n_frames) * 2
    xmax1 = torch.randn(nblocks[0] * nblocks[1], n_frames) * 2

    result_cpu = transform_data(
        torch.from_numpy(data_np), nblocks, xblock, yblock, ymax1.clone(), xmax1.clone()
    )
    result_mps = transform_data(
        torch.from_numpy(data_np).to("mps"), nblocks, xblock, yblock,
        ymax1.clone().to("mps"), xmax1.clone().to("mps")
    )

    cpu_np = result_cpu.numpy().astype(np.float32)
    mps_np = result_mps.cpu().numpy().astype(np.float32)
    correlation = np.corrcoef(cpu_np.flatten(), mps_np.flatten())[0, 1]
    max_diff = np.abs(cpu_np - mps_np).max()

    assert correlation > 0.99, f"Correlation: {correlation}"
    assert max_diff < 2, f"Max diff: {max_diff}"