from unittest import mock

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")
pytest.importorskip("qtpy")

from suite2p.gui import masks


def make_parent(iscell):
    """minimal stand-in for the main window with two partially overlapping ROIs"""
    dy, dx = np.mgrid[-5:6, -5:6].reshape(2, -1)
    lam = np.exp(-(dy**2 + dx**2) / 12).astype("float32")
    parent = mock.MagicMock()
    parent.stat = [{
        "ypix": dy + 20, "xpix": dx + x, "lam": lam * scale, "med": [20, x]
    } for x, scale in [(20, 30), (25, 50)]]
    parent.iscell = np.array(iscell)
    parent.Ly, parent.Lx = 40, 50
    parent.rois = {}
    parent.colors = {"cols": np.zeros((1, 2, 3), "uint8")}
    parent.checkBoxN.isChecked.return_value = False
    parent.ichosen = 0
    # text labels need a running Qt application
    with mock.patch.object(masks, "pg"), mock.patch.object(masks, "QtGui"):
        masks.init_masks(parent)
    return parent


@pytest.mark.parametrize("iscell", [True, False])
def test_flip_roi_keeps_lam_weighting(iscell):
    parent = make_parent([iscell, True])
    parent.iscell[0] = not iscell
    masks.flip_roi(parent)

    # flipping an ROI should look the same as drawing it there from the start
    expected = make_parent([not iscell, True])
    drawn = parent.rois["Sroi"]
    np.testing.assert_array_equal(drawn, expected.rois["Sroi"])
    np.testing.assert_allclose(parent.rois["LamNorm"][drawn],
                               expected.rois["LamNorm"][drawn], rtol=1e-5)
