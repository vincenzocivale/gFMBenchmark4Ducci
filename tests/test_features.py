import torch

from kmerbench.features import window_centres


def test_window_centres():
    # w16 step 8, length 41: windows start 0, 8, 16, 24, the last ends at the sequence end
    nsl = torch.tensor([4, 2])
    c = window_centres(nsl, torch.tensor([41, 20]), 16, 8, 5)
    assert c[0].tolist() == [8.0, 16.0, 24.0, 32.5, 0.0]
    assert c[1].tolist() == [8.0, 14.0, 0.0, 0.0, 0.0]
