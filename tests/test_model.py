import torch

from training.model import UNet3D, get_fdi_label_map


def test_unet_forward():
    model = UNet3D(in_channels=1, num_classes=44)
    x = torch.randn(1, 1, 32, 32, 32)
    out = model(x)
    assert out.shape == (1, 44, 32, 32, 32)


def test_fdi_label_map():
    label_map = get_fdi_label_map()
    assert len(label_map) == 43
    assert label_map[1] == 1
    assert label_map[43] == 48
