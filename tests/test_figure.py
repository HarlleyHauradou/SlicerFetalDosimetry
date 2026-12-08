"""Report figure: windowing, PET blending, centring and cropping."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "FetalDosimetry"))

from FetalDosimetryLib import figure, ssde  # noqa: E402


def slice_with_offset_body():
    hu = np.full((200, 200), -1000.0)
    y, x = np.mgrid[:200, :200]
    body = ((x - 120) / 50.0) ** 2 + ((y - 70) / 35.0) ** 2 <= 1
    hu[body] = 40.0
    hu[150:153, 20:180] = 300.0                          # table
    target = ((x - 120) / 12.0) ** 2 + ((y - 70) / 10.0) ** 2 <= 1
    return hu, body, target


def test_soft_tissue_window():
    g = figure.window_gray(np.array([-160.0, 40.0, 240.0]))
    assert np.allclose(g, [0.0, 0.5, 1.0])


def test_crop_is_square_and_centred_on_body():
    hu, _, target = slice_with_offset_body()
    body = ssde.body_mask(hu)
    rgb = figure.fused_slice_rgb(hu, body, target, upscale=1)
    assert rgb.shape[0] == rgb.shape[1]
    assert rgb.shape[0] < 130                            # cropped, table left out
    rows, cols = np.where((rgb == figure.BODY_COLOR).all(-1))
    centre = rgb.shape[0] / 2
    assert abs(rows.mean() - centre) < 3 and abs(cols.mean() - centre) < 3


def test_pet_is_blended_only_where_uptake():
    hu, body, target = slice_with_offset_body()
    pet = np.zeros_like(hu)
    pet[target] = 1000.0
    plain = figure.fused_slice_rgb(hu, body, target, None, upscale=1)
    fused = figure.fused_slice_rgb(hu, body, target, pet, upscale=1)
    changed = (plain != fused).any(-1)
    assert changed.any()
    box = figure.square_crop_box(body)
    t = figure.crop_pad(target, box, False)
    assert not changed[~t].any()                         # background untouched
