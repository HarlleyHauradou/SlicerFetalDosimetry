"""
Fused PET/CT picture of the central uterus slice for the report (numpy + scipy only).

  CT     : grey scale, soft-tissue window (level 40 HU, width 400 HU by default)
  PET    : 'hot' colour map blended over the CT; transparent below 5 % of the display maximum,
           maximum = 99.5th percentile of the PET inside the body on this slice
  Lines  : body outline used for Dw (cyan) and uterus outline (green)
  Framing: cropped to the body with a margin and padded to a square, so the patient is centred
"""
import numpy as np

CT_WINDOW = (40.0, 400.0)          # level, width (HU)
BODY_COLOR = (0, 200, 255)
TARGET_COLOR = (0, 230, 110)       # green: distinct from the hot PET scale


def window_gray(hu, level=CT_WINDOW[0], width=CT_WINDOW[1]):
    lo, hi = level - width / 2.0, level + width / 2.0
    return np.clip((np.asarray(hu, float) - lo) / (hi - lo), 0.0, 1.0)


def hot(x):
    """'hot' colour map: black -> red -> yellow -> white, x in [0, 1] -> (..., 3) in [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return np.stack([np.clip(3 * x, 0, 1), np.clip(3 * x - 1, 0, 1), np.clip(3 * x - 2, 0, 1)], -1)


def outline(mask, thickness=1):
    from scipy import ndimage
    mask = np.asarray(mask, bool)
    return mask & ~ndimage.binary_erosion(mask, iterations=thickness)


def square_crop_box(mask, margin=0.08):
    """(r0, r1, c0, c1) of a square around the mask, with a relative margin, centred on it."""
    rows, cols = np.where(mask)
    if rows.size == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = int(max(r1 - r0, c1 - c0) * (1 + 2 * margin))
    rc, cc = (r0 + r1) / 2.0, (c0 + c1) / 2.0
    return (int(round(rc - side / 2)), int(round(rc - side / 2)) + side,
            int(round(cc - side / 2)), int(round(cc - side / 2)) + side)


def crop_pad(img, box, fill):
    """Crop img (rows, cols[, ch]) to box, padding with `fill` where the box leaves the image."""
    r0, r1, c0, c1 = box
    shape = (r1 - r0, c1 - c0) + img.shape[2:]
    out = np.empty(shape, img.dtype)
    out[...] = fill
    sr0, sr1, sc0, sc1 = max(r0, 0), min(r1, img.shape[0]), max(c0, 0), min(c1, img.shape[1])
    out[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = img[sr0:sr1, sc0:sc1]
    return out


def fused_slice_rgb(hu, body, target, pet=None, pet_alpha=0.6, upscale=2):
    """uint8 RGB image (rows, cols, 3). `pet` is the PET already resampled on the CT slice grid.

    PET opacity ramps from 0 at 25 % to `pet_alpha` at 75 % of the display maximum, so the
    background soft-tissue uptake stays faint and the CT anatomy remains visible.
    """
    rgb = np.repeat(window_gray(hu)[..., None], 3, axis=2)
    if pet is not None:
        pet = np.asarray(pet, float)
        inside = pet[body] if body.any() else pet.ravel()
        vmax = float(np.percentile(inside, 99.5)) if inside.size else 0.0
        if vmax > 0:
            x = np.clip(pet / vmax, 0, 1)
            alpha = (pet_alpha * np.clip((x - 0.25) / 0.5, 0, 1))[..., None]
            rgb = rgb * (1 - alpha) + hot(x) * alpha
    rgb = (rgb * 255).astype(np.uint8)
    rgb[outline(body)] = BODY_COLOR
    rgb[outline(target, 2)] = TARGET_COLOR
    rgb = crop_pad(rgb, square_crop_box(body), fill=0)
    if upscale > 1:
        rgb = rgb.repeat(upscale, axis=0).repeat(upscale, axis=1)
    return rgb
