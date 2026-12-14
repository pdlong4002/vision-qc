import numpy as np

from app.ml.autocrop import crop_box, find_product

rng = np.random.default_rng(0)


def _scene(cx: int, cy: int, r: int = 40, size=(300, 400)) -> np.ndarray:
    img = rng.normal(35, 12, (*size, 3)).clip(0, 255)  # noisy dark background
    yy, xx = np.mgrid[: size[0], : size[1]]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 < r**2] = (220, 180, 120)  # bright product
    return img.astype(np.uint8)


def test_finds_product_anywhere_and_crops_square():
    for cx, cy in [(80, 70), (320, 220), (200, 150), (380, 150)]:  # last one touches the edge
        img = _scene(cx, cy)
        box = find_product(img)
        assert box is not None
        h, w = img.shape[:2]
        x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
        # covers the visible part of the product (it may run off the image edge)
        assert x0 <= cx - 40 and x1 >= min(cx + 40, w) and y0 <= cy - 40 and y1 >= min(cy + 40, h)
        crop = crop_box(img, box)
        assert abs(crop.shape[0] - crop.shape[1]) <= 1  # square
        assert crop.mean() > img.mean()  # product fills a bigger share of the crop


def test_background_only_is_not_found():
    assert find_product(rng.normal(35, 12, (300, 400, 3)).clip(0, 255).astype(np.uint8)) is None
    assert find_product(np.full((300, 400, 3), 128, np.uint8)) is None
