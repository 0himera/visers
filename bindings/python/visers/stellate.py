"""Visers Stellate (stellate-v1) factored CPU image embeddings."""
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from . import DecodeMode, ImageSource, _native, _source, _sources


def encode(
    images: ImageSource | Iterable[ImageSource],
    *,
    mode: DecodeMode = "fast",
    jobs: int | None = None,
) -> dict[str, NDArray[np.float32]]:
    """Return contiguous z, z_inv, z_eq, z_style and tokens arrays in input order.

    The shapes are (N, 256), (N, 128), (N, 64), (N, 64) and (N, 16, 64).
    Each spatial token is unit-length. Token order is row-major on the 4×4 grid.
    """
    return _native.encode_stellate(_sources(images), mode, jobs)


def encode_single(image: ImageSource, *, mode: DecodeMode = "fast") -> dict[str, NDArray[np.float32]]:
    """Return every head for one image, with the batch dimension removed."""
    fields = _native.encode_stellate([_source(image, 0)], mode, 1)
    return {name: array[0] for name, array in fields.items()}
