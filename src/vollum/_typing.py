"""Shared type aliases and small array helpers."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

type FloatArray = npt.NDArray[np.float64]
"""A NumPy array of ``float64``. Every numerical function in Vollum returns one."""

type BoolArray = npt.NDArray[np.bool_]
type IntArray = npt.NDArray[np.int_]

type ArrayLike = npt.ArrayLike
"""Anything :func:`numpy.asarray` accepts: a float, a list or an array."""

type OptionKind = str | npt.ArrayLike
"""``"call"`` or ``"put"``, or an array of those strings, or of ``+1`` (call) and ``-1`` (put)."""


def read_only[T: np.generic](arr: npt.NDArray[T]) -> npt.NDArray[T]:
    """A read-only view of ``arr``, for the arrays held by Vollum's frozen results."""
    view = arr.view()
    view.setflags(write=False)
    return view


def as_float_array(value: ArrayLike) -> FloatArray:
    """Return ``value`` as a ``float64`` array without copying when it already is one."""
    return np.asarray(value, dtype=np.float64)


def option_sign(kind: OptionKind) -> FloatArray:
    """Map an option kind to ``+1.0`` for calls and ``-1.0`` for puts.

    Accepts ``"call"``, ``"put"``, ``"c"`` and ``"p"`` in any case, arrays of those
    strings, or arrays of ``+1`` and ``-1``.

    Raises:
        ValueError: if any entry is neither a call nor a put.
    """
    arr = np.asarray(kind)
    if arr.dtype.kind in {"U", "S", "O"}:
        lowered = np.char.lower(np.char.strip(arr.astype(str)))
        is_call = np.isin(lowered, ("call", "c"))
        is_put = np.isin(lowered, ("put", "p"))
        if not np.all(is_call | is_put):
            bad = np.unique(arr[~(is_call | is_put)])[:3]
            raise ValueError(
                f"kind must be 'call' or 'put'; got {', '.join(map(repr, bad.tolist()))}."
            )
        return np.where(is_call, 1.0, -1.0)
    if arr.dtype.kind == "b":
        raise ValueError("kind must be 'call', 'put', +1 or -1, not a boolean.")
    numeric = np.asarray(arr, dtype=np.float64)
    if not np.all((numeric == 1.0) | (numeric == -1.0)):
        raise ValueError("A numeric kind must be +1 (call) or -1 (put).")
    return numeric
