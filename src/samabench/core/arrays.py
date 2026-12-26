"""The array types components exchange, and a checked conversion to them.

A matrix holds one candidate per row. Arrays passed between components are read-only.
"""

from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from samabench.errors import ContractError, IssueCode

FloatMatrix = NDArray[np.float64]
FloatVector = NDArray[np.float64]
IntVector = NDArray[np.int64]
BoolVector = NDArray[np.bool_]

_Array = TypeVar("_Array", bound=NDArray[Any])


def read_only(array: _Array) -> _Array:
    """Make an array read-only.

    Args:
        array: The array to protect. It is changed itself, not copied.

    Returns:
        The same array.
    """
    array.flags.writeable = False
    return array


def float_matrix(
    value: object, name: str, *, rows: int | None = None, columns: int | None = None
) -> FloatMatrix:
    """Copy a value into a read-only matrix, or refuse it.

    Infinite values and NaN are kept.

    Args:
        value: What a component returned, for example a list of lists.
        name: What the value is, for the error message.
        rows: The number of rows it must have, or ``None`` for any number.
        columns: The number of columns it must have, or ``None`` for any number.

    Raises:
        ContractError: If the rows differ in length, a value is not a number, or the
            shape is wrong.
    """
    return read_only(_numbers(value, name, (rows, columns), "iuf").astype(np.float64))


def float_vector(value: object, name: str, *, size: int | None = None) -> FloatVector:
    """Copy a value into a read-only vector, or refuse it.

    Infinite values and NaN are kept.

    Args:
        value: What a component returned, for example a list of numbers.
        name: What the value is, for the error message.
        size: The number of values it must have, or ``None`` for any number.

    Raises:
        ContractError: If a value is not a number or the shape is wrong.
    """
    return read_only(_numbers(value, name, (size,), "iuf").astype(np.float64))


def int_vector(value: object, name: str, *, size: int | None = None) -> IntVector:
    """Copy whole numbers into a read-only vector, or refuse them.

    Args:
        value: What a component returned, for example a list of row numbers.
        name: What the value is, for the error message.
        size: The number of values it must have, or ``None`` for any number.

    Raises:
        ContractError: If a value is not a whole number or the shape is wrong. A float
            such as 2.0 does not count as a whole number.
    """
    return read_only(_numbers(value, name, (size,), "iu").astype(np.int64))


def _numbers(
    value: object, name: str, shape: tuple[int | None, ...], kinds: str
) -> NDArray[Any]:
    """Read a value as an array of numbers, or refuse it.

    Args:
        value: What a component returned.
        name: What the value is, for the error message.
        shape: The size of each dimension, or ``None`` where any size is allowed.
        kinds: The kinds of numbers allowed, as NumPy's one-letter codes: ``i`` for
            signed, ``u`` for unsigned and ``f`` for float.

    Returns:
        The array. It can share its memory with ``value``.
    """
    try:
        array = np.asarray(value)
    except Exception as exc:
        raise _contract_error(f"{name} cannot be read as an array: {exc}") from exc
    if array.dtype.kind not in kinds:
        wanted = "numbers" if "f" in kinds else "whole numbers"
        raise _contract_error(f"{name} must hold {wanted} only, not {array.dtype}")
    if array.ndim != len(shape) or any(
        expected not in (None, actual)
        for expected, actual in zip(shape, array.shape, strict=True)
    ):
        wanted = ", ".join("any" if size is None else str(size) for size in shape)
        raise _contract_error(f"{name} has shape {array.shape}, expected ({wanted})")
    return array


def _contract_error(message: str) -> ContractError:
    """Build the error for a value that is not a valid array.

    Args:
        message: What is wrong with the value.
    """
    return ContractError(IssueCode.INTERNAL_CONTRACT_ERROR, message)
