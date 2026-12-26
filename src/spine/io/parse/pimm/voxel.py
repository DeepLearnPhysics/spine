"""Sparse voxel reduction for PIMM. Keep charge accumulation in original row order."""

import numpy as np
from numba import njit

from spine.constants import SHAPE_PREC

# Index by shape + 1 so an unlabelled hit (-1) loses every labelled tie.
PRIORITY = np.array([len(SHAPE_PREC), *(SHAPE_PREC.index(i) for i in range(5))])


@njit(cache=True)
def gather_centres(coords, planes, centres, first):
    """Gather independent x, y, z centres from tick, py, pz bin indices."""
    xyz = np.empty((len(coords), 3), dtype=np.float64)
    for i in range(len(coords)):
        plane = planes[i]
        if not 0 <= plane < len(centres):
            raise ValueError("Invalid pixel plane index")
        for axis in range(3):
            value = coords[i, axis - 1]
            index = int(value) - first
            if int(value) != value or not 0 <= index < centres.shape[1]:
                return None
            xyz[i, axis] = centres[plane, index, axis]
    return xyz


@njit(cache=True)
def group(points, values, semantic, origin, size, capacity):
    """Accumulate in hit order, returning None if the hash table needs growth."""
    # Three biased 21-bit indices give the reference lexicographic order.
    # Reject out-of-range values before packing. No fastmath or float32 sums.
    bias = 1 << 20
    mask = capacity - 1
    slots = np.full(capacity, -1, np.int64)
    keys = np.empty(capacity, np.int64)
    owners = np.empty(capacity, np.int64)
    charge = np.empty(capacity, np.float64)
    n = 0
    for i in range(len(points)):
        key = 0
        for axis in range(3):
            cell = np.floor((points[i, axis] - origin[axis]) / size[axis])
            if not -bias <= cell < bias:
                raise OverflowError("Voxel index exceeds 21 bits")
            key = (key << 21) | (int(cell) + bias)
        # Mix higher bits before selecting the bucket, then compare full IDs.
        h = key ^ (key >> 31)
        h = h * 0x517CC1B727220A95
        pos = (h ^ (h >> 32)) & mask
        while slots[pos] >= 0 and keys[slots[pos]] != key:
            pos = (pos + 1) & mask
        j = slots[pos]
        label = int(semantic[i])
        if not -1 <= label <= 4:
            raise ValueError("Invalid label")
        if j < 0:
            if n >= capacity * 7 // 10:
                return None
            j = n
            slots[pos] = j
            keys[j] = key
            charge[j] = 0.0
            owners[j] = i
            n += 1
        elif PRIORITY[label + 1] < PRIORITY[int(semantic[owners[j]]) + 1]:
            owners[j] = i
        charge[j] += values[i]
    order = np.argsort(keys[:n])
    xyz = np.empty((n, 3), np.int64)
    lower = np.full(3, bias, np.int64)
    upper = np.full(3, -bias, np.int64)
    for i in range(n):
        k = keys[order[i]]
        for axis in range(2, -1, -1):
            v = (k & (2 * bias - 1)) - bias
            lower[axis] = min(lower[axis], v)
            upper[axis] = max(upper[axis], v)
            xyz[i, axis] = v
            k = k >> 21
    for i in range(n):
        for axis in range(3):
            xyz[i, axis] -= lower[axis]
    return xyz, charge[order], owners[order], lower, upper - lower + 1
