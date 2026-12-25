"""Pixel projection and sparse voxel reduction for PIMM. Keep charge accumulation in original row order."""

import numpy as np
from numba import njit

from spine.constants import SHAPE_PREC

# Index by shape + 1 so an unlabelled hit (-1) loses every labelled tie.
PRIORITY = np.array([len(SHAPE_PREC), *(SHAPE_PREC.index(i) for i in range(5))])


@njit(cache=True)
def project(coords, planes, geom):
    """Map pixel and tick bin centres to positions in mm in one pass."""
    result = np.empty((len(coords), 3), np.float64)
    for i in range(len(coords)):
        p = int(planes[i])
        if not 0 <= p < len(geom):
            raise ValueError("Invalid plane index")
        y, z, t = coords[i]
        result[i, 0] = geom[p, 0] - geom[p, 1] * (t - geom[p, 2] + 0.5) * geom[p, 3]
        result[i, 1] = geom[p, 4] + (y + 0.5) * geom[p, 6]
        result[i, 2] = geom[p, 5] + (z + 0.5) * geom[p, 6]
    return result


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
