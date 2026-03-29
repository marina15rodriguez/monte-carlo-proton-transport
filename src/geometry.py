"""Voxel geometry utilities for particle transport."""

from math import floor, isnan

import numpy as np


def get_voxel_index(position, voxel_size, offset):
    """Return the voxel index (i, j, k) for a given position.

    Args:
        position:   3D position vector [cm]
        voxel_size: voxel dimensions [cm]
        offset:     origin offset of the geometry [cm]

    Returns:
        Integer index array [i, j, k]
    """
    index = np.array([0, 0, 0])
    index[0] = floor((position[0] - offset[0]) / voxel_size[0])
    index[1] = floor((position[1] - offset[1]) / voxel_size[1])
    index[2] = floor((position[2] - offset[2]) / voxel_size[2])
    return index


def compute_distance_to_interface(position, direction, voxel_size, offset):
    """Compute the distance to the nearest voxel boundary along a direction.

    Args:
        position:   current 3D position [cm]
        direction:  unit direction vector
        voxel_size: voxel dimensions [cm]
        offset:     origin offset of the geometry [cm]

    Returns:
        Scalar distance to the nearest interface [cm]
    """
    pos = position - offset
    distance_to_interface = np.array([0.0, 0.0, 0.0])

    for i in range(3):
        with np.errstate(divide="ignore", invalid="ignore"):
            d = ((floor(pos[i] / voxel_size[i]) + np.sign(direction[i])) * voxel_size[i] - pos[i]) / direction[i]
        distance_to_interface[i] = np.inf if isnan(d) else abs(d)

    return min(distance_to_interface) + 1e-4
