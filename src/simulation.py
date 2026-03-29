"""Monte Carlo proton transport simulation engine."""

import math
from collections import deque

import numpy as np

from geometry import compute_distance_to_interface, get_voxel_index
from physics import (
    csda_energy_loss,
    energy_straggling,
    mcs_deflection_angle,
    rotate_direction,
    sample_nuclear_interaction,
)

# ---------------------------------------------------------------------------
# Default geometry
# ---------------------------------------------------------------------------
N_VOXELS = np.array([100, 100, 400])
VOXEL_SIZE = np.array([0.1, 0.1, 0.1])   # [cm] — 1 mm³ voxels
OFFSET = np.array([-5.0, -5.0, 0.0])      # [cm]

E_MIN = 1.0    # Minimum energy threshold [MeV]


def build_geometry(n_voxels=N_VOXELS, voxel_size=VOXEL_SIZE, offset=OFFSET,
                   density=1.0, material=1):
    """Build a homogeneous phantom.

    Returns:
        density_map, material_map, voxel_size, offset
    """
    density_map = np.full(n_voxels, density)
    material_map = np.full(n_voxels, material, dtype=int)
    return density_map, material_map, voxel_size, offset


def build_heterogeneous_geometry(n_voxels=N_VOXELS, voxel_size=VOXEL_SIZE, offset=OFFSET,
                                  split="none", bone_density=1.46):
    """Build a heterogeneous phantom with water and bone.

    Args:
        split: "left" (bone on left half), "right" (bone on right half), or "none" (homogeneous)
        bone_density: density of bone [g/cm³]

    Returns:
        density_map, material_map, voxel_size, offset
    """
    density_map = np.ones(n_voxels)
    material_map = np.ones(n_voxels, dtype=int)

    mid = n_voxels[0] // 2
    if split == "left":
        density_map[:mid, :, :] = bone_density
        material_map[:mid, :, :] = 2
    elif split == "right":
        density_map[mid:, :, :] = bone_density
        material_map[mid:, :, :] = 2

    return density_map, material_map, voxel_size, offset


def simulate(
    n_particles,
    beam_energy,
    stopping_power_tables,
    density_map,
    material_map,
    voxel_size,
    offset,
    spot_size=None,
    energy_spread=0.0,
    use_straggling=True,
    use_mcs=True,
    use_nuclear=False,
    beam_direction=None,
):
    """Run Monte Carlo proton transport simulation.

    Args:
        n_particles:           number of primary protons
        beam_energy:           nominal beam energy [MeV]
        stopping_power_tables: dict {material_id: (energies, SP_values)}
        density_map:           3D density array [g/cm³]
        material_map:          3D material index array
        voxel_size:            voxel dimensions [cm]
        offset:                geometry offset [cm]
        spot_size:             (sigma_x, sigma_y) beam spot [cm], or None for pencil beam
        energy_spread:         energy spread std [MeV]
        use_straggling:        enable energy straggling
        use_mcs:               enable multiple Coulomb scattering
        use_nuclear:           enable nuclear interactions
        beam_direction:        initial direction vector, default [0, 0, 1]

    Returns:
        dose_map: 3D dose array [Gy] (normalized per particle)
    """
    if beam_direction is None:
        beam_direction = np.array([0.0, 0.0, 1.0])

    n_voxels = np.array(density_map.shape)
    dose_map = np.zeros(n_voxels)

    particle_queue = deque()

    for _ in range(n_particles):
        # Sample initial conditions
        if spot_size is not None:
            x0 = np.random.normal(0, spot_size[0])
            y0 = np.random.normal(0, spot_size[1])
        else:
            x0, y0 = 0.0, 0.0

        E0 = beam_energy + np.random.normal(0, energy_spread) if energy_spread > 0 else beam_energy
        particle_queue.append((np.array([x0, y0, 0.0]), beam_direction.copy(), E0))

    while particle_queue:
        position, direction, energy = particle_queue.popleft()

        while energy > E_MIN:
            # Current voxel
            idx = get_voxel_index(position, voxel_size, offset)
            if np.any(idx < 0) or np.any(idx >= n_voxels):
                break

            rho = density_map[idx[0], idx[1], idx[2]]
            mat = material_map[idx[0], idx[1], idx[2]]
            sp_table = stopping_power_tables[mat]

            # Step length = distance to next voxel boundary
            step = compute_distance_to_interface(position, direction, voxel_size, offset)

            # Nuclear interaction — sample free path
            if use_nuclear:
                # Mean free path ~40 cm in water; sample exponentially
                mfp = 40.0
                nuclear_step = np.random.exponential(mfp)
                if nuclear_step < step:
                    step = nuclear_step
                    secondaries = sample_nuclear_interaction(energy)
                    for sec_energy, sec_dir in secondaries:
                        particle_queue.append((position.copy(), sec_dir, sec_energy))

            # Energy loss (CSDA)
            dE = csda_energy_loss(energy, sp_table, rho, step)

            # Energy straggling
            if use_straggling:
                dE += energy_straggling(energy, step, rho)

            dE = max(dE, 0)

            # Deposit dose [MeV/g → Gy: 1 MeV/g = 1.602e-10 Gy]
            voxel_mass = rho * (voxel_size[0] * voxel_size[1] * voxel_size[2])  # [g]
            dose_map[idx[0], idx[1], idx[2]] += min(dE, energy) * 1.602e-10 / voxel_mass

            energy -= dE
            if energy <= E_MIN:
                break

            # Update position
            position = position + step * direction

            # MCS deflection
            if use_mcs:
                theta = mcs_deflection_angle(energy, step, rho)
                direction = rotate_direction(direction, math.cos(theta))

    return dose_map / n_particles
