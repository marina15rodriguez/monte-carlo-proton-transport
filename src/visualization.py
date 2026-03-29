"""Visualization utilities for Monte Carlo dose distributions."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_dose_slices(dose_map, voxel_size, output_path):
    """Plot XY, YZ, XZ cross-sections and the central depth-dose curve.

    Args:
        dose_map:    3D dose array
        voxel_size:  voxel dimensions [cm]
        output_path: path to save the figure
    """
    nx, ny, nz = dose_map.shape
    cx, cy = nx // 2, ny // 2

    depth = np.arange(nz) * voxel_size[2] * 10  # [mm]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    im0 = axes[0, 0].imshow(dose_map[:, :, nz // 2], cmap="jet", aspect="equal")
    axes[0, 0].set_title("XY plane (mid-depth)")
    axes[0, 0].set_xlabel("X voxel")
    axes[0, 0].set_ylabel("Y voxel")
    plt.colorbar(im0, ax=axes[0, 0], label="Dose [Gy]")

    im1 = axes[0, 1].imshow(dose_map[cx, :, :].T, cmap="jet", aspect="auto")
    axes[0, 1].set_title("YZ plane (beam centre)")
    axes[0, 1].set_xlabel("Y voxel")
    axes[0, 1].set_ylabel("Z voxel")
    plt.colorbar(im1, ax=axes[0, 1], label="Dose [Gy]")

    im2 = axes[1, 0].imshow(dose_map[:, cy, :].T, cmap="jet", aspect="auto")
    axes[1, 0].set_title("XZ plane (beam centre)")
    axes[1, 0].set_xlabel("X voxel")
    axes[1, 0].set_ylabel("Z voxel")
    plt.colorbar(im2, ax=axes[1, 0], label="Dose [Gy]")

    depth_dose = dose_map[cx, cy, :]
    axes[1, 1].plot(depth, depth_dose)
    axes[1, 1].set_title("Depth-dose profile (Bragg curve)")
    axes[1, 1].set_xlabel("Depth [mm]")
    axes[1, 1].set_ylabel("Dose [Gy]")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Dose slices saved to {output_path}")


def plot_depth_dose_comparison(dose_python, dose_mcsquare, voxel_size, output_path):
    """Compare depth-dose profiles from Python simulation vs MCsquare reference.

    Args:
        dose_python:   3D dose array from this simulation
        dose_mcsquare: 3D dose array from MCsquare
        voxel_size:    voxel dimensions [cm]
        output_path:   path to save the figure
    """
    nx, ny = dose_python.shape[0] // 2, dose_python.shape[1] // 2
    nz = dose_python.shape[2]
    depth = np.arange(nz) * voxel_size[2] * 10  # [mm]

    dd_python = dose_python[nx, ny, :]
    dd_mcsquare = dose_mcsquare[nx, ny, :]

    plt.figure(figsize=(10, 6))
    plt.plot(depth, dd_python / dd_python.max(), label="Python MC", linewidth=2)
    plt.plot(depth, dd_mcsquare / dd_mcsquare.max(), label="MCsquare", linestyle="--", linewidth=2)
    plt.xlabel("Depth [mm]")
    plt.ylabel("Normalized dose")
    plt.title("Depth-dose profile: Python MC vs MCsquare")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to {output_path}")
