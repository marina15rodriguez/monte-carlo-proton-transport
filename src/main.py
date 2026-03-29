"""Main script: Monte Carlo proton transport simulation pipeline."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulation import build_geometry, build_heterogeneous_geometry, simulate
from visualization import plot_depth_dose_comparison, plot_dose_slices

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Load stopping power tables
# Material 1 = water, Material 2 = bone
# ---------------------------------------------------------------------------
print("Loading stopping power tables...")
sp_water = np.loadtxt(DATA_DIR / "stopping_power_water.txt")
sp_bone  = np.loadtxt(DATA_DIR / "stopping_power_bone.txt")

stopping_power_tables = {
    1: (sp_water[:, 0], sp_water[:, 1]),
    2: (sp_bone[:, 0],  sp_bone[:, 1]),
}

# ---------------------------------------------------------------------------
# 1. Basic CSDA (pencil beam, no straggling, no MCS)
# ---------------------------------------------------------------------------
print("\n=== 1. CSDA only ===")
density_map, material_map, voxel_size, offset = build_geometry()
dose = simulate(
    n_particles=1000,
    beam_energy=200.0,
    stopping_power_tables=stopping_power_tables,
    density_map=density_map,
    material_map=material_map,
    voxel_size=voxel_size,
    offset=offset,
    use_straggling=False,
    use_mcs=False,
    use_nuclear=False,
)
plot_dose_slices(dose, voxel_size, RESULTS_DIR / "dose_csda.png")

# ---------------------------------------------------------------------------
# 2. With beam spot size and energy spread
# ---------------------------------------------------------------------------
print("\n=== 2. Spot size + energy spread ===")
dose = simulate(
    n_particles=5000,
    beam_energy=200.0,
    stopping_power_tables=stopping_power_tables,
    density_map=density_map,
    material_map=material_map,
    voxel_size=voxel_size,
    offset=offset,
    spot_size=(0.1, 0.3),
    energy_spread=1.0,
    use_straggling=False,
    use_mcs=False,
    use_nuclear=False,
)
plot_dose_slices(dose, voxel_size, RESULTS_DIR / "dose_spot_energy.png")

# ---------------------------------------------------------------------------
# 3. Energy straggling only (no MCS)
# ---------------------------------------------------------------------------
print("\n=== 3. CSDA + energy straggling ===")
dose = simulate(
    n_particles=5000,
    beam_energy=200.0,
    stopping_power_tables=stopping_power_tables,
    density_map=density_map,
    material_map=material_map,
    voxel_size=voxel_size,
    offset=offset,
    spot_size=(0.1, 0.3),
    energy_spread=1.0,
    use_straggling=True,
    use_mcs=False,
    use_nuclear=False,
)
plot_dose_slices(dose, voxel_size, RESULTS_DIR / "dose_straggling.png")

# ---------------------------------------------------------------------------
# 4. Full EM model (CSDA + straggling + MCS)
# ---------------------------------------------------------------------------
print("\n=== 4. Full EM model (CSDA + straggling + MCS) ===")
dose_em = simulate(
    n_particles=5000,
    beam_energy=200.0,
    stopping_power_tables=stopping_power_tables,
    density_map=density_map,
    material_map=material_map,
    voxel_size=voxel_size,
    offset=offset,
    spot_size=(0.1, 0.3),
    energy_spread=1.0,
    use_straggling=True,
    use_mcs=True,
    use_nuclear=False,
)
plot_dose_slices(dose_em, voxel_size, RESULTS_DIR / "dose_full_em.png")

# Comparison with MCsquare (if available)
mcsquare_path = DATA_DIR / "dose_mcsquare.npy"
if mcsquare_path.exists():
    dose_mcsquare = np.load(mcsquare_path)
    plot_depth_dose_comparison(dose_em, dose_mcsquare, voxel_size, RESULTS_DIR / "comparison_mcsquare.png")

# ---------------------------------------------------------------------------
# 5. Full model with nuclear interactions
# ---------------------------------------------------------------------------
print("\n=== 5. Full model with nuclear interactions ===")
dose_nuclear = simulate(
    n_particles=5000,
    beam_energy=200.0,
    stopping_power_tables=stopping_power_tables,
    density_map=density_map,
    material_map=material_map,
    voxel_size=voxel_size,
    offset=offset,
    spot_size=(0.1, 0.3),
    energy_spread=1.0,
    use_straggling=True,
    use_mcs=True,
    use_nuclear=True,
)
plot_dose_slices(dose_nuclear, voxel_size, RESULTS_DIR / "dose_nuclear.png")

# ---------------------------------------------------------------------------
# 6. Heterogeneous geometry (bone)
# ---------------------------------------------------------------------------
for split in ["left", "right"]:
    print(f"\n=== 6. Heterogeneous geometry ({split} bone) ===")
    density_map_h, material_map_h, voxel_size, offset = build_heterogeneous_geometry(split=split)
    dose_h = simulate(
        n_particles=5000,
        beam_energy=200.0,
        stopping_power_tables=stopping_power_tables,
        density_map=density_map_h,
        material_map=material_map_h,
        voxel_size=voxel_size,
        offset=offset,
        spot_size=(0.1, 0.3),
        energy_spread=1.0,
        use_straggling=True,
        use_mcs=True,
        use_nuclear=True,
    )
    plot_dose_slices(dose_h, voxel_size, RESULTS_DIR / f"dose_bone_{split}.png")

print("\nDone. All results saved to results/")
