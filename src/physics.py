"""Physics models for proton transport: CSDA, energy straggling, MCS, nuclear interactions."""

import math

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
NA = 6.022e23          # Avogadro's number [mol^-1]
re = 2.818e-13         # Classical electron radius [cm]
me = 0.511             # Electron rest mass [MeV]
mp = 938.272           # Proton rest mass [MeV]
Es = 15.0              # Highland constant [MeV]

# Water properties
rho_w = 1.0            # Density of water [g/cm³]
X_w = 36.1             # Radiation length of water [g/cm²]
A_w = 18.0             # Atomic mass of water [g/mol]
Z_w = 10.0             # Effective atomic number of water


# ---------------------------------------------------------------------------
# CSDA energy loss
# ---------------------------------------------------------------------------

def csda_energy_loss(energy, stopping_power_table, rho, step_length):
    """Compute energy loss using the Continuous Slowing Down Approximation.

    Args:
        energy:               current proton kinetic energy [MeV]
        stopping_power_table: (energies, SP_values) from data file
        rho:                  local material density [g/cm³]
        step_length:          step length [cm]

    Returns:
        dE: energy lost [MeV]
    """
    sp_energies, sp_values = stopping_power_table
    sp = np.interp(energy, sp_energies, sp_values)
    return rho * sp * step_length


# ---------------------------------------------------------------------------
# Energy straggling
# ---------------------------------------------------------------------------

def energy_straggling(energy, step_length, rho, A=A_w, Z=Z_w):
    """Sample stochastic energy loss fluctuation (Vavilov-Landau approximation).

    Args:
        energy:      current proton kinetic energy [MeV]
        step_length: step length [cm]
        rho:         local density [g/cm³]
        A:           atomic mass of medium [g/mol]
        Z:           atomic number of medium

    Returns:
        Sampled energy fluctuation [MeV] (zero-mean Gaussian approximation)
    """
    gamma = 1.0 + energy / mp
    beta2 = 1.0 - 1.0 / (gamma ** 2)
    beta = math.sqrt(beta2)

    Te_max = (2 * me * beta2 * gamma ** 2) / (1 + 2 * gamma * me / mp + (me / mp) ** 2)
    omega2 = (4 * math.pi * re ** 2 * me * (NA / A) * Z * rho * step_length) / beta2 * Te_max

    return np.random.normal(0, math.sqrt(max(omega2, 0)))


# ---------------------------------------------------------------------------
# Multiple Coulomb Scattering
# ---------------------------------------------------------------------------

def radiation_length_correction(rho):
    """Fippel equation for radiation length correction factor f(X0).

    Args:
        rho: local density [g/cm³]

    Returns:
        Corrected radiation length [g/cm²]
    """
    if rho >= 0.9:
        f_X0 = 1.19 + 0.44 * math.log(rho - 0.44)
    elif 0.26 < rho <= 0.9:
        f_X0 = 1.0446 - 0.2180 * rho
    else:
        f_X0 = 0.9857 + 0.0085 * rho
    return (rho_w / rho) * (X_w / f_X0)


def mcs_deflection_angle(energy, step_length, rho):
    """Sample a MCS deflection angle using the Highland formula.

    Args:
        energy:      current proton kinetic energy [MeV]
        step_length: step length [cm]
        rho:         local density [g/cm³]

    Returns:
        Sampled deflection angle [rad]
    """
    gamma = 1.0 + energy / mp
    beta = math.sqrt(1.0 - 1.0 / gamma ** 2)
    p = mp * math.sqrt(gamma ** 2 - 1)

    X0_rho = radiation_length_correction(rho)
    theta_0 = (Es / (beta * p)) * math.sqrt(step_length * 0.1 / X0_rho)
    return np.random.normal(0, theta_0)


def rotate_direction(direction, cos_theta):
    """Rotate direction vector by angle theta using the Fippel (cdirect) algorithm.

    Args:
        direction: current unit direction vector [u, v, w]
        cos_theta: cosine of deflection angle

    Returns:
        New unit direction vector
    """
    u, v, w = direction
    phi = 2 * math.pi * np.random.rand()
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)

    norm = math.sqrt(u ** 2 + v ** 2 + w ** 2)
    u, v, w = u / norm, v / norm, w / norm

    dxy = u ** 2 + v ** 2
    sin_theta = math.sqrt(max(1.0 - cos_theta ** 2, 0))

    if dxy >= 1e-10:
        sdt = math.sqrt(sin_theta ** 2 / dxy)
        u_new = u * cos_theta + sdt * (u * w * cos_phi - v * sin_phi)
        v_new = v * cos_theta + sdt * (v * w * cos_phi + u * sin_phi)
        w_new = w * cos_theta - dxy * sdt * cos_phi
    else:
        u_new = sin_theta * cos_phi
        v_new = sin_theta * sin_phi
        w_new = cos_theta

    return np.array([u_new, v_new, w_new])


# ---------------------------------------------------------------------------
# Nuclear interactions
# ---------------------------------------------------------------------------

def sample_nuclear_interaction(energy):
    """Sample whether a nuclear interaction occurs and return secondary particles.

    Considers p-p elastic, p-O elastic, and p-O inelastic cross-sections.

    Args:
        energy: proton kinetic energy [MeV]

    Returns:
        List of secondary particles as (energy, direction) tuples, or empty list.
    """
    # Macroscopic cross-sections [cm^-1] — simplified energy-independent values
    sigma_pp_el  = 0.0257   # p-p elastic
    sigma_pO_el  = 0.0478   # p-O elastic
    sigma_pO_inel = 0.0842  # p-O inelastic

    sigma_total = sigma_pp_el + sigma_pO_el + sigma_pO_inel

    # Sample interaction type
    r = np.random.rand()
    secondaries = []

    if r < sigma_pp_el / sigma_total:
        # p-p elastic: recoil proton in forward hemisphere
        theta_cm = np.random.uniform(0, math.pi / 2)
        E_recoil = energy * math.sin(theta_cm / 2) ** 2
        if E_recoil > 1.0:
            direction = np.array([
                math.sin(theta_cm) * math.cos(2 * math.pi * np.random.rand()),
                math.sin(theta_cm) * math.sin(2 * math.pi * np.random.rand()),
                math.cos(theta_cm),
            ])
            secondaries.append((E_recoil, direction))

    elif r < (sigma_pp_el + sigma_pO_el) / sigma_total:
        # p-O elastic: forward scattered proton, oxygen recoil (ignored)
        theta_cm = np.random.uniform(0, math.pi / 4)
        E_scattered = energy * math.cos(theta_cm) ** 2
        if E_scattered > 1.0:
            direction = np.array([
                math.sin(theta_cm) * math.cos(2 * math.pi * np.random.rand()),
                math.sin(theta_cm) * math.sin(2 * math.pi * np.random.rand()),
                math.cos(theta_cm),
            ])
            secondaries.append((E_scattered, direction))

    else:
        # p-O inelastic: energy deposited locally (no secondary tracked)
        pass

    return secondaries
