"""Reference-ground geometry used for the spherical-wave SAR operator."""

import numpy as np


HEIGHT_GRID_M = np.arange(100, dtype=np.float32) * 2


def reference_position(metadata):
    incidence = np.deg2rad(float(metadata["incident_angle_deg"]))
    squint = np.deg2rad(float(metadata["squint_angle_deg"]))
    view = float(metadata["view_mode"])
    distance = float(metadata["center_slant_range_m"]) * np.cos(squint)
    if not np.isfinite([incidence, distance]).all() or distance <= 0 or view not in (-1, 1):
        raise ValueError("geometry requires finite angles, a positive slant range and view_mode of ±1")
    return distance * np.sin(incidence) * view, distance * np.cos(incidence)


def ground_to_scatterer_range(ground_m, height_m, metadata):
    """Map a reference-ground coordinate to the scatterer's cross-track coordinate."""
    rx, rh = reference_position(metadata)
    offset = np.asarray(ground_m) - rx
    projected = offset**2 + rh**2 - (rh - height_m)**2
    return rx + np.sign(offset) * np.sqrt(np.maximum(projected, 0))


def spherical_operator(ground_range_m, baselines_m, metadata):
    """Build a row-wise complex operator shaped (rows, passes, 100)."""
    ground = np.asarray(ground_range_m, dtype=np.float64)
    baselines = np.asarray(baselines_m, dtype=np.float64)
    frequency = float(metadata["carrier_frequency_hz"])
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("carrier_frequency_hz must be positive and finite")
    incidence = np.deg2rad(float(metadata["incident_angle_deg"]))
    view = float(metadata["view_mode"])
    rx0, rh0 = reference_position(metadata)
    rx = rx0 + baselines * np.cos(incidence)
    rh = rh0 - view * baselines * np.sin(incidence)
    height = HEIGHT_GRID_M.astype(np.float64)
    target = ground_to_scatterer_range(ground[:, None], height[None, :], metadata)
    reference_path = np.hypot(rx[None, :] - ground[:, None], rh[None, :])
    target_path = np.hypot(rx[None, :, None] - target[:, None, :],
                           rh[None, :, None] - height[None, None, :])
    wavelength = 299792458.0 / frequency
    phase = -4 * np.pi * (target_path - reference_path[:, :, None]) / wavelength
    return (np.exp(1j * phase).astype(np.complex64) / np.sqrt(len(baselines))).astype(np.complex64)
