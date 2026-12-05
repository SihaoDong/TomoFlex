"""Physical conditioning, endpoint inference and point-cloud reconstruction."""

import numpy as np
import torch
from scipy.ndimage import uniform_filter

from .geometry import HEIGHT_GRID_M, ground_to_scatterer_range, spherical_operator
from .networks import ElevationDiT, SpatialEncoder, SupportHead


OFFSETS = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])


def load_network(network, checkpoint, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"required checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network.load_state_dict(state["model"], strict=True)
    return network.to(device).eval()


def finite_complex(value, name):
    if not np.iscomplexobj(value) or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite complex samples")
    return value.astype(np.complex64, copy=False)


def meter_axis(value, size, name):
    axis = np.asarray(value, dtype=np.float64).reshape(-1)
    if axis.shape != (size,) or not np.isfinite(axis).all():
        raise ValueError(f"{name} must contain {size} finite coordinates in metres")
    return axis


def adjoint_features(y, operator):
    """Compute the paper's three-channel, peak-normalized complex adjoint."""
    normalized = y / np.maximum(np.sqrt(np.mean(np.abs(y)**2, axis=-1, keepdims=True)), 1e-8)
    pattern = "nm,bn->bm" if operator.ndim == 2 else "bnm,bn->bm"
    adjoint = np.einsum(pattern, operator.conj(), normalized)
    adjoint /= np.maximum(np.abs(adjoint).max(axis=1, keepdims=True), 1e-8)
    return np.stack((adjoint.real, adjoint.imag, np.abs(adjoint)), axis=-1).astype(np.float32)


@torch.inference_mode()
def predict_batch(model, features, device, bf16):
    tensor = torch.as_tensor(features, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        scores = torch.sigmoid(model(tensor).float())
    scores = scores / scores.amax(dim=1, keepdim=True).clamp_min(1e-8)
    return scores.cpu().numpy()


def profile_inference(y, operator, model, device, batch_size=32, bf16=False):
    y = finite_complex(y, "y")
    operator = finite_complex(operator, "A")
    if y.ndim != 2 or not all(y.shape):
        raise ValueError("y must be shaped (profiles, passes) with nonzero dimensions")
    count, passes = y.shape
    shared = operator.shape == (passes, len(HEIGHT_GRID_M))
    if not shared and operator.shape != (count, passes, len(HEIGHT_GRID_M)):
        raise ValueError("A must be shaped (passes, 100) or (profiles, passes, 100)")
    result = np.empty((count, len(HEIGHT_GRID_M)), dtype=np.float32)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        columns = operator if shared else operator[start:stop]
        features = adjoint_features(y[start:stop], columns)
        result[start:stop] = predict_batch(model, features, device, bf16)
    result[np.all(y == 0, axis=1)] = 0
    return result


@torch.inference_mode()
def spatial_features(slc, encoder, device):
    """Use the first registered pass and the archived 96-pixel local RMS."""
    power = np.abs(slc).astype(np.float32)**2
    scale = np.sqrt(np.maximum(uniform_filter(power, size=96, mode="reflect"), 1e-8))
    z = slc / scale
    channels = np.stack((z.real, z.imag, np.log1p(np.abs(z)), np.zeros_like(z.real)))
    _, features = encoder(torch.as_tensor(channels[None], device=device), return_features=True)
    return features[0].permute(1, 2, 0).reshape(-1, 32).cpu().numpy().astype(np.float16)


def similarity_weights(center, neighbors, beta, complex_observations=False):
    inner = np.einsum("bc,bnc->bn", center.conj(), neighbors)
    if complex_observations:
        inner = np.abs(inner)
    norms = np.linalg.norm(center, axis=1)[:, None] * np.linalg.norm(neighbors, axis=2)
    similarity = inner / np.maximum(norms, 1e-8)
    weights = np.exp(beta * (similarity - similarity.max(axis=1, keepdims=True)))
    return weights / weights.sum(axis=1, keepdims=True)


def fusion_inputs(scores, spatial, observations, pixel_ids, neighbors, adjoint_amplitude):
    """Build the seven elevation channels for each support head."""
    near = scores[neighbors].astype(np.float32)
    center_spatial = spatial[pixel_ids].astype(np.float32)
    spatial_weights = similarity_weights(center_spatial, spatial[neighbors].astype(np.float32), 4)
    observation_weights = similarity_weights(observations[pixel_ids], observations[neighbors], 8, True)
    combined = np.stack(
        (scores[pixel_ids], near.mean(1), near.max(1),
         np.einsum("bn,bnm->bm", spatial_weights, near), near.std(1),
         np.einsum("bn,bnm->bm", observation_weights, near), adjoint_amplitude),
        axis=1,
    )
    return combined, center_spatial


def local_peaks(scores, power, max_peaks=3, threshold=0.2):
    scores = scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-9)
    p = scores**power
    left = np.pad(p, ((0, 0), (1, 0)), constant_values=-np.inf)[:, :-1]
    right = np.pad(p, ((0, 0), (0, 1)), constant_values=-np.inf)[:, 1:]
    maxima = np.where((p >= left) & (p >= right) & ((p > left) | (p > right)), p, 0)
    chosen = np.full((len(p), max_peaks), -1, dtype=np.int32)
    rows = np.arange(len(p))
    grid = np.arange(p.shape[1])
    for col in range(max_peaks):
        bins = maxima.argmax(axis=1)
        chosen[:, col] = np.where(maxima[rows, bins] >= threshold, bins, -1)
        maxima[np.abs(grid - bins[:, None]) <= 2] = 0
    return chosen


def combine_heads(precision, completion, max_extra):
    primary = local_peaks(precision, power=16)
    if max_extra == 0:
        return primary
    result = np.pad(primary, ((0, 0), (0, 1)), constant_values=-1)
    for candidate in local_peaks(completion, power=16).T:
        separation_m = 2 * np.abs(primary - candidate[:, None])
        eligible = (candidate >= 0) & (result[:, -1] < 0)
        eligible &= ((primary < 0) | (separation_m > 6)).all(axis=1)
        result[eligible, -1] = candidate[eligible]
    return result


def fit_coefficients(y, operator, bins, device):
    """Estimate complex scattering coefficients on selected elevation bins."""
    coeff = np.zeros(bins.shape, dtype=np.complex64)
    count = np.count_nonzero(bins >= 0, axis=1)
    for k in range(1, bins.shape[1] + 1):
        rows = np.flatnonzero(count == k)
        if not rows.size:
            continue
        selected = bins[rows][bins[rows] >= 0].reshape(-1, k)
        basis = np.broadcast_to(operator, (len(y), *operator.shape[-2:]))
        basis = np.take_along_axis(basis[rows], selected[:, None, :], axis=2)
        a = torch.as_tensor(basis, device=device)
        obs = torch.as_tensor(y[rows], device=device)
        penalty = torch.eye(k, device=device, dtype=a.dtype) * 1e-5
        values = torch.linalg.solve(a.mH @ a + penalty, a.mH @ obs[..., None])
        local_rows, local_cols = np.nonzero(bins[rows] >= 0)
        coeff[rows[local_rows], local_cols] = values[..., 0].cpu().numpy().ravel()
    return coeff


@torch.inference_mode()
def scene_inference(data, model, device, *, weights_dir, batch_size=32, bf16=False,
                    scene_batch=1024, max_extra=0, metadata=None):
    slc = finite_complex(data["SLC_stack"], "SLC_stack")
    if slc.ndim != 3 or not all(slc.shape):
        raise ValueError("SLC_stack must be shaped (range, azimuth, passes)")
    nr, na, passes = slc.shape
    ground = meter_axis(data["ground_range_m"], nr, "ground_range_m")
    azimuth = meter_axis(data["azimuth_m"], na, "azimuth_m")
    expected = (passes, len(HEIGHT_GRID_M))
    if "A" in data:
        operator = finite_complex(data["A"], "A")
    elif metadata is not None:
        baselines = meter_axis(data["baselines_m"], passes, "baselines_m")
        operator = spherical_operator(ground, baselines, metadata)
    else:
        raise ValueError("provide A or --geometry with baselines_m")
    if operator.shape not in (expected, (nr, *expected), (nr, na, *expected)):
        raise ValueError("A must be shared, range-row specific or pixel specific with trailing (passes, 100)")

    def columns(rc):
        if operator.ndim == 2:
            return operator
        if operator.ndim == 3:
            return operator[rc // na]
        return operator[rc // na, rc % na]

    observations = slc.reshape(-1, passes)
    mask = np.any(slc != 0, axis=-1)
    if "valid_mask" in data:
        provided = np.asarray(data["valid_mask"])
        if provided.shape != (nr, na) or not np.isin(provided, [0, 1]).all():
            raise ValueError("valid_mask must be a boolean array shaped (range, azimuth)")
        mask &= provided.astype(bool)
    pixels = np.flatnonzero(mask)
    scores = np.zeros((nr * na, len(HEIGHT_GRID_M)), dtype=np.float16)
    for start in range(0, len(pixels), batch_size):
        batch = pixels[start:start + batch_size]
        features = adjoint_features(observations[batch], columns(batch))
        scores[batch] = predict_batch(model, features, device, bf16)

    xyz, rc, z_idx, sigma = [], [], [], []
    if len(pixels):
        encoder = load_network(SpatialEncoder(), weights_dir / "spatial_encoder.pt", device)
        precision_head = load_network(SupportHead(), weights_dir / "precision_head.pt", device)
        completion_head = (load_network(SupportHead(), weights_dir / "completion_head.pt", device)
                           if max_extra else None)
        spatial = spatial_features(slc[:, :, 0], encoder, device)
        for start in range(0, len(pixels), scene_batch):
            batch = pixels[start:start + scene_batch]
            r, c = np.divmod(batch, na)
            rr = np.clip(r[:, None] + OFFSETS[:, 0], 0, nr - 1)
            cc = np.clip(c[:, None] + OFFSETS[:, 1], 0, na - 1)
            a = columns(batch)
            adjoint = adjoint_features(observations[batch], a)[..., 2]
            values, s = fusion_inputs(scores, spatial, observations, batch, rr * na + cc, adjoint)
            values, s = torch.as_tensor(values, device=device), torch.as_tensor(s, device=device)
            precision = precision_head(values, s).sigmoid().cpu().numpy()
            completion = completion_head(values, s).sigmoid().cpu().numpy() if max_extra else None
            bins = combine_heads(precision, completion, max_extra)
            coeff = fit_coefficients(observations[batch], a, bins, device)
            pixel, peak = np.nonzero(bins >= 0)
            support = bins[pixel, peak]
            height = HEIGHT_GRID_M[support]
            cross_track = ground[r[pixel]]
            if metadata is not None:
                cross_track = ground_to_scatterer_range(cross_track, height, metadata)
            xyz.append(np.column_stack((cross_track, azimuth[c[pixel]], height)))
            rc.append(np.column_stack((r[pixel], c[pixel])))
            z_idx.append(support)
            sigma.append(coeff[pixel, peak])
    return dict(
        xyz_m=np.concatenate(xyz) if xyz else np.empty((0, 3)),
        pixel_rc=np.concatenate(rc) if rc else np.empty((0, 2), dtype=np.int64),
        height_bin=np.concatenate(z_idx) if z_idx else np.empty(0, dtype=np.int32),
        complex_reflectivity=np.concatenate(sigma) if sigma else np.empty(0, dtype=np.complex64),
        height_grid_m=HEIGHT_GRID_M,
        coordinate_frame="sar_cross_track" if metadata is not None else "sar_reference_ground",
    )
