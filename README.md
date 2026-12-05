# TomoFM

**A TomoSAR foundation model for urban 3D reconstruction with variable pass counts and acquisition geometries**

TomoFM reconstructs the elevation support of urban scatterers from registered multi-pass complex SAR observations. It projects observations from different acquisition geometries onto a common elevation grid, estimates elevation support with an Elevation Diffusion Transformer (Elevation DiT), and combines the responses of eight neighboring pixels using spatial features and complex observation similarity. The selected elevation bins are then used to estimate complex scattering coefficients and form a 3D point cloud.

This repository provides the **inference implementation for the 4.83M-parameter Elevation DiT student**. The student estimates elevation support in one forward pass. Scene reconstruction also uses a spatial encoder and two support prediction heads.

```mermaid
flowchart LR
    SLC["Registered complex SLC stack"] --> A["Complex adjoint projection"]
    A --> D["Elevation DiT"]
    SLC --> S["Spatial features and observation similarity"]
    D --> F["Eight-neighbor fusion"]
    S --> F
    F --> H["Precision and completion heads"]
    H --> P["Complex coefficient fit and 3D mapping"]
```

## Installation

Use Python 3.9 or later and install the Python dependencies from the repository root. For GPU inference, use a CUDA-enabled PyTorch build.

```bash
git clone https://github.com/SihaoDong/TomoFM.git
cd TomoFM
python -m pip install -r requirements.txt
python infer.py --help
```

## Local checkpoints

Set `--weights-dir` to the directory containing your compatible local checkpoints. Each checkpoint must contain its model state dictionary under the `model` key.

| Filename | Used by |
| --- | --- |
| `tomofm_4.83m.pt` | Elevation profiles and scene reconstruction |
| `spatial_encoder.pt` | Scene reconstruction |
| `precision_head.pt` | Scene reconstruction |
| `completion_head.pt` | Scene reconstruction with `--max-extra 1` |

## Elevation profiles

```bash
python infer.py profiles \
  --input /path/to/profiles.npz \
  --weights-dir /path/to/checkpoints \
  --output results/profiles.npz
```

Provide complex observations `y` of shape `[profiles, passes]` and the complex forward operator `A` of shape `[passes, 100]` or `[profiles, passes, 100]`. The columns of `A` must match the checkpoint's elevation grid, from 0 to 198 m in 2 m increments. The output contains relative support `scores` of shape `[profiles, 100]` and `height_grid_m`.

## Scene reconstruction

```bash
python infer.py scene \
  --input /path/to/scene.npz \
  --weights-dir /path/to/checkpoints \
  --output results/scene.npz
```

The scene input can be an NPZ or a MATLAB v5–v7.2 MAT file. Here, `R` and `C` denote the numbers of range and azimuth pixels, and `N` is the number of SAR passes.

| Field | Format |
| --- | --- |
| `SLC_stack` | Registered complex array of shape `[R, C, N]`. The first pass supplies the spatial encoder input. |
| `ground_range_m`, `azimuth_m` | Coordinate axes of lengths `R` and `C`, in metres. |
| `A` | Complex operator of shape `[N, 100]`, `[R, N, 100]`, or `[R, C, N, 100]`. |
| `baselines_m` | Length-`N` signed baseline array. Used with `--geometry` to construct `A` when it is absent. |
| `valid_mask` | Optional Boolean mask of shape `[R, C]`. |

For spherical-wave geometry, supply `--geometry /path/to/geometry.json` with parameters for your acquisition. The following example shows the field names and units.

```json
{
  "carrier_frequency_hz": 9600000000.0,
  "incident_angle_deg": 37.0,
  "squint_angle_deg": 0.0,
  "center_slant_range_m": 2456.442,
  "view_mode": 1
}
```

The output NPZ contains `xyz_m` (cross-track or reference-ground range, azimuth, and elevation), `pixel_rc` (zero-based source pixel indices), `height_bin`, `height_grid_m`, `complex_reflectivity`, and `coordinate_frame`. Coordinates are expressed in the local SAR frame. Passing `--geometry` maps the range coordinate to the scatterer's cross-track position. By default, the precision head supplies the selected support. Add `--max-extra 1` to enable the completion head, which can add one peak per pixel with more than 6 m separation from the selected peaks.

Both modes support `--device cpu` and `--device cuda`. The default selects CUDA when available. On supported CUDA devices, the elevation model uses BF16 by default. Use `--precision fp32` to force FP32 or lower `--batch-size` if more memory is needed. The scene mode also accepts `--scene-batch` for neighborhood fusion.
