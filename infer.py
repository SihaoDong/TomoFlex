"""Run the 4.83M student on profiles or a registered multipass scene. """

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from tomoflex.geometry import HEIGHT_GRID_M
from tomoflex.networks import ElevationDiT
from tomoflex.reconstruction import load_network, profile_inference, scene_inference


def positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def read_input(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    if path.suffix.lower() == ".mat":
        return loadmat(path)
    raise ValueError("input must be a .npz or a MATLAB v5–v7.2 .mat file")


def arguments():
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--input", type=Path, required=True)
    shared.add_argument("--output", type=Path, required=True, help="output .npz file")
    shared.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    shared.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    shared.add_argument("--batch-size", type=positive_int, default=32, help="elevation model batch size")
    shared.add_argument("--weights-dir", type=Path, required=True,
                        help="directory containing local TomoFlex checkpoints")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("profiles", parents=[shared], help="estimate relative support across the elevation bins")
    scene = modes.add_parser("scene", parents=[shared], help="reconstruct a point cloud from registered SLC")
    scene.add_argument("--geometry", type=Path, help="spherical reference geometry JSON")
    scene.add_argument("--scene-batch", type=positive_int, default=1024, help="spatial fusion batch size")
    scene.add_argument("--max-extra", type=int, default=0, choices=(0, 1),
                       help="allow up to one separated completion-head peak per pixel")
    return parser


def run():
    parser = arguments()
    args = parser.parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must end in .npz")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must be different from --input")
    device = torch.device(device_name)
    supports_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.precision == "bf16" and not supports_bf16:
        parser.error("--precision bf16 requires a BF16-capable CUDA GPU")
    bf16 = supports_bf16 and args.precision != "fp32"
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    try:
        data = read_input(args.input)
        if ("height_grid_m" in data
                and not np.array_equal(np.asarray(data["height_grid_m"]).reshape(-1), HEIGHT_GRID_M)):
            raise ValueError("this checkpoint uses 100 bins at 0, 2, …, 198 metres")
        checkpoint = args.weights_dir / "tomoflex_4.83m.pt"
        legacy = args.weights_dir / "tomofm_4.83m.pt"
        if not checkpoint.is_file() and legacy.is_file():
            checkpoint = legacy
        student = load_network(ElevationDiT(), checkpoint, device)
        if args.mode == "profiles":
            scores = profile_inference(data["y"], data["A"], student, device, args.batch_size, bf16)
            result = dict(scores=scores, height_grid_m=HEIGHT_GRID_M)
        else:
            metadata = json.loads(args.geometry.read_text(encoding="utf-8")) if args.geometry else None
            result = scene_inference(data, student, device, batch_size=args.batch_size, bf16=bf16,
                                     scene_batch=args.scene_batch, max_extra=args.max_extra,
                                     metadata=metadata, weights_dir=args.weights_dir)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    count = len(result["scores"]) if args.mode == "profiles" else len(result["xyz_m"])
    print(f"{args.mode}: {count:,} outputs on {device.type} → {args.output}")


if __name__ == "__main__":
    run()
