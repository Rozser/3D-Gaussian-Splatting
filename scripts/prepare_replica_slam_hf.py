import argparse
import shutil
from pathlib import Path

from PIL import Image


def copy_depths(paths, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, src in enumerate(paths):
        dst = output_dir / f"depth{idx:06d}.png"
        shutil.copy2(src, dst)


def write_rgb_frames(paths, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, src in enumerate(paths):
        dst = output_dir / f"frame{idx:06d}.jpg"
        Image.open(src).convert("RGB").save(dst, quality=95)


def collect_indexed_files(results_dir, prefixes, suffixes):
    indexed = {}
    for prefix in prefixes:
        for suffix in suffixes:
            for path in results_dir.glob(f"{prefix}*.{suffix}"):
                stem = path.stem
                if not stem.startswith(prefix):
                    continue
                index_text = stem[len(prefix):]
                if index_text.isdigit():
                    indexed[int(index_text)] = path
    return indexed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_scene", default="raw_data/Replica-SLAM/room0")
    parser.add_argument("--output_scene", default="data/Replica/room0")
    parser.add_argument("--max_frames", type=int, default=-1)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    input_scene = Path(args.input_scene)
    results_dir = input_scene / "results"
    output_scene = Path(args.output_scene)

    if not results_dir.is_dir():
        raise SystemExit(f"Missing results directory: {results_dir}")
    if not (input_scene / "traj.txt").exists():
        raise SystemExit(f"Missing trajectory file: {input_scene / 'traj.txt'}")

    color_by_idx = collect_indexed_files(results_dir, prefixes=["frame", "rgb"], suffixes=["jpg", "png"])
    depth_by_idx = collect_indexed_files(results_dir, prefixes=["depth"], suffixes=["png"])

    if not color_by_idx:
        raise SystemExit(f"No RGB frames found in {results_dir}")

    common_indices = sorted(set(color_by_idx.keys()) & set(depth_by_idx.keys()))
    if not common_indices:
        raise SystemExit(f"No matching RGB/depth frame pairs found in {results_dir}")

    selected = common_indices[:: args.stride]
    if args.max_frames > 0:
        selected = selected[: args.max_frames]
    if len(selected) < args.max_frames and args.max_frames > 0:
        raise SystemExit(f"Only found {len(selected)} matching RGB/depth pairs, requested {args.max_frames}")

    selected_colors = [color_by_idx[i] for i in selected]
    selected_depths = [depth_by_idx[i] for i in selected]

    output_scene.mkdir(parents=True, exist_ok=True)
    for stale_dir in ["frames", "depths", "semantic_ids", "semantic_colors"]:
        stale_path = output_scene / stale_dir
        if stale_path.exists():
            shutil.rmtree(stale_path)
    write_rgb_frames(selected_colors, output_scene / "frames")
    copy_depths(selected_depths, output_scene / "depths")

    traj_lines = (input_scene / "traj.txt").read_text().splitlines()
    if len(traj_lines) <= max(selected):
        raise SystemExit(f"Trajectory has fewer poses than selected frame index {max(selected)}")
    selected_traj = [traj_lines[i] for i in selected]
    (output_scene / "traj.txt").write_text("\n".join(selected_traj) + "\n")

    print(f"Prepared {len(selected)} frames")
    print(f"Output: {output_scene}")
    print("Next: generate semantic_ids and semantic_colors")


if __name__ == "__main__":
    main()
