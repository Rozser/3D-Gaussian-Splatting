import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


REQUIRED_DIRS = ["frames", "depths", "semantic_ids", "semantic_colors"]


def count_files(path, pattern):
    return len(list(path.glob(pattern)))


def indexed_files(path, prefix, suffix):
    files = {}
    for item in path.glob(f"{prefix}*.{suffix}"):
        index_text = item.stem[len(prefix):]
        if index_text.isdigit():
            files[int(index_text)] = item
    return files


def parse_pose_line(line, line_number):
    values = [float(value) for value in line.split()]
    if len(values) != 16:
        raise SystemExit(f"Pose line {line_number} must contain 16 values, got {len(values)}")
    pose = np.array(values, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(pose).all():
        raise SystemExit(f"Pose line {line_number} contains NaN or infinite values")
    if not np.allclose(pose[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-4):
        raise SystemExit(f"Pose line {line_number} last row should be 0 0 0 1")
    return pose


def load_data_config(path):
    if path is None:
        return None
    import yaml

    with open(path, "r") as f:
        return yaml.safe_load(f)


def check_image_dimensions(paths, expected_size, label):
    bad = []
    for idx, path in paths.items():
        with Image.open(path) as image:
            size = image.size
        if size != expected_size:
            bad.append((idx, path, size))
    if bad:
        sample = ", ".join(f"{path}={size[0]}x{size[1]}" for _, path, size in bad[:3])
        raise SystemExit(f"{label} dimensions do not match first frame {expected_size[0]}x{expected_size[1]}: {sample}")


def check_depth_values(paths, depth_scale):
    first_path = next(iter(paths.values()))
    depth = np.asarray(Image.open(first_path))
    if depth.ndim != 2:
        raise SystemExit(f"Depth image must be single-channel: {first_path}")
    if not np.issubdtype(depth.dtype, np.integer):
        raise SystemExit(f"Depth image should be integer PNG, got {depth.dtype}: {first_path}")
    valid = depth > 0
    if not valid.any():
        raise SystemExit(f"First depth image has no positive values: {first_path}")
    median_m = float(np.median(depth[valid]) / depth_scale)
    if not (0.05 <= median_m <= 50.0):
        raise SystemExit(
            f"First depth median is {median_m:.3f} m after png_depth_scale={depth_scale}; "
            "check the depth scale and units."
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir", help="Path such as data/Replica/room0")
    parser.add_argument("--data-config", help="Optional camera YAML such as configs/data/replica.yaml")
    parser.add_argument("--allow-missing-semantics", action="store_true")
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    if not scene_dir.exists():
        raise SystemExit(f"Missing scene directory: {scene_dir}")
    required_dirs = list(REQUIRED_DIRS)
    if args.allow_missing_semantics:
        required_dirs = ["frames", "depths"]
    missing_dirs = [name for name in required_dirs if not (scene_dir / name).is_dir()]
    if missing_dirs:
        raise SystemExit(f"Missing required directories: {', '.join(missing_dirs)}")
    if not (scene_dir / "traj.txt").exists():
        raise SystemExit(f"Missing trajectory file: {scene_dir / 'traj.txt'}")

    frame_files = indexed_files(scene_dir / "frames", "frame", "jpg")
    depth_files = indexed_files(scene_dir / "depths", "depth", "png")
    sem_id_files = indexed_files(scene_dir / "semantic_ids", "semantic_id", "png") if (scene_dir / "semantic_ids").exists() else {}
    sem_color_files = indexed_files(scene_dir / "semantic_colors", "semantic_color", "png") if (scene_dir / "semantic_colors").exists() else {}

    counts = {
        "frames": len(frame_files),
        "depths": len(depth_files),
        "semantic_ids": len(sem_id_files),
        "semantic_colors": len(sem_color_files),
    }
    traj_lines = [line for line in (scene_dir / "traj.txt").read_text().splitlines() if line.strip()]
    counts["traj"] = len(traj_lines)

    print(f"Replica scene: {scene_dir}")
    for key, value in counts.items():
        print(f"{key}: {value}")

    required_counts = {key: counts[key] for key in ["frames", "depths", "traj"]}
    if not args.allow_missing_semantics:
        required_counts["semantic_ids"] = counts["semantic_ids"]
        required_counts["semantic_colors"] = counts["semantic_colors"]

    if 0 in set(required_counts.values()):
        raise SystemExit("At least one required stream has zero files.")
    if len(set(required_counts.values())) != 1:
        raise SystemExit("Frame counts do not match.")

    expected_indices = set(range(counts["frames"]))
    streams = {"frames": frame_files, "depths": depth_files}
    if not args.allow_missing_semantics:
        streams["semantic_ids"] = sem_id_files
        streams["semantic_colors"] = sem_color_files
    for name, files in streams.items():
        if set(files.keys()) != expected_indices:
            missing = sorted(expected_indices - set(files.keys()))[:10]
            extra = sorted(set(files.keys()) - expected_indices)[:10]
            raise SystemExit(f"{name} indices must be consecutive from 0. Missing={missing}, extra={extra}")

    for idx, line in enumerate(traj_lines):
        parse_pose_line(line, idx + 1)

    first_frame_path = frame_files[0]
    with Image.open(first_frame_path) as first_frame:
        expected_size = first_frame.size
    check_image_dimensions(frame_files, expected_size, "RGB frame")
    check_image_dimensions(depth_files, expected_size, "Depth")
    if sem_id_files:
        check_image_dimensions(sem_id_files, expected_size, "Semantic ID")
    if sem_color_files:
        check_image_dimensions(sem_color_files, expected_size, "Semantic color")

    data_config = load_data_config(args.data_config)
    if data_config is not None:
        camera = data_config["camera_params"]
        config_size = (int(camera["image_width"]), int(camera["image_height"]))
        if config_size != expected_size:
            raise SystemExit(
                f"Camera config image size {config_size[0]}x{config_size[1]} does not match frames "
                f"{expected_size[0]}x{expected_size[1]}"
            )
        for name in ["fx", "fy", "cx", "cy", "png_depth_scale"]:
            value = float(camera[name])
            if not math.isfinite(value) or value <= 0:
                raise SystemExit(f"camera_params.{name} must be positive, got {value}")
        check_depth_values(depth_files, float(camera["png_depth_scale"]))

    print("Layout OK")


if __name__ == "__main__":
    main()
