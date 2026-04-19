import argparse
import os
from pathlib import Path


REQUIRED_DIRS = ["color", "depth", "pose", "semantic_id", "semantic_color", "intrinsic"]


def count_files(path, pattern):
    return len(list(path.glob(pattern)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir", help="Path such as data/scannet/scene0000_00")
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    if not scene_dir.exists():
        raise SystemExit(f"Missing scene directory: {scene_dir}")

    missing_dirs = [name for name in REQUIRED_DIRS if not (scene_dir / name).is_dir()]
    if missing_dirs:
        raise SystemExit(f"Missing required directories: {', '.join(missing_dirs)}")

    counts = {
        "color": count_files(scene_dir / "color", "*.jpg"),
        "depth": count_files(scene_dir / "depth", "*.png"),
        "pose": count_files(scene_dir / "pose", "*.txt"),
        "semantic_id": count_files(scene_dir / "semantic_id", "*.png"),
        "semantic_color": count_files(scene_dir / "semantic_color", "*.png"),
    }

    print(f"ScanNet scene: {scene_dir}")
    for key, value in counts.items():
        print(f"{key}: {value}")

    unique_counts = set(counts.values())
    if 0 in unique_counts:
        raise SystemExit("At least one required stream has zero files.")
    if len(unique_counts) != 1:
        raise SystemExit("Frame counts do not match across color/depth/pose/semantic streams.")

    intrinsic_file = scene_dir / "intrinsic" / "intrinsic_color.txt"
    if not intrinsic_file.exists():
        raise SystemExit(f"Missing intrinsic file: {intrinsic_file}")

    print("Layout OK")


if __name__ == "__main__":
    main()
