import argparse
from pathlib import Path

from PIL import Image


def count_frames(scene_dir):
    frames = sorted((scene_dir / "frames").glob("frame*.jpg"))
    depths = sorted((scene_dir / "depths").glob("depth*.png"))
    if not frames:
        raise SystemExit(f"No RGB frames found in {scene_dir / 'frames'}")
    if len(frames) != len(depths):
        raise SystemExit(f"RGB/depth count mismatch: {len(frames)} frames, {len(depths)} depths")
    if not (scene_dir / "traj.txt").exists():
        raise SystemExit(f"Missing trajectory file: {scene_dir / 'traj.txt'}")
    return frames


def write_data_yaml(path, width, height, fx, fy, cx, cy, depth_scale):
    text = f"""dataset_name: 'replica'
camera_params:
  image_height: {height}
  image_width: {width}
  fx: {fx}
  fy: {fy}
  cx: {cx}
  cy: {cy}
  png_depth_scale: {depth_scale}
  crop_edge: 0
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_slam_config(path, args, data_yaml, basedir, sequence, num_frames, load_semantics):
    py_bool = "True" if load_semantics else "False"
    text = f"""from copy import deepcopy

from configs.replica.slam import config as base_config


config = deepcopy(base_config)

config["workdir"] = "./experiments/{args.group_name}"
config["run_name"] = "{args.run_name}"
config["use_wandb"] = False
config["report_global_progress_every"] = 20
config["eval_every"] = 5
config["save_checkpoints"] = False

config["tracking"]["num_iters"] = {args.tracking_iters}
config["mapping"]["num_iters"] = {args.mapping_iters}
config["mapping"]["pruning_dict"]["stop_after"] = {args.mapping_iters}
config["mapping"]["pruning_dict"]["prune_every"] = {args.mapping_iters}
config["mapping"]["use_gaussian_splatting_densification"] = False

config["data"]["basedir"] = "{basedir.as_posix()}"
config["data"]["sequence"] = "{sequence}"
config["data"]["gradslam_data_cfg"] = "{data_yaml.as_posix()}"
config["data"]["desired_image_height"] = {args.desired_height}
config["data"]["desired_image_width"] = {args.desired_width}
config["data"]["start"] = 0
config["data"]["end"] = {num_frames}
config["data"]["stride"] = 1
config["data"]["num_frames"] = {num_frames}
config["data"]["load_semantics"] = {py_bool}
config["data"]["num_semantic_classes"] = {args.num_semantic_classes if load_semantics else 0}

config["viz"]["viz_w"] = {args.viz_width}
config["viz"]["viz_h"] = {args.viz_height}
config["viz"]["scene_name"] = config["data"]["sequence"]
config["viz"]["load_semantics"] = {py_bool}
config["viz"]["visualize_cams"] = True
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create SGS-SLAM configs for a custom RGB-D sequence laid out like "
            "frames/frame000000.jpg, depths/depth000000.png, traj.txt."
        )
    )
    parser.add_argument("--scene-dir", required=True, help="Scene directory such as data/Replica/my_scene")
    parser.add_argument("--fx", type=float, required=True)
    parser.add_argument("--fy", type=float, required=True)
    parser.add_argument("--cx", type=float)
    parser.add_argument("--cy", type=float)
    parser.add_argument("--depth-scale", type=float, default=1000.0, help="PNG value divided by this gives meters")
    parser.add_argument("--desired-width", type=int, default=320)
    parser.add_argument("--desired-height", type=int, default=240)
    parser.add_argument("--viz-width", type=int, default=480)
    parser.add_argument("--viz-height", type=int, default=360)
    parser.add_argument("--tracking-iters", type=int, default=5)
    parser.add_argument("--mapping-iters", type=int, default=8)
    parser.add_argument("--group-name", default="Custom_RGBD_quick")
    parser.add_argument("--run-name")
    parser.add_argument("--data-config")
    parser.add_argument("--slam-config")
    parser.add_argument("--load-semantics", action="store_true")
    parser.add_argument("--num-semantic-classes", type=int, default=150)
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    frames = count_frames(scene_dir)
    with Image.open(frames[0]) as image:
        width, height = image.size

    cx = args.cx if args.cx is not None else (width - 1) / 2.0
    cy = args.cy if args.cy is not None else (height - 1) / 2.0

    sequence = scene_dir.name
    basedir = scene_dir.parent
    run_name = args.run_name or f"{sequence}_quick"
    args.run_name = run_name

    data_config = Path(args.data_config) if args.data_config else Path("configs/data") / f"{sequence}.yaml"
    slam_config = Path(args.slam_config) if args.slam_config else Path("configs/replica") / f"{sequence}_quick.py"

    write_data_yaml(data_config, width, height, args.fx, args.fy, cx, cy, args.depth_scale)
    write_slam_config(
        slam_config,
        args,
        data_config,
        basedir,
        sequence,
        len(frames),
        args.load_semantics,
    )

    print(f"Wrote camera config: {data_config}")
    print(f"Wrote SLAM config: {slam_config}")
    print()
    print("Validate:")
    semantic_flag = "" if args.load_semantics else " --allow-missing-semantics"
    print(f"python scripts/check_replica_layout.py {scene_dir.as_posix()} --data-config {data_config.as_posix()}{semantic_flag}")
    print()
    print("Run:")
    print(f"python scripts/slam.py {slam_config.as_posix()}")


if __name__ == "__main__":
    main()
