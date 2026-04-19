import argparse
import os
import sys
import time
import tkinter as tk
from enum import Enum
from importlib.machinery import SourceFileLoader
from pathlib import Path
from queue import Queue
from threading import Thread

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASE_DIR)

from utils.common_utils import seed_everything
from diff_gaussian_rasterization import GaussianRasterizationSettings as Camera
from utils.rasterizer_compat import GaussianRasterizer as Renderer
from utils.recon_helpers import setup_camera
from viz_scripts.final_recon import (
    load_camera,
    load_scene_data,
    make_lineset,
    rgbd2pcd,
)


class Command(Enum):
    SET_MODE = "set_mode"
    SET_SILHOUETTE = "set_silhouette"
    SET_POINT_SIZE = "set_point_size"
    FILTER_SEMANTIC = "filter_semantic"
    RESET_FILTER = "reset_filter"
    MOVE_CAMERA = "move_camera"
    ROTATE_CAMERA = "rotate_camera"
    RESET_VIEW = "reset_view"
    CLOSE = "close"


def find_latest_scene(root):
    candidates = list(Path(root).glob("experiments/**/params.npz"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def resolve_scene_path(args, config):
    if args.scene_path:
        return Path(args.scene_path)
    if args.result_dir:
        return Path(args.result_dir) / "params.npz"
    if "scene_path" in config:
        return Path(config["scene_path"])

    configured = Path(config["workdir"]) / config["run_name"] / "params.npz"
    if configured.exists() or not args.latest:
        return configured

    latest = find_latest_scene(_BASE_DIR)
    return latest if latest is not None else configured


def move_camera(w2c, axis, distance):
    out = w2c.copy()
    delta = np.eye(4)
    delta[axis, 3] = distance
    return out @ delta


def rotate_camera(w2c, axis, degrees):
    out = w2c.copy()
    theta = np.radians(degrees)
    c = np.cos(theta)
    s = np.sin(theta)
    rot = np.eye(4)
    if axis == 0:
        rot[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == 1:
        rot[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    else:
        rot[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return out @ rot


def colorize_depth(depth):
    values = depth[0].detach().flatten()
    valid = values < 15
    clipped = values * valid.float()
    max_depth = torch.max(clipped) if torch.any(valid) else torch.tensor(1.0, device=depth.device)
    cmap = plt.get_cmap("turbo")
    norm = plt.Normalize(vmin=0.0, vmax=max(float(max_depth.detach().cpu()), 1e-6))
    colors = cmap(norm(clipped.detach().cpu().numpy()))[:, :3]
    colors = torch.tensor(colors, dtype=torch.float32, device=depth.device)
    colors = colors.reshape(depth.shape[1], depth.shape[2], 3).permute(2, 0, 1)
    colors[:, ~valid.reshape(depth.shape[1], depth.shape[2])] = 1.0
    return colors


def add_camera_geometry(vis, cfg, k, all_w2cs):
    if not cfg.get("visualize_cams", False):
        return

    width = cfg["viz_w"]
    height = cfg["viz_h"]
    frustum_size = float(cfg.get("frustum_size", 0.045))
    cam_centers = []
    cmap = plt.get_cmap("cool")
    num_frames = max(len(all_w2cs), 1)

    for idx, pose in enumerate(all_w2cs):
        frustum = o3d.geometry.LineSet.create_camera_visualization(
            width, height, k, pose, frustum_size
        )
        frustum.paint_uniform_color(np.array(cmap(idx / num_frames)[:3]))
        vis.add_geometry(frustum)
        cam_centers.append(np.linalg.inv(pose)[:3, 3])

    if len(cam_centers) < 2:
        return

    colors = np.array([cmap(i / (len(cam_centers) - 1))[:3] for i in range(len(cam_centers) - 1)])
    lineset = make_lineset([np.array(cam_centers)], [colors], [1])[0]
    trajectory = o3d.geometry.LineSet()
    trajectory.points = lineset.points
    trajectory.colors = lineset.colors
    trajectory.lines = lineset.lines
    vis.add_geometry(trajectory)


def make_render_cfg(base_cfg, mode, show_silhouette):
    cfg = dict(base_cfg)
    cfg["render_mode"] = mode
    cfg["show_sil"] = show_silhouette
    return cfg


def render_for_viewer(w2c, k, color_data, depth_data, cfg, mask, device="cuda"):
    with torch.no_grad():
        masked_color_data = {key: value[mask] for key, value in color_data.items()}
        masked_depth_data = {key: value[mask] for key, value in depth_data.items()}

        cam = setup_camera(
            cfg["viz_w"],
            cfg["viz_h"],
            k,
            w2c,
            cfg["viz_near"],
            cfg["viz_far"],
            device=device,
        )
        white_bg_cam = Camera(
            image_height=cam.image_height,
            image_width=cam.image_width,
            tanfovx=cam.tanfovx,
            tanfovy=cam.tanfovy,
            bg=torch.tensor([1, 1, 1], dtype=torch.float32, device=device),
            scale_modifier=cam.scale_modifier,
            viewmatrix=cam.viewmatrix,
            projmatrix=cam.projmatrix,
            sh_degree=cam.sh_degree,
            campos=cam.campos,
            prefiltered=cam.prefiltered,
            debug=getattr(cam, "debug", False),
        )

        color, _, raw_depth = Renderer(raster_settings=white_bg_cam)(**masked_color_data)
        depth_sil, _, _ = Renderer(raster_settings=cam)(**masked_depth_data)
        fallback_depth = depth_sil[0, :, :].unsqueeze(0)
        silhouette = depth_sil[1, :, :].unsqueeze(0)
        depth = raw_depth if raw_depth is not None else fallback_depth
        return color, depth, silhouette


def render_points(w2c, k, scene_data, scene_depth_data, scene_semantic_data, cfg, mask):
    mode = cfg["render_mode"]
    if mode == "centers":
        pts = scene_data["means3D"][mask].contiguous().double().cpu().numpy()
        cols = scene_data["colors_precomp"][mask].contiguous().double().cpu().numpy()
        return o3d.utility.Vector3dVector(pts), o3d.utility.Vector3dVector(cols)

    if mode == "semantic_color" and scene_semantic_data is not None:
        color, depth, sil = render_for_viewer(w2c, k, scene_semantic_data, scene_depth_data, cfg, mask)
    else:
        color, depth, sil = render_for_viewer(w2c, k, scene_data, scene_depth_data, cfg, mask)

    if cfg.get("show_sil", False):
        color = (1.0 - sil).repeat(3, 1, 1)
    elif mode == "depth":
        color = colorize_depth(depth)

    return rgbd2pcd(color, depth, w2c, k, cfg)


def visualize(scene_path, cfg, command_queue):
    first_w2c, k = load_camera(cfg, scene_path)
    load_semantics = bool(cfg.get("load_semantics", False))
    scene_data, scene_depth_data, scene_semantic_data, all_w2cs, semantic_ids = load_scene_data(
        scene_path, first_w2c, k, load_semantics=load_semantics
    )

    render_mask = torch.ones(scene_data["means3D"].shape[0], dtype=torch.bool, device="cuda")
    render_mode = cfg["render_mode"]
    show_silhouette = bool(cfg.get("show_sil", False))
    point_size = float(cfg.get("view_scale", 2))

    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name="SGS-SLAM Gaussian Result Viewer",
        width=int(cfg["viz_w"] * cfg["view_scale"]),
        height=int(cfg["viz_h"] * cfg["view_scale"]),
        visible=True,
    )

    current_cfg = make_render_cfg(cfg, render_mode, show_silhouette)
    pts, cols = render_points(first_w2c, k, scene_data, scene_depth_data, scene_semantic_data, current_cfg, render_mask)
    pcd = o3d.geometry.PointCloud()
    pcd.points = pts
    pcd.colors = cols
    vis.add_geometry(pcd)
    add_camera_geometry(vis, cfg, k, all_w2cs)

    view_control = vis.get_view_control()
    cam_params = o3d.camera.PinholeCameraParameters()
    view_w2c = first_w2c.copy()
    if cfg.get("offset_first_viz_cam", True):
        view_w2c[:3, 3] = view_w2c[:3, 3] + np.array([0.0, 0.0, 0.5])

    view_k = k.copy() * cfg["view_scale"]
    view_k[2, 2] = 1
    cam_params.extrinsic = view_w2c
    cam_params.intrinsic.intrinsic_matrix = view_k
    cam_params.intrinsic.height = int(cfg["viz_h"] * cfg["view_scale"])
    cam_params.intrinsic.width = int(cfg["viz_w"] * cfg["view_scale"])
    view_control.convert_from_pinhole_camera_parameters(cam_params, allow_arbitrary=True)
    initial_cam_params = view_control.convert_to_pinhole_camera_parameters()

    render_options = vis.get_render_option()
    render_options.point_size = point_size
    render_options.light_on = False
    render_options.background_color = np.array([0.02, 0.02, 0.025])

    dirty = True
    set_camera = False
    last_render = 0.0
    min_frame_time = 1.0 / max(float(cfg.get("viz_fps", 8)), 1.0)

    while True:
        while not command_queue.empty():
            msg = command_queue.get()
            if msg["type"] == Command.CLOSE:
                vis.destroy_window()
                return
            if msg["type"] == Command.SET_MODE:
                next_mode = msg["mode"]
                if next_mode == "semantic_color" and scene_semantic_data is None:
                    next_mode = "color"
                render_mode = next_mode
                dirty = True
            elif msg["type"] == Command.SET_SILHOUETTE:
                show_silhouette = bool(msg["value"])
                dirty = True
            elif msg["type"] == Command.SET_POINT_SIZE:
                point_size = float(msg["value"])
                render_options.point_size = point_size
                dirty = True
            elif msg["type"] == Command.FILTER_SEMANTIC and semantic_ids is not None:
                selected = int(msg["semantic_id"])
                if msg["keep"]:
                    render_mask = semantic_ids.squeeze().long() == selected
                else:
                    render_mask = semantic_ids.squeeze().long() != selected
                dirty = True
            elif msg["type"] == Command.RESET_FILTER:
                render_mask = torch.ones(scene_data["means3D"].shape[0], dtype=torch.bool, device="cuda")
                dirty = True
            elif msg["type"] == Command.MOVE_CAMERA:
                cam_params = view_control.convert_to_pinhole_camera_parameters()
                cam_params.extrinsic = move_camera(
                    cam_params.extrinsic,
                    msg["axis"],
                    msg["amount"],
                )
                set_camera = True
                dirty = True
            elif msg["type"] == Command.ROTATE_CAMERA:
                cam_params = view_control.convert_to_pinhole_camera_parameters()
                cam_params.extrinsic = rotate_camera(
                    cam_params.extrinsic,
                    msg["axis"],
                    msg["degrees"],
                )
                set_camera = True
                dirty = True
            elif msg["type"] == Command.RESET_VIEW:
                cam_params = initial_cam_params
                set_camera = True
                dirty = True

        if set_camera:
            view_control.convert_from_pinhole_camera_parameters(cam_params, allow_arbitrary=True)
            set_camera = False

        now = time.time()
        if dirty and now - last_render >= min_frame_time:
            cam_params = view_control.convert_to_pinhole_camera_parameters()
            view_k = cam_params.intrinsic.intrinsic_matrix
            live_k = view_k / cfg["view_scale"]
            live_k[2, 2] = 1
            live_w2c = cam_params.extrinsic
            current_cfg = make_render_cfg(cfg, render_mode, show_silhouette)
            pts, cols = render_points(
                live_w2c,
                live_k,
                scene_data,
                scene_depth_data,
                scene_semantic_data,
                current_cfg,
                render_mask,
            )
            pcd.points = pts
            pcd.colors = cols
            vis.update_geometry(pcd)
            dirty = False
            last_render = now

        if not vis.poll_events():
            break
        vis.update_renderer()

    command_queue.put({"type": Command.CLOSE})
    vis.destroy_window()


class ControlPanel:
    def __init__(self, root, command_queue, scene_path, semantic_choices, default_mode):
        self.root = root
        self.command_queue = command_queue
        self.semantic_choices = semantic_choices
        self.root.title("Gaussian Viewer Controls")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        tk.Label(root, text=f"Scene: {scene_path}", anchor="w", wraplength=360, justify="left").pack(
            fill="x", padx=10, pady=(10, 6)
        )

        mode_frame = tk.LabelFrame(root, text="Render mode")
        mode_frame.pack(fill="x", padx=10, pady=6)
        self.mode = tk.StringVar(value=default_mode)
        for label, value in [
            ("RGB render", "color"),
            ("Depth", "depth"),
            ("Gaussian centers", "centers"),
            ("Semantic color", "semantic_color"),
        ]:
            tk.Radiobutton(
                mode_frame,
                text=label,
                value=value,
                variable=self.mode,
                command=self.set_mode,
            ).pack(anchor="w")

        options = tk.LabelFrame(root, text="Display")
        options.pack(fill="x", padx=10, pady=6)
        self.show_sil = tk.BooleanVar(value=False)
        tk.Checkbutton(
            options,
            text="Silhouette mask",
            variable=self.show_sil,
            command=lambda: self.command_queue.put(
                {"type": Command.SET_SILHOUETTE, "value": self.show_sil.get()}
            ),
        ).pack(anchor="w")
        tk.Label(options, text="Point size").pack(anchor="w")
        self.point_size = tk.DoubleVar(value=2.0)
        tk.Scale(
            options,
            from_=0.5,
            to=8.0,
            resolution=0.5,
            orient="horizontal",
            variable=self.point_size,
            command=lambda _value: self.command_queue.put(
                {"type": Command.SET_POINT_SIZE, "value": self.point_size.get()}
            ),
        ).pack(fill="x")

        semantic_frame = tk.LabelFrame(root, text="Semantic filter")
        semantic_frame.pack(fill="x", padx=10, pady=6)
        self.semantic_id = tk.StringVar(value=self.semantic_choices[0] if self.semantic_choices else "")
        if self.semantic_choices:
            tk.OptionMenu(semantic_frame, self.semantic_id, *self.semantic_choices).pack(fill="x", padx=4, pady=4)
        else:
            tk.Label(semantic_frame, text="No semantic ids in this result").pack(anchor="w")
        semantic_buttons = tk.Frame(semantic_frame)
        semantic_buttons.pack(fill="x")
        tk.Button(semantic_buttons, text="Keep ID", command=lambda: self.semantic_filter(True)).pack(
            side="left", expand=True, fill="x", padx=2, pady=4
        )
        tk.Button(semantic_buttons, text="Hide ID", command=lambda: self.semantic_filter(False)).pack(
            side="left", expand=True, fill="x", padx=2, pady=4
        )
        tk.Button(semantic_frame, text="Reset filter", command=lambda: self.command_queue.put({"type": Command.RESET_FILTER})).pack(
            fill="x", padx=2, pady=(0, 4)
        )

        camera = tk.LabelFrame(root, text="Camera nudge")
        camera.pack(fill="x", padx=10, pady=6)
        for label, axis in [("X", 0), ("Y", 1), ("Z", 2)]:
            row = tk.Frame(camera)
            row.pack(fill="x")
            tk.Label(row, text=label, width=3).pack(side="left")
            tk.Button(row, text="-", command=lambda a=axis: self.move(a, -0.15)).pack(side="left", expand=True, fill="x")
            tk.Button(row, text="+", command=lambda a=axis: self.move(a, 0.15)).pack(side="left", expand=True, fill="x")
        for label, axis in [("RX", 0), ("RY", 1), ("RZ", 2)]:
            row = tk.Frame(camera)
            row.pack(fill="x")
            tk.Label(row, text=label, width=3).pack(side="left")
            tk.Button(row, text="-", command=lambda a=axis: self.rotate(a, -2.5)).pack(side="left", expand=True, fill="x")
            tk.Button(row, text="+", command=lambda a=axis: self.rotate(a, 2.5)).pack(side="left", expand=True, fill="x")

        actions = tk.Frame(root)
        actions.pack(fill="x", padx=10, pady=(4, 10))
        tk.Button(actions, text="Reset view", command=lambda: self.command_queue.put({"type": Command.RESET_VIEW})).pack(
            side="left", expand=True, fill="x", padx=2
        )
        tk.Button(actions, text="Close", command=self.close).pack(side="left", expand=True, fill="x", padx=2)

    def set_mode(self):
        self.command_queue.put({"type": Command.SET_MODE, "mode": self.mode.get()})

    def semantic_filter(self, keep):
        if not self.semantic_id.get():
            return
        self.command_queue.put(
            {
                "type": Command.FILTER_SEMANTIC,
                "semantic_id": int(self.semantic_id.get()),
                "keep": keep,
            }
        )

    def move(self, axis, amount):
        self.command_queue.put({"type": Command.MOVE_CAMERA, "axis": axis, "amount": amount})

    def rotate(self, axis, degrees):
        self.command_queue.put({"type": Command.ROTATE_CAMERA, "axis": axis, "degrees": degrees})

    def close(self):
        self.command_queue.put({"type": Command.CLOSE})
        self.root.destroy()


def load_semantic_choices(scene_path, limit=200):
    params = np.load(scene_path, allow_pickle=True)
    if "semantic_ids" not in params.files:
        return []
    ids = np.unique(params["semantic_ids"].astype(np.int64))
    ids = ids[:limit]
    return [str(int(value)) for value in ids]


def build_config(args, experiment_config, scene_path):
    cfg = dict(experiment_config["viz"])
    cfg["render_mode"] = args.render_mode
    cfg["visualize_cams"] = args.visualize_cams or cfg.get("visualize_cams", False)
    cfg["viz_w"] = args.width or cfg.get("viz_w", 600)
    cfg["viz_h"] = args.height or cfg.get("viz_h", 340)
    cfg["view_scale"] = args.view_scale or cfg.get("view_scale", 2)
    cfg["viz_fps"] = args.fps
    params = np.load(scene_path, allow_pickle=True)
    cfg["load_semantics"] = "semantic_colors" in params.files
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Interactive SGS-SLAM Gaussian result viewer.")
    parser.add_argument(
        "experiment",
        nargs="?",
        default="configs/replica/slam_hf_quick.py",
        help="Experiment config. Defaults to the local Replica HF quick config.",
    )
    parser.add_argument("--scene-path", help="Direct path to params.npz.")
    parser.add_argument("--result-dir", help="Directory containing params.npz.")
    parser.add_argument("--latest", action="store_true", help="Open the newest experiments/**/params.npz.")
    parser.add_argument(
        "--render-mode",
        default="color",
        choices=["color", "depth", "centers", "semantic_color"],
    )
    parser.add_argument("--visualize-cams", action="store_true", help="Show camera frustums and trajectory.")
    parser.add_argument("--width", type=int, help="Render width.")
    parser.add_argument("--height", type=int, help="Render height.")
    parser.add_argument("--view-scale", type=float, help="Open3D window scale.")
    parser.add_argument("--fps", type=float, default=8.0, help="Max rerender rate while controls are changing.")
    args = parser.parse_args()

    experiment = SourceFileLoader(os.path.basename(args.experiment), args.experiment).load_module()
    seed_everything(seed=experiment.config.get("seed", 0))

    scene_path = resolve_scene_path(args, experiment.config)
    if not scene_path.exists():
        raise FileNotFoundError(f"Could not find reconstruction result: {scene_path}")

    cfg = build_config(args, experiment.config, scene_path)
    semantic_choices = load_semantic_choices(scene_path)
    command_queue = Queue()
    worker = Thread(target=visualize, args=(str(scene_path), cfg, command_queue), daemon=True)
    worker.start()

    root = tk.Tk()
    ControlPanel(root, command_queue, scene_path, semantic_choices, cfg["render_mode"])
    root.mainloop()
    worker.join(timeout=2.0)


if __name__ == "__main__":
    main()
