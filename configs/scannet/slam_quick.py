from copy import deepcopy

from configs.scannet.slam import config as base_config


config = deepcopy(base_config)

config["workdir"] = "./experiments/ScanNet_quick"
config["run_name"] = "scene0000_00_quick"
config["use_wandb"] = False
config["report_global_progress_every"] = 20
config["eval_every"] = 5
config["save_checkpoints"] = False

config["mapping_window_size"] = 6
config["tracking"]["num_iters"] = 5
config["mapping"]["num_iters"] = 8
config["mapping"]["pruning_dict"]["stop_after"] = 8
config["mapping"]["pruning_dict"]["prune_every"] = 8
config["mapping"]["use_gaussian_splatting_densification"] = False

config["data"]["sequence"] = "scene0000_00"
config["data"]["desired_image_height"] = 240
config["data"]["desired_image_width"] = 320
config["data"]["start"] = 0
config["data"]["end"] = 20
config["data"]["stride"] = 2
config["data"]["num_frames"] = 10
config["data"]["load_semantics"] = True

config["viz"]["viz_w"] = 480
config["viz"]["viz_h"] = 360
config["viz"]["scene_name"] = config["data"]["sequence"]
config["viz"]["load_semantics"] = True
