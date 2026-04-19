from copy import deepcopy

from configs.replica.slam import config as base_config


config = deepcopy(base_config)

config["workdir"] = "./experiments/Replica_quick"
config["run_name"] = "room0_quick"
config["use_wandb"] = False
config["report_global_progress_every"] = 20
config["eval_every"] = 5
config["save_checkpoints"] = False

config["tracking"]["num_iters"] = 5
config["mapping"]["num_iters"] = 8
config["mapping"]["pruning_dict"]["stop_after"] = 8
config["mapping"]["pruning_dict"]["prune_every"] = 8
config["mapping"]["use_gaussian_splatting_densification"] = False

config["data"]["desired_image_height"] = 340
config["data"]["desired_image_width"] = 600
config["data"]["num_frames"] = 10
config["data"]["end"] = 10

config["viz"]["viz_w"] = 600
config["viz"]["viz_h"] = 340
