from copy import deepcopy

from configs.replica.slam import config as base_config


config = deepcopy(base_config)

config["workdir"] = "./experiments/Replica_HF_quick"
config["run_name"] = "room0_hf_quick"
config["use_wandb"] = False
config["report_global_progress_every"] = 20
config["eval_every"] = 5
config["save_checkpoints"] = False

config["tracking"]["num_iters"] = 5
config["mapping"]["num_iters"] = 8
config["mapping"]["pruning_dict"]["stop_after"] = 8
config["mapping"]["pruning_dict"]["prune_every"] = 8
config["mapping"]["use_gaussian_splatting_densification"] = False

config["data"]["basedir"] = "./data/Replica"
config["data"]["sequence"] = "room0"
config["data"]["desired_image_height"] = 240
config["data"]["desired_image_width"] = 320
config["data"]["start"] = 0
config["data"]["end"] = 10
config["data"]["stride"] = 1
config["data"]["num_frames"] = 10
config["data"]["load_semantics"] = True
config["data"]["num_semantic_classes"] = 150

config["viz"]["viz_w"] = 480
config["viz"]["viz_h"] = 360
config["viz"]["scene_name"] = config["data"]["sequence"]
config["viz"]["load_semantics"] = True
