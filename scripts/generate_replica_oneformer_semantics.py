import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor


def color_for_label(label_id):
    if label_id == 0:
        return np.array([0, 0, 0], dtype=np.uint8)
    label_id = int(label_id)
    return np.array(
        [
            (37 * label_id + 17) % 256,
            (67 * label_id + 29) % 256,
            (97 * label_id + 43) % 256,
        ],
        dtype=np.uint8,
    )


def semantic_to_color(semantic_map):
    semantic_np = semantic_map.cpu().numpy().astype(np.uint16)
    color = np.zeros((*semantic_np.shape, 3), dtype=np.uint8)
    for label_id in np.unique(semantic_np):
        color[semantic_np == label_id] = color_for_label(label_id)
    return semantic_np.astype(np.uint8), color


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", default="data/Replica/room0")
    parser.add_argument("--model", default="shi-labs/oneformer_ade20k_swin_tiny")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_frames", type=int, default=-1)
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    frames_dir = scene_dir / "frames"
    sem_id_dir = scene_dir / "semantic_ids"
    sem_color_dir = scene_dir / "semantic_colors"
    if sem_id_dir.exists():
        for path in sem_id_dir.glob("semantic_id*.png"):
            path.unlink()
    if sem_color_dir.exists():
        for path in sem_color_dir.glob("semantic_color*.png"):
            path.unlink()
    sem_id_dir.mkdir(parents=True, exist_ok=True)
    sem_color_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(frames_dir.glob("frame*.jpg"))
    if args.max_frames > 0:
        frame_paths = frame_paths[: args.max_frames]
    if not frame_paths:
        raise SystemExit(f"No frames found in {frames_dir}")

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    processor = OneFormerProcessor.from_pretrained(args.model)
    model = OneFormerForUniversalSegmentation.from_pretrained(args.model).to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    with (scene_dir / "semantic_labels_oneformer.json").open("w") as f:
        json.dump(
            {
                "model": args.model,
                "source": "predicted pseudo semantic labels",
                "id2label": id2label,
                "palette": {str(k): color_for_label(k).tolist() for k in id2label.keys()},
            },
            f,
            indent=2,
            sort_keys=True,
        )

    with torch.no_grad():
        for frame_path in tqdm(frame_paths, desc="OneFormer semantic prediction"):
            image = Image.open(frame_path).convert("RGB")
            inputs = processor(images=image, task_inputs=["semantic"], return_tensors="pt")
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            outputs = model(**inputs)
            semantic_map = processor.post_process_semantic_segmentation(
                outputs,
                target_sizes=[image.size[::-1]],
            )[0]
            semantic_id, semantic_color = semantic_to_color(semantic_map)
            stem_id = frame_path.stem.replace("frame", "")
            Image.fromarray(semantic_id).save(sem_id_dir / f"semantic_id{stem_id}.png")
            Image.fromarray(semantic_color).save(sem_color_dir / f"semantic_color{stem_id}.png")

    print(f"Generated semantics for {len(frame_paths)} frames in {scene_dir}")


if __name__ == "__main__":
    main()
