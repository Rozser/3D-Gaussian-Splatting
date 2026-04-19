import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", default="voviktyl/Replica-SLAM")
    parser.add_argument("--scene", default="room0")
    parser.add_argument("--local_dir", default="raw_data/Replica-SLAM")
    parser.add_argument("--max_frames", type=int, default=-1, help="Download only the first N RGB-D frames.")
    parser.add_argument("--token", default=None, help="Optional Hugging Face token. Defaults to HF_TOKEN env var.")
    parser.add_argument("--max_workers", type=int, default=1, help="Lower values reduce Hugging Face rate-limit risk.")
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    if args.max_frames > 0:
        allow_patterns = [f"{args.scene}/traj.txt"]
        for frame_idx in range(args.max_frames):
            allow_patterns.extend(
                [
                    f"{args.scene}/results/frame{frame_idx:06d}.jpg",
                    f"{args.scene}/results/frame{frame_idx:06d}.png",
                    f"{args.scene}/results/depth{frame_idx:06d}.png",
                ]
            )
    else:
        allow_patterns = [
            f"{args.scene}/traj.txt",
            f"{args.scene}/results/*",
        ]

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        token=args.token or os.environ.get("HF_TOKEN"),
        max_workers=args.max_workers,
    )

    print(f"Downloaded {args.repo_id}:{args.scene} into {local_dir}")


if __name__ == "__main__":
    main()
