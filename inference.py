import argparse
import json
import os

from diffusers.utils import export_to_video
from omegaconf import OmegaConf

from motiongrounder import MotionGrounder

PROMPT_TYPES = ["caption", "subject", "scene"]


def benchmark_jobs(args):
    video_ids = args.video_ids or sorted(os.listdir(os.path.join(args.dataset_dir, "frames")))
    jobs = []
    for prompt_type in args.prompt_types:
        with open(os.path.join(args.dataset_dir, "prompts", f"{prompt_type}.json")) as f:
            prompts = json.load(f)
        for video_id in video_ids:
            jobs.append({
                "video": os.path.join(args.dataset_dir, "frames", video_id),
                "masks": os.path.join(args.dataset_dir, "masks", video_id),
                "prompt": prompts[video_id],
                "output": os.path.join(args.output_dir, prompt_type, video_id),
            })
    return jobs


def main():
    parser = argparse.ArgumentParser(description="MotionGrounder: grounded multi-object motion transfer.")
    parser.add_argument("--config", default="configs/motiongrounder.yaml")
    parser.add_argument("--output_dir", default="outputs/motiongrounder")
    parser.add_argument("--seed", type=int, default=None, help="overrides the config seed")

    parser.add_argument("--video", help="reference video: a folder of frames or an .mp4")
    parser.add_argument("--masks", help="folder with one sub-folder of masks per object: obj_1/, obj_2/, ...")
    parser.add_argument("--prompt", help='target prompt with object tags, e.g. "A <obj_1>tiger</obj_1> walks on snow."')

    parser.add_argument("--dataset_dir", default="MotionGrounder-Dataset")
    parser.add_argument("--video_ids", nargs="*", default=None, help="benchmark videos to run (default: all)")
    parser.add_argument("--prompt_types", nargs="*", default=PROMPT_TYPES, choices=PROMPT_TYPES)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    seed = config.seed if args.seed is None else args.seed

    if args.video or args.masks or args.prompt:
        if not (args.video and args.masks and args.prompt):
            parser.error("--video, --masks and --prompt must be given together")
        jobs = [{"video": args.video, "masks": args.masks, "prompt": args.prompt, "output": args.output_dir}]
    else:
        jobs = benchmark_jobs(args)

    model = MotionGrounder(config)
    for n, job in enumerate(jobs, 1):
        out_path = os.path.join(job["output"], "results.mp4")
        if os.path.exists(out_path):
            continue
        print(f"[{n}/{len(jobs)}] {job['video']}: {job['prompt']}")
        frames = model(job["video"], job["masks"], job["prompt"], seed=seed)
        os.makedirs(job["output"], exist_ok=True)
        export_to_video(frames, out_path, fps=8)


if __name__ == "__main__":
    main()
