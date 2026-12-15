<div align="center">

  <h1>
    <img src="assets/logo.svg" alt="MotionGrounder" width="520"><br>
    Grounded Multi-Object Motion Transfer<br>
    via Diffusion Transformer<br>
    NeurIPS 2026
  </h1>

  <h4 style="margin: 15px 0; color: #2c3e50;">
    🚀 A training-free DiT framework that transfers the motion of every object in a reference video and grounds each object caption to its object.
  </h4>

  [![ArXiv](https://img.shields.io/badge/arXiv-2604.00853-b31b1b.svg)](https://arxiv.org/abs/2604.00853)
  [![OpenReview](https://img.shields.io/badge/OpenReview-NeurIPS%202026-8c1b13.svg)](https://openreview.net/forum?id=LIXr6DYzVA)
  [![Project Page](https://img.shields.io/badge/Project-Page-green)](https://kaist-viclab.github.io/motiongrounder-site/)
  [![Dataset](https://img.shields.io/badge/Dataset-Google%20Drive-blue)](https://drive.google.com/file/d/1jBkU7AoOmeFdcYeSCzrK1cvcf_o0D5oK/view?usp=sharing)

</div>

<div align="center">
  <b>
    <a href="https://sateodoro.github.io">Samuel Teodoro</a><sup>1</sup>,
    <a href="https://therealchenyun.github.io">Yun Chen</a><sup>1</sup>,
    <a href="https://agusgun.github.io">Agus Gunawan</a><sup>1</sup>,
    <a href="https://sites.google.com/view/sooyekim">Soo Ye Kim</a><sup>2</sup>,
    <a href="https://sites.google.com/view/ozbro">Jihyong Oh</a><sup>3&dagger;</sup>,
    <a href="https://viclab.kaist.ac.kr/professor">Munchurl Kim</a><sup>1&dagger;</sup>
  </b>
  <br>
  <span style="font-size: 1em; color: #555;"><sup>1</sup>KAIST, <sup>2</sup>Adobe Research, <sup>3</sup>Chung-Ang University</span>
  <br>
  <span style="font-size: 0.9em; color: #777;"><sup>&dagger;</sup>Co-Corresponding Authors</span>
</div>

<br>

## 💿 Introduction

MotionGrounder transfers the motion of **multiple objects** from a reference video to a new video
described by a target caption, and keeps **each object caption on its own object**. You supply the
reference video, one mask per object, and a caption whose object phrases are tagged to those masks.

Two components do the work, both applied at inference time on CogVideoX-5B:

- **FMS** (Flow-based Motion Signal) turns optical flow of the reference video into patch
  trajectories and guides the attention-implied motion of the generated video towards them.
- **OCAL** (Object-Caption Alignment Loss) pulls the text-video attention of each object phrase
  inside its object's region and pushes it away from the rest of the frame.

No training or fine-tuning is needed: both losses optimize the video latent during the first
denoising steps.

<p align="center">
  <img src="assets/method_overview.png" alt="Overview of MotionGrounder" width="100%">
</p>

## 📑 Table of Contents

- [🔥 News](#-news)
- [🔧 Quick Start](#-quick-start)
- [🗂 Repository Layout](#-repository-layout)
- [📁 Data Format](#-data-format)
- [🚀 Inference](#-inference)
- [🩺 Troubleshooting](#-troubleshooting)
- [🚧 TODO](#-todo)
- [🙏 Acknowledgments](#-acknowledgments)
- [📜 License](#-license)
- [📮 Contact](#-contact)
- [📄 Citation](#-citation)

## 🔥 News

- **2026.11.27**: 🎉 We released the MotionGrounder inference code.
- **2026.11.20**: 📚 We released the **MotionGrounder benchmark**! Download it [here](https://drive.google.com/file/d/1jBkU7AoOmeFdcYeSCzrK1cvcf_o0D5oK/view?usp=sharing).
- **2026.11.19**: 📄 The camera-ready version is now on [arXiv](https://arxiv.org/abs/2604.00853).
- **2026.09.25**: 🎉 MotionGrounder was accepted to **NeurIPS 2026**!

## 🔧 Quick Start

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/KAIST-VICLab/MotionGrounder.git
    cd MotionGrounder
    ```

2.  **Install dependencies:**

    ```bash
    # 1. Create and activate a conda environment
    conda create -n motiongrounder python=3.10
    conda activate motiongrounder

    # 2. Install PyTorch (choose the build matching your CUDA)
    pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

    # 3. Install the remaining dependencies
    pip install -r requirements.txt
    ```

    These are downloaded automatically on the first run:

    | Model | Size | Used for |
    |---|---|---|
    | [CogVideoX-5B](https://huggingface.co/THUDM/CogVideoX-5b) | 21.5 GB | Video generation |
    | [GMFlow](https://github.com/haofeixu/gmflow) (`things`) | 19 MB | Optical flow of the reference video |

    By default they go to `~/.cache/huggingface` and `~/.cache/torch`. To store them somewhere else,
    set these before running:

    ```bash
    export HF_HOME=/path/to/huggingface    # CogVideoX-5B
    export TORCH_HOME=/path/to/torch       # GMFlow
    ```

3.  **Download the MotionGrounder benchmark:**

    ```bash
    python scripts/download_dataset.py
    ```

    This fetches `MotionGrounder_dataset.zip` (502 MB) and extracts it to
    `MotionGrounder/MotionGrounder-Dataset/`, which is where `inference.py` looks by default.
    The benchmark holds 52 videos of 24 frames with per-object masks and three target prompts
    each (*Caption*, *Subject*, *Scene*), 156 video-prompt pairs in total.

    Options: `--output_dir` extracts it somewhere else, `--keep_archive` keeps the zip, and `--force`
    downloads it again. If you move the benchmark, pass its path to `inference.py` with
    `--dataset_dir`.

    To download it by hand instead, grab
    [`MotionGrounder_dataset.zip`](https://drive.google.com/file/d/1jBkU7AoOmeFdcYeSCzrK1cvcf_o0D5oK/view?usp=sharing),
    unzip it in the repository root and rename `dataset/` to `MotionGrounder-Dataset/`.

## 🗂 Repository Layout

```bash
MotionGrounder/
├─ inference.py                      # Entry point: one video, or the whole benchmark
├─ configs/
│  └─ motiongrounder.yaml            # Paper settings for CogVideoX-5B
├─ motiongrounder/
│  ├─ pipeline.py                    # MotionGrounder: latent optimization with FMS + OCAL, then sampling
│  ├─ fms.py                         # Reference motion signal from GMFlow optical flow
│  ├─ attention.py                   # Attention processor, attention motion flow, text-video attention
│  └─ transformer.py                 # CogVideoX-5B transformer with the attention hooks
├─ scripts/
│  ├─ download_dataset.py            # Fetches and unpacks MotionGrounder-Dataset/
│  └─ run_inference.sh               # Full benchmark with paper defaults
├─ MotionGrounder-Dataset/           # Unzipped benchmark (see Quick Start step 3)
└─ requirements.txt
```

## 📁 Data Format

```bash
MotionGrounder-Dataset/
├─ frames/
│  └─ <video_id>/                    # 00000000.png ... 00000023.png, 720x480
├─ masks/
│  └─ <video_id>/
│     └─ obj_<k>/                    # one binary .png per frame for object k
├─ videos/<video_id>.mp4             # the same 24 frames as a video
├─ prompts/
│  ├─ caption.json                   # Caption prompt: describes the source video
│  ├─ subject.json                   # Subject prompt: new objects, source background kept
│  ├─ scene.json                     # Scene prompt: new objects in a new scene
│  └─ long_captions.json             # long captions the prompts were summarized from
├─ metadata.json                     # per-video source, object count, prompts and long caption
├─ metadata.csv                      # the main fields of metadata.json as a table
└─ README.md                         # how the benchmark was built
```

### Benchmark Statistics

- **Videos:** 52, each with 24 frames at 720x480
- **Video-prompt pairs:** 156 (three prompts per video)
- **Objects:** 110, with 2,640 masks
- **Sources:** YouTube-VOS 2019 (29), DAVIS 2017 (19), ConMo (4)

Videos by number of objects, as grouped in the paper:

- **1 object:** 21 videos
- **2 objects:** 16 videos
- **3 objects:** 10 videos
- **4 or more:** 5 videos (up to 8 objects)

### Prompt Format

Each prompt file maps a video id to its prompt. Every object phrase is wrapped in the tag of its
mask folder, so `<obj_k>` refers to `masks/<video_id>/obj_k/`:

```json
{"0d284ff4c2": "A <obj_1>owl with golden eyes</obj_1> with dark brown and white feather is perched on a mossy rock in a vast field."}
```

The three prompts of the `helicopter` video, for example:

| Type | Prompt |
|---|---|
| *Caption* | `A <obj_2>crew member</obj_2> is walking toward a <obj_1>helicopter</obj_1> on a helipad.` |
| *Subject* | `A <obj_2>soldier</obj_2> is walking toward a <obj_1>tank</obj_1> on a helipad.` |
| *Scene* | `A <obj_2>soldier</obj_2> is walking toward a <obj_1>tank</obj_1> in a desert battlefield.` |

When writing your own prompts:

- tag every object that has a mask folder, and no others
- give each object a different phrase, e.g. "brown dog" and "white dog"

### Using Your Own Video

Keep the layout above: one folder of frames (or an `.mp4`), one mask folder per object named
`obj_1`, `obj_2`, ..., and a prompt that tags each object with the same number. Before running,
check that:

- the video has at least 24 frames; only the first 24 are used
- each object has exactly 24 masks, one per frame used; extra masks are not cut off
- frames and masks are `.png` or `.jpg` files with a frame number in the name
- masks are white (255) on the object and black (0) elsewhere
- frames are 3:2, since they are resized to 720x480 without cropping

## 🚀 Inference

Run the whole benchmark (52 videos × 3 prompts) with the paper's settings:

```bash
sh scripts/run_inference.sh
```

To try a single benchmark video first:

```bash
python inference.py --video_ids helicopter --prompt_types subject
```

This turns the helicopter into a tank and the crew member into a soldier.

Each result gets its own folder:

```bash
outputs/motiongrounder/
└─ <prompt_type>/                    # caption, subject or scene
   └─ <video_id>/
      └─ results.mp4                 # 24 frames, 720x480, 8 fps
```

Finished videos are skipped, so an interrupted run can be resumed. To use several GPUs, start one
process per GPU with a different part of the benchmark, for example one prompt type each:

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py --prompt_types caption &
CUDA_VISIBLE_DEVICES=1 python inference.py --prompt_types subject &
CUDA_VISIBLE_DEVICES=2 python inference.py --prompt_types scene &
wait
```

One video takes about 8 minutes (493 s) and about 32 GB of GPU memory on an NVIDIA RTX A6000, not counting model loading. Results can differ slightly between runs even with the same seed, because some GPU operations are not deterministic.

Run a single video with your own prompt:

```bash
python inference.py \
  --video MotionGrounder-Dataset/frames/0d284ff4c2 \
  --masks MotionGrounder-Dataset/masks/0d284ff4c2 \
  --prompt "A <obj_1>white snowy owl</obj_1> is perched on a wooden fence at dusk." \
  --output_dir outputs/owl
```

The result is saved as `outputs/owl/results.mp4`. If that file already exists, the run is skipped,
so use a new `--output_dir` for each prompt or seed you try.

The reference video can also be an `.mp4`:

```bash
python inference.py \
  --video my_video.mp4 \
  --masks my_masks \
  --prompt "A <obj_1>tiger</obj_1> walks on snow." \
  --output_dir outputs/tiger
```

Useful arguments:

| Argument | Default | Meaning |
|---|---|---|
| `--video`, `--masks`, `--prompt` | none | Run your own video; all three are needed together |
| `--dataset_dir` | `MotionGrounder-Dataset` | Benchmark folder, used when `--video` is not given |
| `--output_dir` | `outputs/motiongrounder` | Where results are saved |
| `--video_ids` | all | Run only the listed benchmark videos |
| `--prompt_types` | `caption subject scene` | Benchmark prompt types to run |
| `--seed` | `42` | Random seed |
| `--config` | `configs/motiongrounder.yaml` | Settings file |

Main settings in `configs/motiongrounder.yaml`:

| Setting | Default | Meaning |
|---|---|---|
| `fms_blocks` | `[20]` | DiT block whose attention is guided by **FMS** |
| `ocal_blocks` | `[10]` | DiT block whose attention is guided by **OCAL** |
| `lambda_fms`, `lambda_ocal` | `1.25`, `1.0` | Loss weights |
| `fms_timestep_range`, `ocal_timestep_range` | `[50, 35]` | Guidance during the first 15 of 50 denoising steps |
| `optimization_steps` | `5` | Latent updates per guided step |
| `lr` | `[0.002, 0.001]` | Learning rate, decayed linearly over the guided steps |
| `guidance_scale` | `7` | Classifier-free guidance |
| `num_inference_steps` | `50` | Denoising steps |
| `temperature` | `2` | Sharpness of the attention maps used by both losses; higher is sharper |
| `injection_blocks` | `[0]` | DiT block that reuses the reference video's attention keys and values in guided steps |
| `negative_prompt` | see file | What to steer away from |
| `gradient_checkpointing` | `true` | Saves GPU memory at the cost of speed |

To change a setting, copy the file, edit the copy and pass it with `--config`:

```bash
cp configs/motiongrounder.yaml configs/custom.yaml
python inference.py --config configs/custom.yaml --output_dir outputs/custom
```

Use a new `--output_dir`, or videos that are already finished will be skipped.

To see what each loss does on its own, set the other one's weight to zero:

- **FMS only** (motion guidance): `lambda_ocal: 0`
- **OCAL only** (object grounding): `lambda_fms: 0`

## 🩺 Troubleshooting

- **Nothing is generated and there is no error**: `results.mp4` already exists in the output folder.
  Use a new `--output_dir`, or move the old result.
- **A shape or reshape error early in a run**: check that each object has exactly 24 masks and the
  video has at least 24 frames.
- **`--video, --masks and --prompt must be given together`**: your own video needs all three.
- **Out of GPU memory**: a run needs about 32 GB. Keep `gradient_checkpointing: true` and close other
  programs using the GPU.

## 🚧 TODO

- [x] Release paper.
- [x] Release the MotionGrounder benchmark.
- [x] Release inference code.
- [ ] Release evaluation code (OGS, MGS and the other metrics reported in the paper).

## 🙏 Acknowledgments

We thank the open-source community, in particular
[CogVideoX](https://github.com/THUDM/CogVideo),
[Diffusers](https://github.com/huggingface/diffusers),
[DiTFlow](https://github.com/ditflow/ditflow),
[FLATTEN](https://github.com/yrcong/flatten),
[GMFlow](https://github.com/haofeixu/gmflow) and
[PTLFlow](https://github.com/hmorimitsu/ptlflow),
whose work this implementation builds on.

## 📜 License

This project is licensed under the [Apache License 2.0](LICENSE). The CogVideoX-5B weights are
subject to their own [license](https://huggingface.co/THUDM/CogVideoX-5b).

## 📮 Contact

For any questions, please feel free to reach out to Samuel Teodoro
[@sateodoro](https://github.com/sateodoro), email: sateodoro@kaist.ac.kr

## 📄 Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{teodoro2026motiongrounder,
  title={MotionGrounder: Grounded Multi-Object Motion Transfer via Diffusion Transformer},
  author={Samuel Teodoro and Yun Chen and Agus Gunawan and Soo Ye Kim and Jihyong Oh and Munchurl Kim},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=LIXr6DYzVA}
}
```
