import gc
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline
from PIL import Image
from torch.amp import GradScaler
from torchvision.io import read_video
from torchvision.transforms import ToPILImage
from tqdm import tqdm

from .attention import GuidanceAttnProcessor, attention_motion_flow, text_video_attention
from .fms import load_flow_model, reference_motion_signal
from .transformer import ControlledTransformer, prepare_rotary_positional_embeddings

OBJECT_TAG = re.compile(r"<obj_(\d+)>(.*?)</obj_\d+>")


def image_files(folder):
    paths = list(Path(folder).glob("*.png")) + list(Path(folder).glob("*.jpg"))
    return sorted(paths, key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))


def parse_prompt(tagged_prompt):
    """'A <obj_1>dog</obj_1> ...' -> ('A dog ...', ['dog'])."""
    objects = {int(i): phrase for i, phrase in OBJECT_TAG.findall(tagged_prompt)}
    return re.sub(r"</?obj_\d+>", "", tagged_prompt), [objects[i] for i in sorted(objects)]


def guidance_timesteps(timesteps, timestep_range):
    start, end = timestep_range
    t_start = max(len(timesteps) - min(start, len(timesteps)), 0)
    return timesteps[t_start:-end] if end > 0 else timesteps[t_start:]


def clean_memory():
    for _ in range(2):
        torch.cuda.empty_cache()
        gc.collect()


def _pass_through(*args, **kwargs):
    if len(args) == 0:
        return kwargs["hidden_states"], kwargs["encoder_hidden_states"]
    if len(args) < 2:
        return args[0]
    return args[0], args[1]


class MotionGrounder:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16

        self.pipe = CogVideoXPipeline.from_pretrained(config.model, torch_dtype=self.dtype).to("cuda")
        self.pipe.scheduler = CogVideoXDPMScheduler.from_config(self.pipe.scheduler.config, timestep_spacing="trailing")

        transformer = ControlledTransformer(**self.pipe.transformer.config)
        transformer.load_state_dict(self.pipe.transformer.state_dict())
        self.pipe.transformer = transformer.to(device=self.device, dtype=self.dtype)
        if config.gradient_checkpointing:
            self.pipe.transformer.enable_gradient_checkpointing()

        self.pipe.enable_model_cpu_offload()
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()

        self.vae = self.pipe.vae
        self.transformer = self.pipe.transformer
        self.scheduler = self.pipe.scheduler

        self.resolution = (config.width, config.height)
        self.video_length = config.video_length
        self.temporal_factor = self.pipe.vae_scale_factor_temporal
        self.latent_num_frames = (self.video_length - 1) // self.temporal_factor + 1
        self.latent_height = config.height // self.pipe.vae_scale_factor_spatial
        self.latent_width = config.width // self.pipe.vae_scale_factor_spatial
        self.patch_size = self.transformer.config.patch_size
        self.patches_height = self.latent_height // self.patch_size
        self.patches_width = self.latent_width // self.patch_size

        self.transformer.rope = prepare_rotary_positional_embeddings(
            config.height, config.width, self.latent_num_frames, self.pipe.vae_scale_factor_spatial,
            self.patch_size, self.transformer.config.attention_head_dim, self.device,
        )
        for block in self.transformer.transformer_blocks:
            block.attn1.set_processor(GuidanceAttnProcessor())

        self.flow_model = load_flow_model(self.device)

    def processor(self, block_id):
        return self.transformer.transformer_blocks[block_id].attn1.processor

    # Inputs

    @torch.no_grad()
    def load_frames(self, video_path):
        if str(video_path).endswith(".mp4"):
            video = read_video(str(video_path), pts_unit="sec")[0].permute(0, 3, 1, 2).cuda() / 255
            frames = [ToPILImage()(video[i]).resize(self.resolution) for i in range(video.shape[0])]
        else:
            frames = [Image.open(p).resize(self.resolution).convert("RGB") for p in image_files(video_path)]
        return frames[:self.video_length]

    @torch.no_grad()
    def load_masks(self, masks_path):
        """Object masks at patch resolution, (num_objects, F, 1, h, w); folders obj_1, obj_2, ... follow the prompt tags."""
        size = (self.patches_width, self.patches_height)
        masks = []
        for obj_dir in sorted(Path(masks_path).iterdir(), key=lambda p: int(p.name.split("_")[-1])):
            obj = [np.array(Image.open(p).resize(size, Image.NEAREST).convert("L")) // 255 for p in image_files(obj_dir)]
            obj = torch.stack([torch.from_numpy(m.astype(np.uint8)) for m in obj], dim=0).float()
            masks.append(obj.unsqueeze(1).unsqueeze(0))
        return torch.cat(masks, dim=0).to(self.device)

    @torch.no_grad()
    def token_ids(self, prompt, phrases):
        full = list(self.pipe.tokenizer(prompt, return_tensors="pt").input_ids[0])
        ids = []
        for phrase in dict.fromkeys(phrases):
            sub = list(self.pipe.tokenizer(phrase, return_tensors="pt", add_special_tokens=False).input_ids[0])
            for i in range(len(full) - len(sub) + 1):
                if full[i:i + len(sub)] == sub:
                    ids.append(list(range(i, i + len(sub))))
        return ids

    @torch.no_grad()
    def prepare(self, video_path, masks_path, tagged_prompt, seed):
        cfg = self.config
        prompt, phrases = parse_prompt(tagged_prompt)
        torch.manual_seed(seed)
        self.generator = torch.Generator(device="cuda").manual_seed(seed)

        self.scheduler.set_timesteps(cfg.num_inference_steps, device="cuda")
        self.timesteps = self.scheduler.timesteps
        self.fms_schedule = guidance_timesteps(self.timesteps, cfg.fms_timestep_range)
        self.ocal_schedule = guidance_timesteps(self.timesteps, cfg.ocal_timestep_range)
        num_steps = max(r[0] - r[1] + 1 for r in (cfg.fms_timestep_range, cfg.ocal_timestep_range))
        self.lr_range = np.linspace(cfg.lr[0], cfg.lr[1], num_steps)

        prompt_embeds, negative_embeds = self.pipe.encode_prompt(
            prompt, device=self.device, num_videos_per_prompt=1,
            do_classifier_free_guidance=True, negative_prompt=cfg.negative_prompt,
        )
        self.prompt_embeds = torch.cat([negative_embeds, prompt_embeds], dim=0)

        self.masks = self.load_masks(masks_path)
        self.mask_ids = self.token_ids(prompt, phrases)

        self.init_latents = self.pipe.prepare_latents(
            1, self.transformer.config.in_channels, self.video_length, cfg.height, cfg.width,
            prompt_embeds.dtype, self.device, self.generator,
        )
        self.extra_step_kwargs = self.pipe.prepare_extra_step_kwargs(self.generator, 0)

        frames = self.load_frames(video_path)
        video = self.pipe.video_processor.preprocess_video(frames).to(self.dtype).to("cuda")
        self.motion_latent = (self.vae.config.scaling_factor * self.vae.encode(video)[0].sample()).permute(0, 2, 1, 3, 4)

        self.ref_flow, self.ref_valid = reference_motion_signal(
            self.flow_model, frames, cfg.height, cfg.width,
            self.patches_height, self.patches_width, self.latent_num_frames,
        )

    # Losses

    def _forward(self, x, t):
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            self.transformer(
                hidden_states=x,
                encoder_hidden_states=self.prompt_embeds[1:2],
                timestep=t.expand(x.shape[0]).to("cuda"),
                return_dict=False,
            )

    def fms_loss(self):
        cfg = self.config
        loss = 0
        for block_id in cfg.fms_blocks:
            proc = self.processor(block_id)
            flow = attention_motion_flow(proc.query, proc.key, self.patches_height, self.patches_width,
                                         self.latent_num_frames, cfg.temperature)
            loss += F.mse_loss(self.ref_flow[self.ref_valid], flow[self.ref_valid])
        return loss / max(len(cfg.fms_blocks), 1)

    def ocal_loss(self):
        cfg = self.config
        F_, T_, r = self.video_length, self.latent_num_frames, self.temporal_factor
        loss = 0
        for block_id in cfg.ocal_blocks:
            proc = self.processor(block_id)
            t2v_attn, v2t_attn = text_video_attention(proc.query, proc.key, self.latent_num_frames, cfg.temperature)

            for mask, ids in zip(self.masks, self.mask_ids):
                m = mask.clone().squeeze().reshape(F_, -1).unsqueeze(0)
                m_latent = m.reshape(1, T_, r, -1).any(dim=2).int().repeat_interleave(r, dim=1)

                t2v = t2v_attn[:, ids, :].squeeze(0)
                t2v = t2v.reshape(t2v.shape[0], T_, -1).repeat_interleave(r, dim=1)
                v2t = v2t_attn[:, :, ids].transpose(-1, -2).squeeze(0)
                v2t = v2t.reshape(v2t.shape[0], T_, -1).repeat_interleave(r, dim=1)

                t2v_in, t2v_out = (t2v * m).sum(dim=-1), (t2v * (1. - m_latent)).sum(dim=-1)
                v2t_in, v2t_out = (v2t * m).sum(dim=-1), (v2t * (1. - m_latent)).sum(dim=-1)

                size_weight = 1 - mask.sum() / torch.ones_like(mask).sum()
                loss += size_weight * (
                    F.mse_loss(torch.ones_like(t2v_in), t2v_in)
                    + F.mse_loss(torch.zeros_like(t2v_out), t2v_out)
                    + F.mse_loss(torch.ones_like(v2t_in), v2t_in)
                    + F.mse_loss(torch.zeros_like(v2t_out), v2t_out)
                )
        loss /= len(self.masks)
        return loss / max(len(cfg.ocal_blocks), 1)

    def loss(self, x, t):
        cfg = self.config
        self._forward(x, t)
        fms = self.fms_loss() if t in self.fms_schedule else 0
        ocal = self.ocal_loss() if t in self.ocal_schedule else 0
        for block_id in list(cfg.fms_blocks) + list(cfg.ocal_blocks):
            self.processor(block_id).clear()
        return cfg.lambda_fms * fms + cfg.lambda_ocal * ocal

    # Sampling

    def _skip_late_blocks(self, skip):
        """During optimization only blocks up to the last guided block are needed."""
        last = max(list(self.config.fms_blocks) + list(self.config.ocal_blocks))
        modules = [b for i, b in enumerate(self.transformer.transformer_blocks) if i > last]
        for module in modules + [self.transformer.norm_out, self.transformer.norm_final]:
            if skip:
                module.original_forward = module.forward
                module.forward = _pass_through
            elif hasattr(module, "original_forward"):
                module.forward = module.original_forward

    def optimize_latent(self, x, i, t):
        for block_id in list(self.config.fms_blocks) + list(self.config.ocal_blocks):
            self.processor(block_id).inject_kv = False
            self.processor(block_id).copy_kv = True

        self._skip_late_blocks(True)
        x = x.clone().detach().to(dtype=torch.float32).requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=self.lr_range[i])
        scaler = GradScaler()
        for _ in range(self.config.optimization_steps):
            optimizer.zero_grad()
            loss = self.loss(x, t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        self._skip_late_blocks(False)
        return x.detach()

    @torch.no_grad()
    def denoise_step(self, latents, i, old_pred_original_sample):
        t = self.timesteps[i]
        latent_input = self.scheduler.scale_model_input(latents, t)
        ts = t.expand(latent_input.shape[0]).to("cuda")

        noise_text = self.transformer(hidden_states=latent_input, encoder_hidden_states=self.prompt_embeds[1:2],
                                      timestep=ts, return_dict=False)[0].float()
        noise_uncond = self.transformer(hidden_states=latent_input, encoder_hidden_states=self.prompt_embeds[:1],
                                        timestep=ts, return_dict=False)[0].float()

        n = self.config.num_inference_steps
        guidance_scale = 1 + self.config.guidance_scale * (1 - math.cos(math.pi * ((n - t.item()) / n) ** 5.0)) / 2
        noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)

        latents, old_pred_original_sample = self.scheduler.step(
            noise_pred, old_pred_original_sample, t,
            self.timesteps[i - 1] if i > 0 else None, latents,
            **self.extra_step_kwargs, return_dict=False,
        )
        return latents.to(self.prompt_embeds.dtype), old_pred_original_sample

    @torch.no_grad()
    @torch.autocast(device_type="cuda")
    def sample(self):
        clean_memory()
        latents = self.init_latents
        x0_prev = None

        for i, t in enumerate(tqdm(self.timesteps, desc="Sampling")):
            guided = t in self.fms_schedule or t in self.ocal_schedule

            for block_id in self.config.injection_blocks:
                self.processor(block_id).inject_kv = False
                self.processor(block_id).copy_kv = True

            if guided:
                noisy = self.scheduler.add_noise(self.motion_latent, self.init_latents, t)
                noisy = self.scheduler.scale_model_input(noisy, t)
                with torch.autocast(device_type="cuda", dtype=self.dtype):
                    self.transformer(hidden_states=noisy, encoder_hidden_states=self.prompt_embeds[1:2],
                                     timestep=t.expand(noisy.shape[0]).to("cuda"), return_dict=False)
                for block_id in self.config.injection_blocks:
                    self.processor(block_id).inject_kv = True
                    self.processor(block_id).copy_kv = False

                with torch.enable_grad():
                    latents = self.optimize_latent(latents, i, t)

            latents, x0_prev = self.denoise_step(latents, i, x0_prev)

        frames = self.pipe.decode_latents(latents)
        return self.pipe.video_processor.postprocess_video(video=frames, output_type="pil")[0]

    def __call__(self, video_path, masks_path, tagged_prompt, seed=42):
        self.prepare(video_path, masks_path, tagged_prompt, seed)
        return self.sample()
