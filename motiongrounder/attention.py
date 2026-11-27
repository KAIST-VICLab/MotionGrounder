from typing import Optional

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import apply_rotary_emb
from einops import rearrange

TEXT_SEQ_LENGTH = 226


class GuidanceAttnProcessor:
    """CogVideoX attention processor that can store (copy_kv) or reuse (inject_kv) the video queries, keys and values."""

    def __init__(self):
        self.inject_kv = False
        self.copy_kv = False
        self.query = None
        self.key = None
        self.value = None

    def clear(self):
        self.query = self.key = self.value = None

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        text_seq_length = encoder_hidden_states.size(1)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        batch_size = encoder_hidden_states.shape[0]

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if image_rotary_emb is not None:
            q_rope, k_rope = image_rotary_emb
            query[:, :, text_seq_length:] = apply_rotary_emb(query[:, :, text_seq_length:], q_rope)
            if not attn.is_cross_attention:
                key[:, :, text_seq_length:] = apply_rotary_emb(key[:, :, text_seq_length:], k_rope)

        if self.inject_kv:
            key[-1:, :, text_seq_length:] = self.key[-1:, :, text_seq_length:]
            value[-1:, :, text_seq_length:] = self.value[-1:, :, text_seq_length:]
        elif self.copy_kv:
            self.key = key[-1:]
            self.query = query[-1:]
            self.value = value[-1:]

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        encoder_hidden_states, hidden_states = hidden_states.split(
            [text_seq_length, hidden_states.size(1) - text_seq_length], dim=1
        )
        return hidden_states, encoder_hidden_states


def attention_motion_flow(q, k, h, w, nframes, temp):
    """Displacement field implied by the video-to-video attention, for every pair of latent frames."""
    scale = torch.sqrt(torch.tensor(q.shape[-1], dtype=q.dtype, device=q.device))
    attn = torch.matmul(q[-1, :, TEXT_SEQ_LENGTH:, :], k[-1, :, TEXT_SEQ_LENGTH:, :].transpose(-1, -2)) / scale
    attn = attn.mean(0)
    attn = rearrange(attn, "s (f hw) -> s f hw", f=nframes)
    attn = F.softmax(attn * temp, dim=-1)
    attn = rearrange(attn, "(f1 s1) f2 s2 -> f1 f2 s1 s2", f1=nframes, f2=nframes, s1=h * w, s2=h * w)

    y_coords, x_coords = torch.meshgrid(torch.arange(h, device=q.device), torch.arange(w, device=q.device), indexing="ij")
    relative_x = x_coords.flatten().unsqueeze(0) - x_coords.flatten().unsqueeze(1)
    relative_y = y_coords.flatten().unsqueeze(0) - y_coords.flatten().unsqueeze(1)

    flows = []
    for frame_i in range(nframes):
        for frame_j in range(nframes):
            a = attn[frame_i, frame_j]
            flows.append(torch.stack([(relative_x * a).sum(dim=1), (relative_y * a).sum(dim=1)], dim=-1))
    return torch.stack(flows, dim=0)


def text_video_attention(q, k, nframes, temp):
    """Text-to-video attention (softmax over video tokens per frame) and video-to-text attention (softmax over text tokens)."""
    scale = torch.sqrt(torch.tensor(q.shape[-1], dtype=q.dtype, device=q.device))

    t2v = torch.matmul(q[-1, :, :TEXT_SEQ_LENGTH, :], k[-1, :, TEXT_SEQ_LENGTH:, :].transpose(-1, -2)) / scale
    t2v = t2v.mean(0, keepdim=True)
    t2v = rearrange(t2v, "hd s (f hw) -> hd s f hw", f=nframes)
    t2v = F.softmax(t2v * temp, dim=-1)
    t2v = rearrange(t2v, "hd s f hw -> hd s (f hw)")

    v2t = torch.matmul(q[-1, :, TEXT_SEQ_LENGTH:, :], k[-1, :, :TEXT_SEQ_LENGTH, :].transpose(-1, -2)) / scale
    v2t = v2t.mean(0, keepdim=True)
    v2t = rearrange(v2t, "hd (f hw) s -> hd f hw s", f=nframes)
    v2t = F.softmax(v2t * temp, dim=-2)
    v2t = rearrange(v2t, "hd f hw s -> hd (f hw) s")

    return t2v, v2t
