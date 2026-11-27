import numpy as np
import ptlflow
import torch
import torch.nn.functional as F
from ptlflow.utils.io_adapter import IOAdapter


def load_flow_model(device="cuda"):
    return ptlflow.get_model("gmflow", ckpt_path="things").to(device).eval()


@torch.no_grad()
def estimate_flows(flow_model, frames, height, width):
    """Optical flow between consecutive frames: (T-1, 2, height, width) in pixels."""
    io_adapter = IOAdapter(flow_model, (height, width))
    inputs = io_adapter.prepare_inputs(np.stack([np.array(f, dtype=np.uint8) for f in frames]))
    images = inputs["images"][0]
    pairs = torch.stack((images[:-1], images[1:]), dim=1).cuda()

    flows = []
    for i in range(pairs.shape[0]):
        inputs["images"] = pairs[i:i + 1]
        out = flow_model(inputs)
        flows.append(out["flows"][-1] if "flows" in out else out["flow"])
    return torch.cat(flows, dim=0)


def build_trajectories(flows):
    """Chain the rounded patch-level flows into trajectories (as in FLATTEN); every patch belongs to exactly one."""
    T = flows.shape[0] + 1
    H, W = flows.shape[2], flows.shape[3]

    next_point = {}
    for t in range(T - 1):
        for h in range(H):
            for w in range(W):
                x = h + int(flows[t, 1, h, w])
                y = w + int(flows[t, 0, h, w])
                if 0 <= x < H and 0 <= y < W:
                    next_point[(t, h, w)] = (t + 1, x, y)

    active, finished = [], []
    for t in range(T):
        unclaimed = {(t, i // W, i % W): True for i in range(H * W)}
        still_active = []
        for traj in active:
            if traj[-1] in next_point:
                p = next_point[traj[-1]]
                still_active.append(traj + [p])
                unclaimed[p] = False
            else:
                finished.append(traj)
        active = still_active + [[p] for p, free in unclaimed.items() if free]
    finished += active

    trajectories = [traj for traj in finished if len(traj) > 1]
    covered = set(p for traj in trajectories for p in traj)
    for p in set((t, x, y) for t in range(T) for x in range(H) for y in range(W)) - covered:
        trajectories.append([p])
    return trajectories, T, H, W


@torch.no_grad()
def reference_motion_signal(flow_model, frames, height, width, patches_h, patches_w, num_latent_frames):
    """Flow-based Motion Signal (FMS) of the reference video.

    Returns the patch displacements between every pair of latent frames, (T*T, H*W, 2),
    and a mask of the entries where both ends lie on the same trajectory, (T*T, H*W).
    """
    indices = np.linspace(0, len(frames) - 1, num_latent_frames, dtype=int)
    flows = estimate_flows(flow_model, [frames[i] for i in indices], height, width)

    flows[:, 0] = flows[:, 0] / width
    flows[:, 1] = flows[:, 1] / height
    flows = F.interpolate(flows.float(), size=(patches_h, patches_w))
    flows[:, 0] = flows[:, 0] * patches_w
    flows[:, 1] = flows[:, 1] * patches_h
    flows = torch.round(flows)

    trajectories, T, H, W = build_trajectories(flows)
    point_to_traj = {p: traj for traj in trajectories for p in traj}

    seqs, masks = [], []
    for t in range(T):
        for x in range(H):
            for y in range(W):
                traj = point_to_traj[(t, x, y)]
                start, end = traj[0][0], traj[-1][0]
                seqs.append([(0, 0, 0)] * start + traj + [(0, 0, 0)] * (T - end))
                masks.append([0] * start + [1] * len(traj) + [0] * (T - end))

    displacements = []
    valid = torch.ones((T * T, H * W), dtype=torch.bool, device="cuda")
    for t in range(T):
        cur_seqs = seqs[t * H * W:(t + 1) * H * W]
        cur_masks = masks[t * H * W:(t + 1) * H * W]
        x1 = torch.tensor([seq[t][2] for seq in cur_seqs])
        y1 = torch.tensor([seq[t][1] for seq in cur_seqs])
        for i in range(T):
            x2 = torch.tensor([seq[i][2] for seq in cur_seqs])
            y2 = torch.tensor([seq[i][1] for seq in cur_seqs])
            for j, mask in enumerate(cur_masks):
                if mask[t] == 0 or mask[i] == 0:
                    valid[t * T + i, j] = False
            displacements.append(torch.stack((x2 - x1, y2 - y1), dim=-1))

    return torch.stack(displacements, dim=0).float().cuda(), valid
