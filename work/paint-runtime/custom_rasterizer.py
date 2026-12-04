"""CPU rasterizer for Hunyuan Paint's hard visibility and barycentric renderer."""
import math
import numpy as np
from numba import njit
import torch


@njit(cache=True)
def _rasterize(vertices, faces, height, width):
    indices = np.zeros((height, width), dtype=np.int32)
    weights = np.zeros((height, width, 3), dtype=np.float32)
    depths = np.full((height, width), np.inf, dtype=np.float32)
    for index in range(len(faces)):
        i, j, k = faces[index]
        ax, ay, az, aw = vertices[i]
        bx, by, bz, bw = vertices[j]
        cx, cy, cz, cw = vertices[k]
        den = (by-cy)*(ax-cx) + (cx-bx)*(ay-cy)
        if abs(den) < 1e-10:
            continue
        x_start = max(0, math.ceil(min(ax, bx, cx)))
        x_stop = min(width - 1, math.floor(max(ax, bx, cx)))
        y_start = max(0, math.ceil(min(ay, by, cy)))
        y_stop = min(height - 1, math.floor(max(ay, by, cy)))
        for y in range(y_start, y_stop + 1):
            for x in range(x_start, x_stop + 1):
                u = ((by-cy)*(x-cx) + (cx-bx)*(y-cy)) / den
                v = ((cy-ay)*(x-cx) + (ax-cx)*(y-cy)) / den
                w = 1 - u - v
                if min(u, v, w) < -1e-7:
                    continue
                depth = u*az + v*bz + w*cz
                if depth >= depths[y, x]:
                    continue
                depths[y, x] = depth
                indices[y, x] = index + 1
                u, v, w = u*aw, v*bw, w*cw
                scale = 1 / (u + v + w)
                weights[y, x, 0] = u * scale
                weights[y, x, 1] = v * scale
                weights[y, x, 2] = w * scale
    return indices, weights


def rasterize(pos, tri, resolution):
    height, width = map(int, resolution)
    vertices = pos[0].detach().float().cpu().numpy().copy()
    vertices[:, 3] = 1 / vertices[:, 3]
    vertices[:, :3] *= vertices[:, 3:4]
    vertices[:, 0] = (vertices[:, 0] * .5 + .5) * (width - 1)
    vertices[:, 1] = (vertices[:, 1] * .5 + .5) * (height - 1)
    indices, weights = _rasterize(vertices, tri.cpu().numpy(), height, width)
    return torch.from_numpy(indices).to(pos.device), torch.from_numpy(weights).to(pos.device)


def interpolate(col, findices, barycentric, tri):
    index = (findices.long() - 1).clamp_min(0)
    colors = col[0, tri.long()[index]]
    return (barycentric[..., None] * colors).sum(dim=-2)[None]
