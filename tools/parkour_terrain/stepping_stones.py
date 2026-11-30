# Copyright (c) 2026-2027 zh
# Copyright (c) 2026 ETH Zurich
"""内容：按TGI的Stones-Everywhere公式生成与中央平台等宽的直线方桩带。

来源：terrain-grounded-imagination@a64911f，env/terrains.py；MIT许可见LICENSE_TGI。
"""

import numpy as np
import trimesh


def mesh_stepping_stones_terrain(difficulty, cfg):
    """保留来源全网格抽样顺序，只保留平台宽度内的完整方桩。"""
    level = int(np.floor(difficulty * cfg.num_levels))
    tile_seed = (cfg.seed * 6364136223846793005 + cfg.column * 1000003 + level * 10007) % 2**32
    rng = np.random.default_rng(np.random.RandomState(tile_seed).randint(2**31))
    floor = -rng.uniform(*cfg.floor_depth_range)
    virtual = rng.uniform() < cfg.virtual_share
    u = level / (cfg.num_levels - 1)
    side, gap, shift, height = [low + u * (high - low) for low, high in (
        cfg.stone_size_range, cfg.gap_range, cfg.shift_range, cfg.height_range,
    )]
    count = round(cfg.size[0] / (side + gap))
    pitch = cfg.size[0] / count
    scale = pitch / (side + gap)
    side, gap, shift = side * scale, gap * scale, shift * scale
    across = min(range(1 + (count + 1) % 2, count + 1, 2),
                 key=lambda n: abs(n * pitch - gap - cfg.platform_width))
    half = (across * pitch - gap) / 2
    first = (count - across) // 2
    last = first + across - 1
    cx, cy = np.asarray(cfg.size) / 2
    rectangles = [(cx - half, cx + half, cy - half, cy + half, floor, 0.),
                  (0., cfg.size[0], 0., cfg.size[1], floor - 0.1, floor)]
    for i in range(count):
        for j in range(count):
            if first <= i <= last and first <= j <= last:
                continue
            x = (i + 0.5) * pitch + rng.uniform(-shift, shift)
            y = (j + 0.5) * pitch + rng.uniform(-shift, shift)
            top = rng.uniform(-height, height)
            if not first <= j <= last:
                continue
            # 边排不作横移，使完整方桩外缘与出生平台严格等宽。
            if j == first or j == last:
                y = (j + 0.5) * pitch
            rectangles.append((x - side / 2, x + side / 2, y - side / 2, y + side / 2, floor, top))
    meshes = [trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0),
                                   trimesh.transformations.translation_matrix(
                                       ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)))
              for x0, x1, y0, y1, z0, z1 in rectangles]
    if virtual:
        meshes[1].metadata["virtual_floor"] = True
    return meshes, np.array([cx, cy, 0.])
