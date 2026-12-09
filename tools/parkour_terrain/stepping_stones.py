# Copyright (c) 2026-2027 zh
# Copyright (c) 2026 ETH Zurich
"""内容：按 Go2 尺度生成与中央平台等宽的深底直线或交错方桩带。

来源：terrain-grounded-imagination@a64911f，env/terrains.py；MIT许可见LICENSE_TGI。
"""

import numpy as np
import trimesh


def mesh_stepping_stones_terrain(difficulty, cfg):
    """纵向平台按名义节距取整并同奇偶居中，横向独立取至少目标宽度的最少排。"""
    level = int(np.floor(difficulty * cfg.num_levels))
    tile_seed = (cfg.seed * 6364136223846793005 + cfg.column * 1000003 + level * 10007) % 2**32
    rng = np.random.default_rng(np.random.RandomState(tile_seed).randint(2**31))
    floor = -rng.uniform(*cfg.floor_depth_range)
    u = level / (cfg.num_levels - 1)
    side, gap_x, gap_y, shift, height = [low + u * (high - low) for low, high in (
        cfg.stone_size_range, cfg.gap_x_range, cfg.gap_y_range, cfg.shift_range, cfg.height_range,
    )]
    count_x = round(cfg.size[0] / (side + gap_x))
    platform_cells = round(cfg.platform_width / (side + gap_x))
    platform_cells += (count_x - platform_cells) % 2
    pitch_x = cfg.size[0] / count_x
    scale = pitch_x / (side + gap_x)
    side, gap_x, gap_y, shift = side * scale, gap_x * scale, gap_y * scale, shift * scale
    pitch_y = side + gap_y
    across = int(np.ceil((cfg.platform_width + gap_y) / pitch_y))
    half_x, half_y = (platform_cells * pitch_x - gap_x) / 2, (across * pitch_y - gap_y) / 2
    first = (count_x - platform_cells) // 2
    last = first + platform_cells - 1
    cx, cy = np.asarray(cfg.size) / 2
    rectangles = [(cx - half_x, cx + half_x, cy - half_y, cy + half_y, floor, 0.),
                  (0., cfg.size[0], 0., cfg.size[1], floor - 0.1, floor)]
    for i in range(count_x):
        if first <= i <= last:
            continue
        for j in range(across):
            x = (i + 0.5) * pitch_x + rng.uniform(-shift, shift)
            if cfg.staggered:
                x += (0.25 if j % 2 else -0.25) * pitch_x
            y = cy + (j - (across - 1) / 2) * pitch_y
            # 边排不作横移，使完整方桩外缘与出生平台严格等宽。
            if 0 < j < across - 1:
                y += rng.uniform(-shift, shift)
            top = rng.uniform(-height, height)
            # 交错改变候选桩的占地区域；仅生成地块内且不占用中央平台的完整方桩。
            if cfg.staggered and not (
                side / 2 <= x <= cfg.size[0] - side / 2
                and (x + side / 2 <= cx - half_x or x - side / 2 >= cx + half_x)
            ):
                continue
            rectangles.append((x - side / 2, x + side / 2, y - side / 2, y + side / 2, floor, top))
    meshes = [trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0),
                                   trimesh.transformations.translation_matrix(
                                       ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)))
              for x0, x1, y0, y1, z0, z1 in rectangles]
    return meshes, np.array([cx, cy, 0.])
