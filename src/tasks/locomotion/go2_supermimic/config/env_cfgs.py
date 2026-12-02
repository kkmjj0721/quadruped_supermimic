# Copyright (c) 2026-2027 zh
"""内容：原地应用Go2粗糙地形、平地及播放模式配置。"""

from mjlab.envs import ManagerBasedRlEnvCfg

from src.config.go2.go2_reference_supermimic_config import Go2ReferenceCfg
from src.config.go2.go2_parkour_config import parkour_config

from ..go_supermimic_env_cfg import make_go2_supermimic_env_cfg


def resolve_go2_supermimic_cfg(
    go2_cfg: Go2ReferenceCfg, *, play: bool = False, terrain_mode: str | None = None,
) -> Go2ReferenceCfg:
    """原地覆盖任务参数，adapter与纯Tensor任务共享同一配置。"""
    cfg = go2_cfg
    if terrain_mode == "parkour" and cfg.terrain.mode != "parkour":
        cfg = parkour_config(cfg)
    if terrain_mode is not None:
        cfg.terrain.mode = terrain_mode
    if play:
        cfg.noise.add_noise = False
        cfg.terrain.curriculum = False
        cfg.teacher.exteroceptive_dropout = 0.0
        if cfg.terrain.mode == "parkour":
            for name in ("x", "y", "yaw"):
                cfg.reset.base_offset["pose_range"][name] = (0.0, 0.0)
    return cfg


def _make_env_cfg(play, go2_cfg, terrain_mode, terrain_map):
    go2_cfg = go2_cfg if go2_cfg is not None else Go2ReferenceCfg()
    cfg = resolve_go2_supermimic_cfg(go2_cfg, play=play, terrain_mode=terrain_mode)
    env_cfg = make_go2_supermimic_env_cfg(cfg, terrain_map=terrain_map)
    if play:
        # 播放持续运行，跌倒重置仍由adapter的任务终止判定负责。
        del env_cfg.terminations["time_out"]
    return env_cfg


def unitree_go2_rough_env_cfg(
    play: bool = False, *, go2_cfg: Go2ReferenceCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建保留完整固定连通地图的粗糙地形环境配置。"""
    return _make_env_cfg(play, go2_cfg, "rough", terrain_map)


def unitree_go2_flat_env_cfg(
    play: bool = False, *, go2_cfg: Go2ReferenceCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建平地配置，沿用同一套任务协议与名义控制参数。"""
    return _make_env_cfg(play, go2_cfg, "flat", terrain_map)


def unitree_go2_parkour_env_cfg(
    play: bool = False, *, go2_cfg: Go2ReferenceCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建资产布局驱动的二阶段 Parkour 环境配置。"""
    return _make_env_cfg(play, go2_cfg, "parkour", terrain_map)
