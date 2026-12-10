# Copyright (c) 2026-2027 zh
"""内容：实现 PROOF 深度学生在线 DAgger 蒸馏器、截断 BPTT 缓冲与 Muon+AdamW 分组优化。

参考来源：
    - proof-loco@2cc6875: proof_rl/algorithms/{proof_gate_distillation,vanilla_student_distillation}.py
    - z_rl@c91193a: z_rl/algorithms/distillation.py, z_rl/utils/opt.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from agents.supermimic.policy import ProofTeacherActor

from .config import STUDENT_MODEL_ID, ProofDistillAlgoCfg
from .models import ProofEquivariantRssmStudent


# ---------- 教师成对监督目标 ----------

@torch.no_grad()
def teacher_targets(
    teacher: ProofTeacherActor,
    obs_history: Tensor,
    heightmap: Tensor,
    exteroceptive_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """返回教师 2B 群投影动作 [B, 12] 与原／镜像两支高程潜变量 [B, 2, D_h]。"""
    actions, _ = teacher.action_and_velocity(obs_history, heightmap, exteroceptive_mask)
    mirrored_heightmap = heightmap.index_select(-1, teacher.heightmap_permutation)
    paired_heightmap = torch.cat((heightmap, mirrored_heightmap), dim=0)
    paired_mask = torch.cat((exteroceptive_mask, exteroceptive_mask), dim=0)
    height_2b = teacher.height_encoder(paired_heightmap).tanh() * paired_mask
    orig, mirr = height_2b.chunk(2, dim=0)
    return actions.detach(), torch.stack((orig, mirr), dim=1).detach()


# ---------- 优化器分组 ----------

class OptimizerGroup:
    """组合 Muon（2D 隐藏矩阵）与 AdamW（首尾层／卷积／循环／归一化／偏置），统一单优化器接口。"""

    def __init__(self, optimizers: list[torch.optim.Optimizer]):
        self.optimizers = optimizers

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    @property
    def lr(self) -> float:
        return float(self.optimizers[0].param_groups[0]["lr"])

    def set_lr(self, lr: float) -> None:
        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = lr

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, opt_state in zip(self.optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(opt_state)


def build_distill_optimizer(student: ProofEquivariantRssmStudent, cfg: ProofDistillAlgoCfg) -> OptimizerGroup:
    """参考 z_rl build_optimizer：仅对 MLP 内部 2D 隐藏权重启用 Muon，其余可训练参数走 AdamW。"""
    device_type = next(student.parameters()).device.type
    fused = device_type == "cuda"
    trainable = [p for p in student.parameters() if p.requires_grad]
    if not cfg.use_muon:
        return OptimizerGroup([torch.optim.AdamW(trainable, lr=cfg.learning_rate,
                                                 weight_decay=cfg.muon_adamw_weight_decay, fused=fused)])
    # 选取各 MLP 内部隐藏层 Linear.weight（排除首尾输入输出层）以及 depth_encoder.projector 隐藏投影矩阵。
    muon_ids: set[int] = set()
    for block, stride in ((student.prop_encoder, 3), (student.actor, 2),
                          (student.log_var_head, 2), (student.gate_head, 2)):
        linears = block.network[::stride]
        muon_ids.update(id(layer.weight) for layer in linears[1:-1])
    proj_linears = student.depth_encoder.projector[::2]
    muon_ids.update(id(layer.weight) for layer in proj_linears[:-1])
    muon_params = [p for p in trainable if id(p) in muon_ids]
    adamw_params = [p for p in trainable if id(p) not in muon_ids]
    return OptimizerGroup([
        torch.optim.Muon(muon_params, lr=cfg.learning_rate, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(adamw_params, lr=cfg.learning_rate, weight_decay=cfg.muon_adamw_weight_decay, fused=fused),
    ])


# ---------- 蒸馏 Rollout 缓冲 ----------

class DistillRolloutStorage:
    """时间优先 [T, N, ...] 固定容量 GPU 缓冲，供多 epoch 截断 BPTT 顺序回放。"""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_history_dim: int,
        image_shape: tuple[int, int, int],
        action_dim: int,
        height_latent_dim: int,
        device: torch.device,
        *,
        depth_fp16: bool = True,
    ):
        self.num_steps = num_steps
        self.num_envs = num_envs
        depth_dtype = torch.float16 if depth_fp16 else torch.float32
        self.obs_history = torch.zeros((num_steps, num_envs, obs_history_dim), dtype=torch.float32, device=device)
        self.depth_image = torch.zeros((num_steps, num_envs, *image_shape), dtype=depth_dtype, device=device)
        self.depth_valid_mask = torch.zeros((num_steps, num_envs, 1), dtype=torch.float32, device=device)
        self.teacher_actions = torch.zeros((num_steps, num_envs, action_dim), dtype=torch.float32, device=device)
        self.teacher_latent_2b = torch.zeros((num_steps, num_envs, 2, height_latent_dim), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_steps, num_envs, 1), dtype=torch.bool, device=device)
        self.step = 0

    def add(
        self,
        obs_history: Tensor,
        depth_image: Tensor,
        depth_valid_mask: Tensor,
        teacher_actions: Tensor,
        teacher_latent_2b: Tensor,
        dones: Tensor,
    ) -> None:
        idx = self.step
        self.obs_history[idx].copy_(obs_history)
        self.depth_image[idx].copy_(depth_image)
        self.depth_valid_mask[idx].copy_(depth_valid_mask)
        self.teacher_actions[idx].copy_(teacher_actions)
        self.teacher_latent_2b[idx].copy_(teacher_latent_2b)
        self.dones[idx].copy_(dones.reshape(-1, 1))
        self.step = idx + 1

    def clear(self) -> None:
        self.step = 0


# ---------- 在线 DAgger 蒸馏器 ----------

class ProofDistiller:
    """对齐 proof-loco@2cc6875：热身期教师控机＋冻结动作头，热身后在线 DAgger 联合蒸馏。"""

    def __init__(
        self,
        student: ProofEquivariantRssmStudent,
        teacher: ProofTeacherActor,
        storage: DistillRolloutStorage,
        cfg: ProofDistillAlgoCfg,
    ):
        self.student = student
        self.teacher = teacher.eval().requires_grad_(False)
        self.storage = storage
        self.cfg = cfg
        self.device = next(student.parameters()).device
        self.use_bf16 = bool(cfg.use_bf16 and self.device.type == "cuda")
        self.num_updates = 0

        if student.cfg.initialize_from_teacher:
            student.load_from_teacher(teacher)
        student.normalizer.requires_grad_(False)
        if student.cfg.frozen_prop_encoder:
            student.prop_encoder.requires_grad_(False)

        # 在冻结热身头之前注册优化器参数，保证热身结束解冻 actor 时复用同一优化器与动量状态。
        self.optimizer = build_distill_optimizer(student, cfg)
        if cfg.latent_warmup_iterations > 0:
            self._set_head_trainable(False)
        self.rollout_start_state = student.get_recurrent_state()

    def _set_head_trainable(self, trainable: bool) -> None:
        self.student.actor.requires_grad_(trainable)
        if not self.student.cfg.frozen_prop_encoder:
            self.student.prop_encoder.requires_grad_(trainable)

    @property
    def in_warmup(self) -> bool:
        return self.num_updates < self.cfg.latent_warmup_iterations

    @torch.no_grad()
    def act_and_record(
        self,
        obs_history: Tensor,
        heightmap: Tensor,
        depth_image: Tensor,
        depth_valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """推进学生隐状态并返回环境执行动作（热身期用教师动作，热身后用学生动作）。"""
        self.student.eval()
        student_actions = self.student(obs_history, depth_image)
        t_actions, t_latent_2b = teacher_targets(self.teacher, obs_history, heightmap, depth_valid_mask)
        exec_actions = t_actions if self.in_warmup else student_actions
        return exec_actions, t_actions, t_latent_2b

    def record_step(
        self,
        obs_history: Tensor,
        depth_image: Tensor,
        depth_valid_mask: Tensor,
        teacher_actions: Tensor,
        teacher_latent_2b: Tensor,
        dones: Tensor,
    ) -> None:
        self.storage.add(obs_history, depth_image, depth_valid_mask, teacher_actions, teacher_latent_2b, dones)
        self.student.reset(dones)

    def _compute_step_loss(
        self,
        actions: Tensor,
        ctx: dict[str, Tensor],
        teacher_actions: Tensor,
        teacher_latent_2b: Tensor,
        depth_valid_mask: Tensor,
        warmup: bool,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        mu, log_var, gate_logits, raw_gate, gate = ctx["mu"], ctx["log_var"], ctx["gate_logits"], ctx["raw_gate"], ctx["gate"]
        target_2b = torch.cat((teacher_latent_2b[:, 0], teacher_latent_2b[:, 1]), dim=0)
        gate_target_2b = torch.cat((depth_valid_mask, depth_valid_mask), dim=0)

        mu_loss = F.mse_loss(mu, target_2b)
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            nll_loss = (0.5 * (target_2b.float() - mu.detach().float()).square() * torch.exp(-log_var.float())
                        + 0.5 * log_var.float()).mean()
            gate_loss = F.binary_cross_entropy_with_logits(gate_logits.float(), gate_target_2b.float())

        total = (self.cfg.latent_loss_coef * mu_loss
                 + self.cfg.nll_loss_coef * nll_loss
                 + self.cfg.gate_loss_coef * gate_loss)
        metrics = {
            "loss/mu_latent": mu_loss,
            "loss/nll": nll_loss,
            "loss/gate": gate_loss,
            "distill/teacher_mask_mean": depth_valid_mask.mean(),
            "distill/raw_gate_mean": raw_gate.mean(),
            "distill/gate_open_mean": gate.mean(),
            "distill/log_var_mean": log_var.mean(),
        }
        if not warmup:
            behavior_loss = F.mse_loss(actions, teacher_actions)
            total = total + self.cfg.behavior_loss_coef * behavior_loss
            metrics["loss/behavior"] = behavior_loss
        metrics["loss/total"] = total
        return total, metrics

    def update(self) -> dict[str, float]:
        """在当前 rollout 序列上执行多 epoch 截断 BPTT 更新，并保持跨 rollout 隐状态连续。"""
        warmup = self.in_warmup
        if self.num_updates == self.cfg.latent_warmup_iterations and self.cfg.latent_warmup_iterations > 0:
            self._set_head_trainable(True)

        self.student.train()
        self.num_updates += 1
        metric_sums: dict[str, Tensor] = {}
        grad_norm_sum = torch.zeros((), device=self.device)
        grad_steps = 0
        cnt = 0
        acc_loss: Tensor | None = None
        steps = self.storage.step

        for _ in range(self.cfg.num_learning_epochs):
            self.student.reset(recurrent_state=self.rollout_start_state)
            self.student.detach_recurrent_state()
            for t in range(steps):
                obs_hist = self.storage.obs_history[t]
                depth = self.storage.depth_image[t].float()
                mask = self.storage.depth_valid_mask[t]
                t_act = self.storage.teacher_actions[t]
                t_lat = self.storage.teacher_latent_2b[t]
                dones = self.storage.dones[t]

                actions, ctx = self.student.forward_with_context(obs_hist, depth, use_bf16=self.use_bf16)
                step_loss, step_metrics = self._compute_step_loss(actions, ctx, t_act, t_lat, mask, warmup)
                acc_loss = step_loss if acc_loss is None else acc_loss + step_loss
                for key, value in step_metrics.items():
                    metric_sums[key] = value.detach().float() if key not in metric_sums else metric_sums[key] + value.detach().float()
                cnt += 1

                if cnt % self.cfg.gradient_length == 0:
                    self.optimizer.zero_grad(set_to_none=True)
                    acc_loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    self.student.detach_recurrent_state()
                    grad_norm_sum = grad_norm_sum + grad_norm.detach().float()
                    grad_steps += 1
                    acc_loss = None

                self.student.reset(dones)
                self.student.detach_recurrent_state(dones)

        # 保存本轮末步隐状态作为下一轮采集与 BPTT 的起点。
        self.rollout_start_state = self.student.get_recurrent_state()
        self.student.reset(recurrent_state=self.rollout_start_state)
        self.storage.clear()

        result = {key: (value / cnt).item() for key, value in metric_sums.items()}
        result["distill/grad_norm"] = (grad_norm_sum / grad_steps).item()
        result["distill/warmup"] = float(warmup)
        result["distill/learning_rate"] = self.optimizer.lr
        return result

    def state_dict(self) -> dict:
        return {
            "format": STUDENT_MODEL_ID,
            "student": self.student.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, checkpoint: dict, *, load_optimizer: bool = True) -> None:
        if checkpoint["format"] != STUDENT_MODEL_ID:
            raise ValueError(f"Incompatible PROOF depth student checkpoint format: {checkpoint['format']}")
        self.student.load_state_dict(checkpoint["student"], strict=True)
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.optimizer.set_lr(self.cfg.learning_rate)
            self.num_updates = int(checkpoint["num_updates"])
        if self.cfg.latent_warmup_iterations > 0:
            self._set_head_trainable(self.num_updates >= self.cfg.latent_warmup_iterations)
