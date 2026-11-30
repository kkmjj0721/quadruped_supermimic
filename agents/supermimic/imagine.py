# Copyright (c) 2026-2027 zh
"""内容：编译可微想象单步与完整返回递推，保留末端价值导数及固定目标。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .compilation import compile_kernel
from .interfaces import TaskState, append_history


@dataclass
class ImaginedData:
    objective: Tensor
    rewards: Tensor
    failures: Tensor
    features: Tensor
    survival: Tensor
    discounted_reward: Tensor
    bootstrap: Tensor
    survivals: Tensor


class RelativeActionGradClip(torch.autograd.Function):
    """动作前向恒等；反向按行范数中位数裁剪，地板由完整想象批量决定。"""

    @staticmethod
    def forward(ctx, action, multiplier, floor):
        ctx.multiplier, ctx.floor = multiplier, floor
        return action

    @staticmethod
    def backward(ctx, gradient):
        norms = gradient.norm(dim=-1)
        threshold = ctx.multiplier * norms.median().clamp_min(ctx.floor)
        scale = (threshold / (norms + 1e-8)).clamp_max(1.)
        return gradient * scale.unsqueeze(-1), None, None


class Imagination:
    def __init__(self, task, actor, model, critic, event_head, config):
        self.task, self.actor, self.model, self.critic, self.config = task, actor, model, critic, config
        self.event_head = event_head
        self.step = (compile_kernel(self._step, config.compile_backend, fallback_random=False, emulate_precision_casts=False)
                     if config.compile_imagination else self._step)
        self._return_kernel = (compile_kernel(self._lambda_returns, config.compile_backend)
                               if config.compile_imagination else self._lambda_returns)

    def _step(self, state: TaskState, history: Tensor):
        heightmap = self.task.actor_heightmap(state)
        action = self.actor(history, heightmap, self.task.actor_mask(state))
        action = RelativeActionGradClip.apply(action, self.config.action_grad_clip_multiplier,
                                             1e-4 * (2048. / self.config.imag_batch))
        with torch.no_grad():
            features = self.task.privileged_from_heightmap(state, heightmap)
        inputs = self.task.model_input_from_heightmap(state, action, heightmap)
        predicted = self.model.predict_from_input(state, action, inputs)[0]
        event_probability = self.event_head(self.model.input_norm(inputs)).sigmoid()
        failure = self.task.imagined_failure(predicted, event_probability)
        reward = self.task.reward(state, action, predicted, failure)
        frame = self.task.observe(predicted, noisy=True)
        return predicted, append_history(history, frame), reward, failure, features

    def rollout(self, seed) -> ImaginedData:
        cfg = self.config
        state, history = seed.state, seed.history
        survival = torch.ones(history.shape[0], device=history.device)
        discounted = torch.zeros_like(survival)
        rewards, failures, features, survivals = [], [], [], []
        for step in range(cfg.horizon):
            survivals.append(survival)
            state, history, reward, failure, feature = self.step(state, history)
            discounted = discounted + cfg.gamma ** step * survival * reward
            survival = survival * (1 - failure)
            rewards.append(reward.detach())
            failures.append(failure.detach())
            features.append(feature.detach())
        endpoint = self.task.privileged(state)
        bootstrap = cfg.gamma ** cfg.horizon * survival * self.critic(endpoint)
        features.append(endpoint.detach())
        survivals.append(survival)
        return ImaginedData(discounted + bootstrap, torch.stack(rewards, dim=1), torch.stack(failures, dim=1),
                            torch.stack(features, dim=1), survival, discounted, bootstrap,
                            torch.stack(survivals, dim=1).detach())

    @torch.no_grad()
    def lambda_returns(self, data: ImaginedData) -> Tensor:
        return self._return_kernel(data)

    @torch.no_grad()
    def _lambda_returns(self, data: ImaginedData) -> Tensor:
        """固定价值快照；按参考对累计存活做比值，保留其低存活数值语义。"""
        values = self.critic(data.features)
        targets = torch.empty_like(data.rewards)
        tail = values[:, -1]
        for step in reversed(range(self.config.horizon)):
            continuation = data.survivals[:, step + 1] / data.survivals[:, step].clamp_min(1e-6)
            tail = data.rewards[:, step] + self.config.gamma * continuation * (
                (1 - self.config.lam) * values[:, step + 1] + self.config.lam * tail)
            targets[:, step] = tail
        return targets

