"""TRFE-Net encoder, ModelNet classifier, and direction regressor.

The paper specifies the data flow and not the channel widths. This file uses
K = 32 and 128-D local features. Q, K, and V are single-head. Those choices are
saved with every pretraining checkpoint so a later run can change them.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class PointMLP(nn.Module):
    """MLP(x) = ReLU(BN(conv1x1(x))), applied on the last dimension."""

    def __init__(self, channels: list[int]):
        super().__init__()
        blocks = []
        for in_ch, out_ch in zip(channels, channels[1:]):
            blocks.append(nn.Linear(in_ch, out_ch, bias=False))
            blocks.append(nn.BatchNorm1d(out_ch))
            blocks.append(nn.ReLU(inplace=False))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        for linear, norm, activation in zip(self.blocks[0::3], self.blocks[1::3], self.blocks[2::3]):
            features = linear(features)
            flat = features.reshape(-1, features.shape[-1])
            flat = activation(norm(flat))
            features = flat.reshape(features.shape)
        return features


def farthest_point_sample(xyz: torch.Tensor, count: int) -> torch.Tensor:
    batch, points, _ = xyz.shape
    centroids = torch.empty(batch, count, dtype=torch.long, device=xyz.device)
    closest = torch.full((batch, points), 1e10, device=xyz.device)
    chosen = torch.randint(0, points, (batch,), device=xyz.device)
    row = torch.arange(batch, device=xyz.device)
    for index in range(count):
        centroids[:, index] = chosen
        center = xyz[row, chosen].unsqueeze(1)
        distance = torch.sum((xyz - center) ** 2, dim=-1)
        closest = torch.minimum(closest, distance)
        chosen = torch.argmax(closest, dim=1)
    return centroids


def gather_points(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    batch = torch.arange(values.shape[0], device=values.device).view(-1, *([1] * (index.ndim - 1)))
    return values[batch.expand_as(index), index]


class SetAbstraction(nn.Module):
    """PointNet++ FPS + KNN grouping. Neighbors are taken from this layer's input."""

    def __init__(self, points: int, neighbors: int, in_channels: int, mlp_channels: list[int]):
        super().__init__()
        self.points = points
        self.neighbors = neighbors
        self.mlp = PointMLP([in_channels, *mlp_channels])

    def forward(self, xyz: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        center_index = farthest_point_sample(xyz, self.points)
        centers = gather_points(xyz, center_index)
        neighbor_index = torch.cdist(centers, xyz).topk(self.neighbors, largest=False).indices
        grouped_xyz = gather_points(xyz, neighbor_index) - centers.unsqueeze(2)
        grouped_features = gather_points(features, neighbor_index)
        grouped = torch.cat([grouped_xyz, grouped_features], dim=-1)
        pooled = self.mlp(grouped).max(dim=2).values
        return centers, pooled


class AttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.query = PointMLP([channels, channels])
        self.key = PointMLP([channels, channels])
        self.value = PointMLP([channels, channels])
        self.output = nn.Linear(channels, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        query = self.query(features)
        key = self.key(features)
        value = self.value(features)
        scale = math.sqrt(self.channels)
        weights = torch.softmax(query @ key.transpose(-1, -2) / scale, dim=-1)
        return self.output(weights @ value)


class Encoder(nn.Module):
    """Local PointNet++ features, four attention blocks, then a 1024-D global vector."""

    def __init__(self, neighbors: int = 32, local_channels: int = 128, global_channels: int = 1024):
        super().__init__()
        self.embed = PointMLP([6, 64, local_channels])
        self.level1 = SetAbstraction(512, neighbors, local_channels + 3, [64, local_channels])
        self.level2 = SetAbstraction(256, neighbors, local_channels + 3, [local_channels, local_channels])
        self.attention = nn.ModuleList(AttentionBlock(local_channels) for _ in range(4))
        self.fuse = PointMLP([local_channels * 5, 512, global_channels])
        self.out_channels = global_channels

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        xyz = points[..., :3]
        features = self.embed(points)
        xyz, features = self.level1(xyz, features)
        _, local = self.level2(xyz, features)
        attended = []
        hidden = local
        for block in self.attention:
            hidden = block(hidden)
            attended.append(hidden)
        fused = self.fuse(torch.cat([local, *attended], dim=-1))
        return fused.max(dim=1).values


class ClassificationHead(nn.Module):
    """DGCNN classification MLP. This is the ModelNet decoder discarded after pretraining."""

    def __init__(self, in_channels: int, classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Dropout(0.5),
            nn.Linear(256, classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def gram_schmidt(forward: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Map two direction vectors to a rotation whose columns are X, Y, Z."""
    x_axis = F.normalize(forward, dim=-1)
    y_axis = up - (up * x_axis).sum(dim=-1, keepdim=True) * x_axis
    y_axis = F.normalize(y_axis, dim=-1)
    z_axis = torch.cross(x_axis, y_axis, dim=-1)
    return torch.stack([x_axis, y_axis, z_axis], dim=-1)


class DirectionRegressor(nn.Module):
    """Fine-tuning decoder. It is not trained during ModelNet pretraining."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, 256),
            nn.ReLU(inplace=False),
            nn.Linear(256, 6),
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(features)
        forward, up = raw[:, :3], raw[:, 3:]
        return gram_schmidt(forward, up), forward, up


class TRFENet(nn.Module):
    def __init__(self, classes: int = 40, neighbors: int = 32, local_channels: int = 128, global_channels: int = 1024):
        super().__init__()
        self.encoder = Encoder(neighbors, local_channels, global_channels)
        self.classifier = ClassificationHead(global_channels, classes)
        self.regressor = DirectionRegressor(global_channels)

    def classify(self, points: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(points))

    def regress(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.regressor(self.encoder(points))


def vector_angle_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Equation (14): 2 * arccos of the dot product of normalized vectors."""
    predicted = F.normalize(predicted, dim=-1)
    target = F.normalize(target, dim=-1)
    cosine = (predicted * target).sum(dim=-1).clamp(-1 + 1e-6, 1 - 1e-6)
    return 2 * torch.acos(cosine)


def cross_direction_loss(up: torch.Tensor, forward_target: torch.Tensor) -> torch.Tensor:
    """Equation (15): 1 - sin of the angle between predicted up and target forward."""
    up = F.normalize(up, dim=-1)
    forward_target = F.normalize(forward_target, dim=-1)
    sine = torch.linalg.norm(torch.cross(up, forward_target, dim=-1), dim=-1).clamp(0, 1)
    return 1 - sine


def symmetry_regression_loss(
    forward: torch.Tensor,
    up: torch.Tensor,
    forward_target: torch.Tensor,
    up_target: torch.Tensor,
    symmetry: torch.Tensor,
    allow_forward_flip: torch.Tensor,
    allow_up_flip: torch.Tensor,
    cross_weight: float = 0.1,
) -> torch.Tensor:
    """Per-sample regression loss for symmetry types 1, 2, and 3.

    Type 2 takes the minimum joint loss over the sign patterns marked valid.
    A sign pattern is applied to the target, so the network is not rewarded for
    an inconsistent pair of flips.
    """
    direct = vector_angle_loss(forward, forward_target) + vector_angle_loss(up, up_target)
    candidates = [direct]
    patterns = ((True, False), (False, True), (True, True))
    for flip_forward, flip_up in patterns:
        target_x = -forward_target if flip_forward else forward_target
        target_y = -up_target if flip_up else up_target
        loss = vector_angle_loss(forward, target_x) + vector_angle_loss(up, target_y)
        allowed = torch.ones(forward.shape[0], dtype=torch.bool, device=forward.device)
        if flip_forward:
            allowed = allowed & allow_forward_flip
        if flip_up:
            allowed = allowed & allow_up_flip
        candidates.append(torch.where(allowed, loss, direct))
    flipped = torch.stack(candidates, dim=0).min(dim=0).values
    planar = vector_angle_loss(forward, forward_target) + cross_weight * cross_direction_loss(up, forward_target)
    symmetry = symmetry.to(forward.device)
    loss = torch.where(symmetry == 3, planar, direct)
    return torch.where(symmetry == 2, flipped, loss)
