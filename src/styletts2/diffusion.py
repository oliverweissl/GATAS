"""Style diffusion of StyleTTS2: samples a style vector for a text (yl4579/StyleTTS2, MIT license)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, features, num_heads, head_features):
        super().__init__()
        self.num_heads, self.scale = num_heads, head_features ** -0.5
        mid_features = num_heads * head_features
        self.norm = nn.LayerNorm(features)
        self.norm_context = nn.LayerNorm(features)
        self.to_q = nn.Linear(features, mid_features, bias=False)
        self.to_kv = nn.Linear(features, mid_features * 2, bias=False)
        self.attention = nn.ModuleDict({"to_out": nn.Linear(mid_features, features)})

    def forward(self, x):
        q, (k, v) = self.to_q(self.norm(x)), self.to_kv(self.norm_context(x)).chunk(2, dim=-1)
        q, k, v = (t.unflatten(-1, (self.num_heads, -1)).transpose(1, 2) for t in (q, k, v))
        weights = (torch.einsum("... n d, ... m d -> ... n m", q, k) * self.scale).softmax(dim=-1)
        out = torch.einsum("... n m, ... m d -> ... n d", weights, v)
        return self.attention["to_out"](out.transpose(1, 2).flatten(-2))


class TransformerBlock(nn.Module):
    def __init__(self, features, num_heads, head_features, multiplier):
        super().__init__()
        self.attention = SelfAttention(features, num_heads, head_features)
        self.feed_forward = nn.Sequential(nn.Linear(features, features * multiplier), nn.GELU(), nn.Linear(features * multiplier, features))

    def forward(self, x):
        x = self.attention(x) + x
        return self.feed_forward(x) + x


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(dim // 2))

    def forward(self, t):
        t = t[:, None]
        frequencies = t * self.weights[None, :] * 2 * math.pi
        return torch.cat((t, frequencies.sin(), frequencies.cos()), dim=-1)


class StyleDiffusion(nn.Module):
    """Denoising transformer conditioned on the PL-BERT text embedding, with the ADPM2 sampler (Karras et al. 2022)."""

    SIGMA_MIN, SIGMA_MAX, RHO = 1e-4, 3.0, 9.0
    SIGMA_DATA = 0.45731624995853165  # standard deviation of the style vectors in training

    def __init__(self, channels, context_features, num_layers=3, num_heads=8, head_features=64, multiplier=2):
        super().__init__()
        features = channels + context_features
        self.blocks = nn.ModuleList(TransformerBlock(features, num_heads, head_features, multiplier) for _ in range(num_layers))
        self.to_out = nn.Sequential(nn.Identity(), nn.Conv1d(features, channels, kernel_size=1))
        self.to_mapping = nn.Sequential(nn.Linear(features, features), nn.GELU(), nn.Linear(features, features), nn.GELU())
        self.to_time = nn.Sequential(nn.Sequential(TimeEmbedding(channels), nn.Linear(channels + 1, features)), nn.GELU())

    def network(self, x, time, embedding):  # x: [batch, 1, channels], embedding: [batch, phonemes, context_features]
        mapping = self.to_mapping(self.to_time(time)).unsqueeze(1)
        x = torch.cat([x.expand(-1, embedding.size(1), -1), embedding], dim=-1)
        for block in self.blocks:
            x = block(x + mapping)
        return self.to_out(x.mean(dim=1, keepdim=True).transpose(1, 2)).transpose(1, 2)

    def denoise(self, x, sigma, embedding):
        sigmas = torch.full((x.shape[0],), float(sigma), device=x.device)
        time, sigmas, data = torch.log(sigmas) * 0.25, sigmas[:, None, None], self.SIGMA_DATA
        c_skip = (data ** 2) / (sigmas ** 2 + data ** 2)
        c_out = sigmas * data * (data ** 2 + sigmas ** 2) ** -0.5
        c_in = (sigmas ** 2 + data ** 2) ** -0.5
        return c_skip * x + c_out * self.network(c_in * x, time, embedding)

    def sample(self, noise, embedding, num_steps):
        steps = torch.arange(num_steps, device=noise.device, dtype=torch.float32)
        low, high = self.SIGMA_MIN ** (1 / self.RHO), self.SIGMA_MAX ** (1 / self.RHO)
        sigmas = F.pad((high + (steps / (num_steps - 1)) * (low - high)) ** self.RHO, pad=(0, 1), value=0.0)

        x = sigmas[0] * noise
        for sigma, sigma_next in zip(sigmas[:num_steps - 1], sigmas[1:]):
            sigma_up = math.sqrt(sigma_next ** 2 * (sigma ** 2 - sigma_next ** 2) / sigma ** 2)
            sigma_down = math.sqrt(sigma_next ** 2 - sigma_up ** 2)
            sigma_mid = (sigma + sigma_down) / 2
            slope = (x - self.denoise(x, sigma, embedding)) / sigma
            x_mid = x + slope * (sigma_mid - sigma)
            slope_mid = (x_mid - self.denoise(x_mid, sigma_mid, embedding)) / sigma_mid
            x = x + slope_mid * (sigma_down - sigma) + torch.randn_like(x) * sigma_up
        return x
