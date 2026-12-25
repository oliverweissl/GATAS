"""StyleTTS2 networks used at inference: text encoder, prosody predictor and iSTFTNet decoder (yl4579/StyleTTS2, MIT license)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import get_window
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# -- shared blocks ---------------------------------------------------------------------------------------------------

class LinearNorm(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear_layer = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.linear_layer(x)


class LayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = F.layer_norm(x.transpose(1, -1), self.gamma.shape, self.gamma, self.beta, 1e-5)
        return x.transpose(1, -1)


class AdaIN1d(nn.Module):
    def __init__(self, style_dim, num_features):
        super().__init__()
        self.norm = nn.InstanceNorm1d(num_features, affine=False)
        self.fc = nn.Linear(style_dim, num_features * 2)

    def forward(self, x, s):
        gamma, beta = self.fc(s).unsqueeze(-1).chunk(2, dim=1)
        return (1 + gamma) * self.norm(x) + beta


class AdaLayerNorm(nn.Module):
    def __init__(self, style_dim, channels):
        super().__init__()
        self.channels = channels
        self.fc = nn.Linear(style_dim, channels * 2)

    def forward(self, x, s):  # x: [batch, time, channels]
        gamma, beta = self.fc(s).unsqueeze(1).chunk(2, dim=-1)
        return (1 + gamma) * F.layer_norm(x, (self.channels,), eps=1e-5) + beta


class AdainResBlk1d(nn.Module):
    """Residual convolution block conditioned on a style vector, optionally upsampling the time axis by 2."""

    def __init__(self, dim_in, dim_out, style_dim, upsample=False):
        super().__init__()
        self.upsample = upsample
        self.conv1 = weight_norm(nn.Conv1d(dim_in, dim_out, 3, 1, 1))
        self.conv2 = weight_norm(nn.Conv1d(dim_out, dim_out, 3, 1, 1))
        self.norm1 = AdaIN1d(style_dim, dim_in)
        self.norm2 = AdaIN1d(style_dim, dim_out)
        self.conv1x1 = weight_norm(nn.Conv1d(dim_in, dim_out, 1, bias=False)) if dim_in != dim_out else nn.Identity()
        self.pool = weight_norm(nn.ConvTranspose1d(dim_in, dim_in, kernel_size=3, stride=2, groups=dim_in, padding=1,
                                                   output_padding=1)) if upsample else nn.Identity()

    def forward(self, x, s):
        shortcut = self.conv1x1(F.interpolate(x, scale_factor=2, mode="nearest") if self.upsample else x)
        x = self.conv1(self.pool(F.leaky_relu(self.norm1(x, s), 0.2)))
        x = self.conv2(F.leaky_relu(self.norm2(x, s), 0.2))
        return (x + shortcut) / math.sqrt(2)


def run_lstm(lstm, x, lengths):  # x: [batch, time, channels]
    lstm.flatten_parameters()
    x, _ = lstm(pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False))
    return pad_packed_sequence(x, batch_first=True)[0]


# -- text encoder and prosody predictor ------------------------------------------------------------------------------

class TextEncoder(nn.Module):
    def __init__(self, channels, kernel_size, depth, n_symbols):
        super().__init__()
        self.embedding = nn.Embedding(n_symbols, channels)
        self.cnn = nn.ModuleList(
            nn.Sequential(weight_norm(nn.Conv1d(channels, channels, kernel_size, padding=(kernel_size - 1) // 2)),
                          LayerNorm(channels), nn.LeakyReLU(0.2))
            for _ in range(depth))
        self.lstm = nn.LSTM(channels, channels // 2, 1, batch_first=True, bidirectional=True)

    def forward(self, tokens, lengths, mask):
        mask = mask.unsqueeze(1)
        x = self.embedding(tokens).transpose(1, 2).masked_fill(mask, 0.0)  # [batch, channels, time]
        for block in self.cnn:
            x = block(x).masked_fill(mask, 0.0)
        return run_lstm(self.lstm, x.transpose(1, 2), lengths).transpose(1, 2).masked_fill(mask, 0.0)


class DurationEncoder(nn.Module):
    def __init__(self, style_dim, channels, n_layers):
        super().__init__()
        self.lstms = nn.ModuleList()
        for _ in range(n_layers):
            self.lstms.append(nn.LSTM(channels + style_dim, channels // 2, 1, batch_first=True, bidirectional=True))
            self.lstms.append(AdaLayerNorm(style_dim, channels))

    def forward(self, x, style, lengths, mask):  # x: [batch, channels, time] -> [batch, time, channels + style_dim]
        def append_style(h):
            return torch.cat([h, style.unsqueeze(1).expand(-1, h.shape[1], -1)], dim=-1).masked_fill(mask.unsqueeze(-1), 0.0)

        x = append_style(x.transpose(1, 2))
        for lstm, norm in zip(self.lstms[::2], self.lstms[1::2]):
            x = append_style(norm(run_lstm(lstm, x, lengths), style))
        return x


class ProsodyPredictor(nn.Module):
    """Phoneme durations (text_encoder, lstm, duration_proj) and per-frame pitch and energy (pitch_and_energy)."""

    def __init__(self, style_dim, channels, n_layers, max_dur):
        super().__init__()
        self.text_encoder = DurationEncoder(style_dim, channels, n_layers)
        self.lstm = nn.LSTM(channels + style_dim, channels // 2, 1, batch_first=True, bidirectional=True)
        self.duration_proj = LinearNorm(channels, max_dur)
        self.shared = nn.LSTM(channels + style_dim, channels // 2, 1, batch_first=True, bidirectional=True)

        def blocks():
            return nn.ModuleList([AdainResBlk1d(channels, channels, style_dim),
                                  AdainResBlk1d(channels, channels // 2, style_dim, upsample=True),
                                  AdainResBlk1d(channels // 2, channels // 2, style_dim)])
        self.F0, self.F0_proj = blocks(), nn.Conv1d(channels // 2, 1, 1)
        self.N, self.N_proj = blocks(), nn.Conv1d(channels // 2, 1, 1)

    def pitch_and_energy(self, x, s):  # x: [batch, channels + style_dim, frames]
        shared = self.shared(x.transpose(1, 2))[0].transpose(1, 2)
        f0 = energy = shared
        for block in self.F0:
            f0 = block(f0, s)
        for block in self.N:
            energy = block(energy, s)
        return self.F0_proj(f0).squeeze(1), self.N_proj(energy).squeeze(1)


# -- iSTFTNet decoder ------------------------------------------------------------------------------------------------

SAMPLE_RATE = 24_000
N_FFT, HOP = 20, 5
UPSAMPLE_RATES, UPSAMPLE_KERNELS, UPSAMPLE_CHANNELS = (10, 6), (20, 12), 512
RESBLOCK_KERNELS = (3, 7, 11)


class SnakeResBlock(nn.Module):
    def __init__(self, channels, kernel_size, style_dim):
        super().__init__()

        def conv(dilation):
            return weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=dilation * (kernel_size - 1) // 2))
        self.convs1 = nn.ModuleList(conv(d) for d in (1, 3, 5))
        self.convs2 = nn.ModuleList(conv(1) for _ in range(3))
        self.adain1 = nn.ModuleList(AdaIN1d(style_dim, channels) for _ in range(3))
        self.adain2 = nn.ModuleList(AdaIN1d(style_dim, channels) for _ in range(3))
        self.alpha1 = nn.ParameterList(nn.Parameter(torch.ones(1, channels, 1)) for _ in range(3))
        self.alpha2 = nn.ParameterList(nn.Parameter(torch.ones(1, channels, 1)) for _ in range(3))

    @staticmethod
    def snake(x, alpha):
        return x + (1 / alpha) * (torch.sin(alpha * x) ** 2)

    def forward(self, x, s):
        for c1, c2, n1, n2, a1, a2 in zip(self.convs1, self.convs2, self.adain1, self.adain2, self.alpha1, self.alpha2):
            h = c1(self.snake(n1(x, s), a1))
            x = c2(self.snake(n2(h, s), a2)) + x
        return x


class HarmonicSource(nn.Module):
    """Excitation signal: harmonics of the pitch in voiced regions, noise elsewhere."""

    HARMONICS = 9  # fundamental and 8 overtones
    SINE_AMP, NOISE_STD, VOICED_THRESHOLD = 0.1, 0.003, 10

    def __init__(self, upsample_scale):
        super().__init__()
        self.upsample_scale = upsample_scale
        self.l_linear = nn.Linear(self.HARMONICS, 1)

    def forward(self, f0):  # [batch, samples, 1]
        steps = (f0 * torch.arange(1, self.HARMONICS + 1, device=f0.device, dtype=torch.float32) / SAMPLE_RATE) % 1
        initial_phase = torch.rand(f0.shape[0], self.HARMONICS, device=f0.device)
        initial_phase[:, 0] = 0
        steps[:, 0, :] = steps[:, 0, :] + initial_phase
        # accumulate the phase at frame rate and interpolate back to sample rate
        steps = F.interpolate(steps.transpose(1, 2), scale_factor=1 / self.upsample_scale, mode="linear").transpose(1, 2)
        phase = torch.cumsum(steps, dim=1) * 2 * np.pi
        phase = F.interpolate(phase.transpose(1, 2) * self.upsample_scale, scale_factor=self.upsample_scale, mode="linear").transpose(1, 2)
        sines = torch.sin(phase) * self.SINE_AMP

        voiced = (f0 > self.VOICED_THRESHOLD).float()
        noise = (voiced * self.NOISE_STD + (1 - voiced) * self.SINE_AMP / 3) * torch.randn_like(sines)
        source = torch.tanh(self.l_linear(sines * voiced + noise))
        torch.randn_like(voiced)  # unused noise branch of the original code, drawn to keep its random stream
        return source


class SourceGenerator(nn.Module):
    """Upsamples the decoder features to an STFT, guided by the harmonic source, and inverts it to a waveform."""

    def __init__(self, style_dim):
        super().__init__()
        scale = int(np.prod(UPSAMPLE_RATES)) * HOP
        self.m_source = HarmonicSource(scale)
        self.f0_upsamp = nn.Upsample(scale_factor=scale)
        self.ups, self.resblocks, self.noise_convs, self.noise_res = (nn.ModuleList() for _ in range(4))
        for i, (rate, kernel) in enumerate(zip(UPSAMPLE_RATES, UPSAMPLE_KERNELS)):
            channels = UPSAMPLE_CHANNELS // 2 ** (i + 1)
            self.ups.append(weight_norm(nn.ConvTranspose1d(2 * channels, channels, kernel, rate, padding=(kernel - rate) // 2)))
            self.resblocks.extend(SnakeResBlock(channels, k, style_dim) for k in RESBLOCK_KERNELS)
        c0, c1, stride = UPSAMPLE_CHANNELS // 2, UPSAMPLE_CHANNELS // 4, UPSAMPLE_RATES[1]
        self.noise_convs.append(nn.Conv1d(N_FFT + 2, c0, kernel_size=stride * 2, stride=stride, padding=(stride + 1) // 2))
        self.noise_convs.append(nn.Conv1d(N_FFT + 2, c1, kernel_size=1))
        self.noise_res.append(SnakeResBlock(c0, 7, style_dim))
        self.noise_res.append(SnakeResBlock(c1, 11, style_dim))
        self.conv_post = weight_norm(nn.Conv1d(c1, N_FFT + 2, 7, padding=3))
        self.register_buffer("window", torch.from_numpy(get_window("hann", N_FFT, fftbins=True).astype(np.float32)), persistent=False)

    def forward(self, x, s, f0):
        source = self.m_source(self.f0_upsamp(f0[:, None]).transpose(1, 2)).squeeze(-1)
        stft = torch.stft(source, N_FFT, HOP, N_FFT, window=self.window, return_complex=True)
        harmonics = torch.cat([torch.abs(stft), torch.angle(stft)], dim=1)

        for i in range(len(self.ups)):
            x = self.ups[i](F.leaky_relu(x, 0.1))
            if i == len(self.ups) - 1:
                x = F.pad(x, (1, 0), mode="reflect")
            x = x + self.noise_res[i](self.noise_convs[i](harmonics), s)
            n = len(RESBLOCK_KERNELS)
            x = sum(block(x, s) for block in self.resblocks[i * n:(i + 1) * n]) / n
        x = self.conv_post(F.leaky_relu(x))
        magnitude, phase = torch.exp(x[:, :N_FFT // 2 + 1]), torch.sin(x[:, N_FFT // 2 + 1:])
        return torch.istft(magnitude * torch.exp(phase * 1j), N_FFT, HOP, N_FFT, window=self.window)


class Decoder(nn.Module):
    """Aligned text features, pitch, energy and style vector -> 24 kHz waveform [batch, samples]."""

    def __init__(self, dim_in, style_dim):
        super().__init__()
        self.encode = AdainResBlk1d(dim_in + 2, 1024, style_dim)
        self.decode = nn.ModuleList([AdainResBlk1d(1024 + 2 + 64, 1024, style_dim) for _ in range(3)]
                                    + [AdainResBlk1d(1024 + 2 + 64, 512, style_dim, upsample=True)])
        self.F0_conv = weight_norm(nn.Conv1d(1, 1, kernel_size=3, stride=2, padding=1))
        self.N_conv = weight_norm(nn.Conv1d(1, 1, kernel_size=3, stride=2, padding=1))
        self.asr_res = nn.Sequential(weight_norm(nn.Conv1d(512, 64, kernel_size=1)))
        self.generator = SourceGenerator(style_dim)

    def forward(self, text, f0_curve, energy, s):
        f0, energy = self.F0_conv(f0_curve.unsqueeze(1)), self.N_conv(energy.unsqueeze(1))
        x = self.encode(torch.cat([text, f0, energy], dim=1), s)
        residual = self.asr_res(text)
        for block in self.decode:
            x = block(torch.cat([x, residual, f0, energy], dim=1), s)
        return self.generator(x, s, f0_curve)
