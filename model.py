"""Voltage-window CNN, statistical-feature CNN, and the dual-branch SOH network."""
import torch
from torch import nn


class VoltageWindowCNN(nn.Module):
    """1D CNN over a charging-voltage window shaped ``[batch, 1, 32]``."""

    def __init__(self, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.project = nn.Sequential(nn.Linear(64, out_dim), nn.GELU())

    def forward(self, voltage):
        return self.project(self.net(voltage))


class VoltageWindowTransformer(nn.Module):
    """Transformer encoder over a charging-voltage window shaped ``[batch, 1, 32]``."""

    def __init__(self, seq_len=32, d_model=32, nhead=4, num_layers=2, dropout=0.1, out_dim=32):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.project = nn.Sequential(nn.Linear(d_model, out_dim), nn.GELU())

    def forward(self, voltage):
        # [batch, 1, seq_len] -> [batch, seq_len, 1]
        x = voltage.transpose(1, 2)
        x = self.input_proj(x) + self.pos_embed[:, :x.size(1), :]
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.project(x)

class VoltageWindowCNN(nn.Module):
    """1D CNN over a charging-voltage window shaped ``[batch, 1, 32]``."""

    def __init__(self, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.project = nn.Sequential(nn.Linear(64, out_dim), nn.GELU())

    def forward(self, voltage):
        return self.project(self.net(voltage))

class StatsSequenceCNN(nn.Module):
    """1D CNN over selected statistical features shaped ``[batch, 1, K]``."""

    def __init__(self, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.project = nn.Sequential(nn.Linear(64, out_dim), nn.GELU())

    def forward(self, stats):
        return self.project(self.net(stats))


class DualCNNSoHNet(nn.Module):
    """SOH regressor for ``voltage_only``, ``stats_only``, or ``combined``.

    The combined branch concatenates the voltage embedding, the 2-d band
    one-hot, and the statistical-feature embedding.
    """

    def __init__(self, mode, dropout=0.15):
        super().__init__()
        if mode not in ('voltage_only', 'stats_only', 'combined'):
            raise ValueError(f'Unknown mode {mode!r}')
        self.mode = mode
        if mode in ('voltage_only', 'combined'):
            self.voltage_cnn = VoltageWindowCNN(out_dim=32)
        if mode in ('stats_only', 'combined'):
            self.stats_cnn = StatsSequenceCNN(out_dim=32)

        if mode == 'voltage_only':
            head_in = 32
        elif mode == 'stats_only':
            head_in = 32
        else:
            self.gate = nn.Linear(64, 32)
            head_in = 32

        self.head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def extract_features(self, voltage, band, stats):
        if self.mode == 'voltage_only':
            return self.voltage_cnn(voltage)
        elif self.mode == 'stats_only':
            return self.stats_cnn(stats)
        # else:
        #     v = self.voltage_cnn(voltage)
        #     s = self.stats_cnn(stats)
        #     g = torch.sigmoid(self.gate(torch.cat([v, s], dim=1)))
        #     return g * v + (1 - g) * s
        else:
            features = torch.cat([self.voltage_cnn(voltage), band, self.stats_cnn(stats)], dim=1)
    def forward(self, voltage, band, stats):
        return self.head(self.extract_features(voltage, band, stats))
