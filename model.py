"""Voltage-window CNN, statistical-feature CNN, and the dual-branch SOH network."""
import torch
from torch import nn


# class VoltageWindowCNN(nn.Module):
#     """1D CNN over a charging-voltage window shaped ``[batch, 1, 32]``."""
#
#     def __init__(self, out_dim=32):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv1d(1, 32, kernel_size=5, padding=2),
#             nn.BatchNorm1d(32),
#             nn.GELU(),
#             nn.Conv1d(32, 64, kernel_size=3, padding=1),
#             nn.BatchNorm1d(64),
#             nn.GELU(),
#             nn.AdaptiveAvgPool1d(1),
#             nn.Flatten(),
#         )
#         self.project = nn.Sequential(nn.Linear(64, out_dim), nn.GELU())
#
#     def forward(self, voltage):
#         return self.project(self.net(voltage))

class VoltageWindowCNN(nn.Module):
    def __init__(self, out_dim=32, hidden_size=40):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(3)
        self.lstm = nn.LSTM(3, hidden_size, batch_first=True)
        self.project = nn.Sequential(nn.Linear(hidden_size, out_dim), nn.GELU())
        self._init_forget_bias()

    def _init_forget_bias(self):
        h = self.lstm.hidden_size
        for name, p in self.lstm.named_parameters():
            if 'bias' in name:
                nn.init.zeros_(p)
                # PyTorch 閘門順序為 input, forget, cell, output
                # bias_ih 與 bias_hh 會相加，各設 0.5，合計為 1
                p.data[h:2 * h].fill_(0.5)

    def forward(self, voltage):                      # [B, 1, 32]
        level = voltage                              # 電壓高低
        shape = voltage - voltage.mean(dim=2, keepdim=True)   # 窗內形狀
        slope = torch.diff(voltage, dim=2, prepend=voltage[:, :, :1])  # 變化率
        x = torch.cat([level, shape, slope], dim=1)  # [B, 3, 32]
        x = self.input_norm(x).transpose(1, 2)       # [B, 32, 3]
        out, _ = self.lstm(x)                        # [B, 32, hidden]
        return self.project(out.mean(dim=1))         # 平均所有時間步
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
            head_in = 32 + 2
        elif mode == 'stats_only':
            head_in = 32
        else:
            head_in = 32 + 2 + 32
        self.head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, voltage, band, stats):
        if self.mode == 'voltage_only':
            features = torch.cat([self.voltage_cnn(voltage), band], dim=1)
        elif self.mode == 'stats_only':
            features = self.stats_cnn(stats)
        else:
            features = torch.cat([self.voltage_cnn(voltage), band, self.stats_cnn(stats)], dim=1)
        return self.head(features)
