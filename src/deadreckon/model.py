import torch
from torch import nn

from .windows import N_CHANNELS


def gaussian_nll(mean, log_var, target):
    """Mean Gaussian negative log-likelihood (constant dropped)."""
    return (0.5 * (log_var + (target - mean) ** 2 * torch.exp(-log_var))).mean()


class ResidualCNN(nn.Module):
    """(B, 6, L) window -> (mean (B,3), log_var (B,3)) of the dead-reckoning residual."""

    def __init__(self, channels=N_CHANNELS, width=32, dropout=0.2):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, channels, 1))
        self.register_buffer("sigma", torch.ones(1, channels, 1))
        self.register_buffer("y_scale", torch.ones(1, 3))  # forward() works in standardized label units
        blocks, c = [], channels
        for w in (width, width, 2 * width):
            blocks += [nn.Conv1d(c, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(dropout)]
            c = w
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(2 * c, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 6))

    def set_norm(self, mean, std):
        self.mu.copy_(mean.reshape(1, -1, 1))
        self.sigma.copy_(std.reshape(1, -1, 1).clamp_min(1e-6))

    def forward(self, x):
        h = self.features((x - self.mu) / self.sigma)
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)
        out = self.head(h)
        return out[:, :3], out[:, 3:].clamp(-10.0, 5.0)

    @torch.no_grad()
    def predict(self, x):
        """Eval-mode prediction in physical units: (mean (B,3), log_var (B,3))."""
        was = self.training
        self.eval()
        mean, log_var = self(x)
        self.train(was)
        return mean * self.y_scale, log_var + 2 * torch.log(self.y_scale)
