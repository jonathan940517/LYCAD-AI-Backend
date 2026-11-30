import torch.nn as nn

from ultralytics.nn.modules import block
from ultralytics.nn.modules.block import C3k2


# ==================================================
# Squeeze-and-Excitation Attention
# ==================================================

class SEAttention(nn.Module):

    def __init__(self, channels, reduction=16):

        super().__init__()

        hidden = max(1, channels // reduction)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):

        weights = self.fc(self.pool(x))

        return x * weights


# ==================================================
# C3k2 with SE Attention
# ==================================================

class C3k2SE(C3k2):

    def __init__(
        self,
        c1,
        c2,
        n=1,
        c3k=False,
        e=0.5,
        attn=False,
        g=1,
        shortcut=True,
    ):

        super().__init__(
            c1,
            c2,
            n,
            c3k,
            e,
            attn,
            g,
            shortcut
        )

        self.se = SEAttention(c2)

    def forward(self, x):

        return self.se(super().forward(x))

    def forward_split(self, x):

        return self.se(super().forward_split(x))


# ==================================================
# Register custom modules
# ==================================================

def register_custom_modules():
    """
    Register custom classes required to deserialize
    LYCAD SE and DW-SE model checkpoints.
    """

    block.SEAttention = SEAttention
    block.C3k2SE = C3k2SE