import torch
import torch.nn as nn
import torch.nn.functional as F


def swish(x):
    return x * torch.sigmoid(x)


class ResnetBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels=None, dropout=0.0, groups=32, eps=1e-6):
        super().__init__()
        out_channels = out_channels if out_channels is not None else in_channels

        self.norm1 = nn.GroupNorm(groups, in_channels, eps=eps)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)

        self.norm2 = nn.GroupNorm(groups, out_channels, eps=eps)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)

        self.conv_shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        h = swish(self.norm1(x))
        h = self.conv1(h)

        h = swish(self.norm2(h))
        h = self.dropout(h)
        h = self.conv2(h)

        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)

        return x + h


class Attention(nn.Module):
    def __init__(self, channels, groups=32, eps=1e-6):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels, eps=eps)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        x = self.norm(x)
        x = x.view(B, C, H * W).transpose(1, 2)

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        x = F.scaled_dot_product_attention(q, k, v)
        x = self.to_out(x)

        x = x.transpose(1, 2).view(B, C, H, W)
        return x + residual


class UNetMidBlock2D(nn.Module):
    def __init__(self, channels, dropout=0.0, groups=32, eps=1e-6):
        super().__init__()
        self.res1 = ResnetBlock2D(channels, channels, dropout=dropout, groups=groups, eps=eps)
        self.attn = Attention(channels, groups=groups, eps=eps)
        self.res2 = ResnetBlock2D(channels, channels, dropout=dropout, groups=groups, eps=eps)

    def forward(self, x):
        x = self.res1(x)
        x = self.attn(x)
        x = self.res2(x)
        return x


class DownBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, num_layers=2,
                 dropout=0.0, groups=32, eps=1e-6):
        super().__init__()

        self.resnets = nn.ModuleList([
            ResnetBlock2D(
                in_channels if i == 0 else out_channels,
                out_channels,
                dropout=dropout,
                groups=groups,
                eps=eps,
            )
            for i in range(num_layers)
        ])

        self.down = nn.Conv2d(out_channels, out_channels, 3, 2, 1)

    def forward(self, x):
        for r in self.resnets:
            x = r(x)
        return self.down(x)


class UpBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, *,
                 num_layers=2, dropout=0.0,
                 groups=32, eps=1e-6,
                 scale_factor=2, target_size=None):
        super().__init__()

        self.resnets = nn.ModuleList([
            ResnetBlock2D(
                in_channels if i == 0 else out_channels,
                out_channels,
                dropout=dropout,
                groups=groups,
                eps=eps,
            )
            for i in range(num_layers)
        ])

        self.scale_factor = scale_factor
        self.target_size = target_size

        self.conv = nn.Conv2d(out_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        for r in self.resnets:
            x = r(x)

        if self.target_size is not None:
            size = (self.target_size, self.target_size)
            x = F.interpolate(x, size=size, mode="nearest")
        else:
            x = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")

        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, feature_maps, latent_channels=4, num_layers=2, dropout=0.0, groups=32, eps=1e-6):
        super().__init__()
        fm0, fm1, fm2, fm3 = feature_maps

        self.conv_in = nn.Conv2d(1, fm0, 3, 1, 1)

        self.down1 = DownBlock2D(fm0, fm1, num_layers=num_layers, dropout=dropout, groups=groups, eps=eps)
        self.down2 = DownBlock2D(fm1, fm2, num_layers=num_layers, dropout=dropout, groups=groups, eps=eps)
        self.down3 = DownBlock2D(fm2, fm3, num_layers=num_layers, dropout=dropout, groups=groups, eps=eps)

        self.mid = UNetMidBlock2D(fm3, dropout=dropout, groups=groups, eps=eps)
        self.conv_out = nn.Conv2d(fm3, 2 * latent_channels, 3, 1, 1)

    def forward(self, x):
        x = self.conv_in(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.mid(x)
        x = self.conv_out(x)
        mu, logvar = torch.chunk(x, 2, dim=1)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, feature_maps, latent_channels=4, num_layers=2, dropout=0.0, groups=32, eps=1e-6):
        super().__init__()
        fm0, fm1, fm2, fm3 = feature_maps
        rev = [fm3, fm2, fm1, fm0]

        self.conv_in = nn.Conv2d(latent_channels, rev[0], 3, 1, 1)
        self.mid = UNetMidBlock2D(rev[0], dropout=dropout, groups=groups, eps=eps)

        self.up1 = UpBlock2D(rev[0], rev[1], num_layers=num_layers, dropout=dropout, groups=groups, eps=eps, target_size=7)
        self.up2 = UpBlock2D(rev[1], rev[2], num_layers=num_layers, dropout=dropout, groups=groups, eps=eps, scale_factor=2)
        self.up3 = UpBlock2D(rev[2], rev[3], num_layers=num_layers, dropout=dropout, groups=groups, eps=eps, scale_factor=2)

        self.conv_out = nn.Conv2d(rev[3], 1, 3, 1, 1)

    def forward(self, z):
        z = self.conv_in(z)
        z = self.mid(z)
        z = self.up1(z)
        z = self.up2(z)
        z = self.up3(z)
        return self.conv_out(z)


class VAE(nn.Module):
    def __init__(self, feature_maps, latent_channels=4, num_layers=2, dropout=0.0, groups=32, eps=1e-6):
        super().__init__()
        self.encoder = Encoder(feature_maps, latent_channels, num_layers=num_layers, dropout=dropout, groups=groups, eps=eps)
        self.decoder = Decoder(feature_maps, latent_channels, num_layers=num_layers, dropout=dropout, groups=groups, eps=eps)

        self.latent_dim = latent_channels * 4 * 4

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)

        return recon, mu, logvar