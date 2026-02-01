import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t):
        if t.dim() == 2 and t.size(-1) == 1:
            t = t.squeeze(-1)

        half_dim = self.dim // 2
        freqs = torch.exp(
            torch.arange(half_dim, device=t.device, dtype=torch.float32)
            * (-math.log(10000.0) / (half_dim - 1))
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class DiTBlock(nn.Module):
    def __init__(self, dim, time_dim, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.dim = dim
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        self.time_mlp1 = nn.Linear(time_dim, dim)
        self.time_mlp2 = nn.Linear(time_dim, dim)

    def forward(self, x, t_emb):
        h = self.norm1(x)
        h = h + self.time_mlp1(t_emb).unsqueeze(1)
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out

        h = self.norm2(x)
        h = h + self.time_mlp2(t_emb).unsqueeze(1)
        x = x + self.mlp(h)
        return x


class DiT(nn.Module):
    def __init__(
        self,
        in_channels=4,
        latent_size=7,
        model_dim=256,
        depth=8,
        num_heads=8,
        time_dim=128,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.latent_size = latent_size
        self.model_dim = model_dim

        self.time_mlp = TimeEmbedding(time_dim)
        self.in_proj = nn.Conv2d(in_channels, model_dim, kernel_size=1)

        num_tokens = latent_size * latent_size
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, model_dim))

        self.blocks = nn.ModuleList(
            [DiTBlock(dim=model_dim, time_dim=time_dim, num_heads=num_heads, mlp_ratio=4.0) for _ in range(depth)]
        )

        self.out_norm = nn.LayerNorm(model_dim)
        self.out_proj = nn.Conv2d(model_dim, in_channels, kernel_size=1)

    def forward(self, x, t):
        B, C, H, W = x.shape
        if C != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {C}")
        if H != self.latent_size or W != self.latent_size:
            raise ValueError(f"Expected {self.latent_size}x{self.latent_size} latents, got {H}x{W}")

        t_emb = self.time_mlp(t)

        h = self.in_proj(x)
        h = h.view(B, self.model_dim, H * W).permute(0, 2, 1)
        h = h + self.pos_embed

        for blk in self.blocks:
            h = blk(h, t_emb)

        h = self.out_norm(h)
        h = h.permute(0, 2, 1).view(B, self.model_dim, H, W)
        return self.out_proj(h)

    @torch.no_grad()
    def sample_latents(
        self,
        num_samples,
        method,
        T,
        betas=None,
        alphas=None,
        alphas_bar=None,
        device=torch.device("cpu"),
    ):
        self.eval()
        method = method.lower()

        z = torch.randn(num_samples, self.in_channels, self.latent_size, self.latent_size, device=device)

        if method == "ddpm":
            if T is None or betas is None or alphas is None or alphas_bar is None:
                raise ValueError("DDPM sampling requires T, betas, alphas, alphas_bar.")

            for t_step in range(T - 1, -1, -1):
                t = torch.full((num_samples,), t_step, device=device, dtype=torch.long)
                eps_pred = self(z, t)

                beta_t = betas[t_step]
                alpha_t = alphas[t_step]
                alpha_bar_t = alphas_bar[t_step]
                alpha_bar_prev = alphas_bar[t_step - 1] if t_step > 0 else torch.tensor(1.0, device=device)

                mean = (1.0 / torch.sqrt(alpha_t)) * (z - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps_pred)

                if t_step > 0:
                    noise = torch.randn_like(z)
                    var = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
                    z = mean + torch.sqrt(var) * noise
                else:
                    z = mean

            return z

        if method == "rf":
            dt = 1.0 / float(T)
            for i in range(T):
                tau = 1.0 - i * dt
                t = torch.full((num_samples,), tau, device=device, dtype=torch.float32)
                v = self(z, t)
                z = z - dt * v
            return z

        raise ValueError(f"Unknown method: {method}")
