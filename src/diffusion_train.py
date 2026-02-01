import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models import VAE, DiT, FiLMCondDiT
from utils import build_mnist_loaders, load_yaml, pick_device, set_seed


def save_vae_latents(vae_cfg, train_out_path, val_out_path):
    checkpoint_path = vae_cfg["vae"]["checkpoint"]

    device = pick_device(vae_cfg.get("device", "auto"))
    print(f"[info] device = {device}")

    train_loader, val_loader = build_mnist_loaders(vae_cfg)

    vae = VAE(
        feature_maps=list(vae_cfg["vae"]["model"]["feature_maps"]),
        latent_channels=int(vae_cfg["vae"]["model"]["latent_channels"]),
    ).to(device)
    vae.load_state_dict(torch.load(checkpoint_path, map_location=device))
    vae.eval()

    train_mu, train_y = [], []
    for images, y in tqdm(train_loader, desc="Encoding TRAIN latents"):
        images = images.to(device)
        with torch.no_grad():
            mu, _ = vae.encoder(images)
        train_mu.append(mu.flatten(start_dim=1).cpu())
        train_y.append(y.cpu())

    train_mu = torch.cat(train_mu, dim=0).float()
    train_y = torch.cat(train_y, dim=0).long()

    mu_mean = train_mu.mean(dim=0)
    mu_std = train_mu.std(dim=0).clamp_min(1e-6)
    train_z = (train_mu - mu_mean) / mu_std

    val_mu, val_y = [], []
    for images, y in tqdm(val_loader, desc="Encoding VAL latents"):
        images = images.to(device)
        with torch.no_grad():
            mu, _ = vae.encoder(images)
        val_mu.append(mu.flatten(start_dim=1).cpu())
        val_y.append(y.cpu())

    val_mu = torch.cat(val_mu, dim=0).float()
    val_y = torch.cat(val_y, dim=0).long()
    val_z = (val_mu - mu_mean) / mu_std

    os.makedirs(os.path.dirname(train_out_path), exist_ok=True)
    os.makedirs(os.path.dirname(val_out_path), exist_ok=True)

    np.savez_compressed(
        train_out_path,
        z=train_z.numpy().astype(np.float16),
        y=train_y.numpy().astype(np.int64),
        mu_mean=mu_mean.numpy().astype(np.float32),
        mu_std=mu_std.numpy().astype(np.float32),
    )
    np.savez_compressed(
        val_out_path,
        z=val_z.numpy().astype(np.float16),
        y=val_y.numpy().astype(np.int64),
        mu_mean=mu_mean.numpy().astype(np.float32),
        mu_std=mu_std.numpy().astype(np.float32),
    )

    print(f"[save] TRAIN z: {tuple(train_z.shape)}, y: {tuple(train_y.shape)} -> {train_out_path}")
    print(f"[save] VAL   z: {tuple(val_z.shape)}, y: {tuple(val_y.shape)} -> {val_out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    diffusion_cfg = cfg["diffusion"]
    method = diffusion_cfg["model"]["method"]
    model_type = diffusion_cfg["model"]["type"]

    if method not in ["ddpm", "rf"]:
        raise ValueError(f"Unknown method: {method}")
    if model_type not in ["DiT", "FiLMCondDiT"]:
        raise ValueError(f"Unknown model type: {model_type}")

    seed = int(cfg.get("seed", 0))
    if seed != 0:
        set_seed(seed)

    device = pick_device(cfg.get("device", "auto"))
    print(f"[info] device = {device}")

    train_latent_path = cfg["vae"]["train_latent_path"]
    val_latent_path = cfg["vae"]["val_latent_path"]
    if not os.path.exists(train_latent_path):
        print(f"[info] VAE latent path does not exist: {train_latent_path}")
        save_vae_latents(load_yaml(cfg["vae"]["train_config"]), train_latent_path, val_latent_path)
    else:
        print(f"[info] VAE latents already exist at {train_latent_path}")

    vae_train_latent = np.load(train_latent_path)
    z_train = torch.from_numpy(vae_train_latent["z"]).float()
    y_train = torch.from_numpy(vae_train_latent["y"]).long()

    vae_val_latent = np.load(val_latent_path)
    z_val = torch.from_numpy(vae_val_latent["z"]).float()
    y_val = torch.from_numpy(vae_val_latent["y"]).long()

    train_dataset = TensorDataset(z_train, y_train)
    val_dataset = TensorDataset(z_val, y_val)
    train_loader = DataLoader(
        train_dataset,
        batch_size=diffusion_cfg["train"]["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=diffusion_cfg["train"]["batch_size"],
        shuffle=False,
    )

    if model_type == "DiT":
        model = DiT(
            in_channels=diffusion_cfg["model"]["in_channels"],
            model_dim=diffusion_cfg["model"]["model_dim"],
            latent_size=diffusion_cfg["model"]["latent_size"],
            depth=diffusion_cfg["model"]["depth"],
            num_heads=diffusion_cfg["model"]["num_heads"],
            time_dim=diffusion_cfg["model"]["time_dim"],
        ).to(device)
    else:
        model = FiLMCondDiT(
            in_channels=diffusion_cfg["model"]["in_channels"],
            model_dim=diffusion_cfg["model"]["model_dim"],
            latent_size=diffusion_cfg["model"]["latent_size"],
            depth=diffusion_cfg["model"]["depth"],
            num_heads=diffusion_cfg["model"]["num_heads"],
            time_dim=diffusion_cfg["model"]["time_dim"],
            mlp_ratio=diffusion_cfg["model"]["mlp_ratio"],
            cfg_dropout=diffusion_cfg["model"]["dropout"],
        ).to(device)

    pretrained_path = diffusion_cfg["checkpoint"]["pretrained_path"]
    if pretrained_path is not None:
        model.load_state_dict(torch.load(pretrained_path, map_location=device))
        print(f"[info] Loaded pretrained weights from {pretrained_path}")

    checkpoint_cfg = diffusion_cfg["checkpoint"]
    os.makedirs(os.path.dirname(checkpoint_cfg["latest_path"]), exist_ok=True)
    os.makedirs(os.path.dirname(checkpoint_cfg["best_path"]), exist_ok=True)
    latest_path = checkpoint_cfg["latest_path"]
    best_path = checkpoint_cfg["best_path"]
    best_val = float("inf")

    C = diffusion_cfg["model"]["in_channels"]
    H = diffusion_cfg["model"]["latent_size"]
    W = diffusion_cfg["model"]["latent_size"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=diffusion_cfg["train"]["lr"])

    T = diffusion_cfg["train"]["T"]
    num_epochs = diffusion_cfg["train"]["epochs"]

    if method == "ddpm":
        betas = torch.linspace(1e-4, 0.02, T, device=device)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)

    for epoch in range(1, num_epochs + 1):
        model.train()
        running = 0.0

        with tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} | Train", unit="batch") as bar:
            for step, (z0_flat, y) in enumerate(bar, start=1):
                z0_flat = z0_flat.to(device)
                y = y.to(device).long()

                z0 = z0_flat.view(z0_flat.size(0), C, H, W)
                B = z0.size(0)

                if method == "ddpm":
                    t = torch.randint(0, T, (B,), device=device, dtype=torch.long)
                    noise = torch.randn_like(z0)
                    a_bar_t = alphas_bar[t].view(B, 1, 1, 1)
                    z_t = torch.sqrt(a_bar_t) * z0 + torch.sqrt(1.0 - a_bar_t) * noise
                    target = noise
                else:
                    t = torch.rand(B, device=device)
                    t_view = t.view(B, 1, 1, 1)
                    z1 = torch.randn_like(z0)
                    z_t = (1.0 - t_view) * z0 + t_view * z1
                    target = z1 - z0

                if model_type == "DiT":
                    pred = model(z_t, t)
                else:
                    pred = model(z_t, t, y)

                loss = F.mse_loss(pred, target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                running += loss.item()
                bar.set_postfix(loss=f"{running/step:.4f}")

        train_loss = running / len(train_loader)

        model.eval()
        val_running = 0.0

        with torch.no_grad():
            with tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} | Val", unit="batch") as bar:
                for step, (z0_flat, y) in enumerate(bar, start=1):
                    z0_flat = z0_flat.to(device)
                    y = y.to(device).long()

                    z0 = z0_flat.view(z0_flat.size(0), C, H, W)
                    B = z0.size(0)

                    if method == "ddpm":
                        t = torch.randint(0, T, (B,), device=device, dtype=torch.long)
                        noise = torch.randn_like(z0)
                        a_bar_t = alphas_bar[t].view(B, 1, 1, 1)
                        z_t = torch.sqrt(a_bar_t) * z0 + torch.sqrt(1.0 - a_bar_t) * noise
                        target = noise
                    else:
                        t = torch.rand(B, device=device)
                        t_view = t.view(B, 1, 1, 1)
                        z1 = torch.randn_like(z0)
                        z_t = (1.0 - t_view) * z0 + t_view * z1
                        target = z1 - z0

                    if model_type == "DiT":
                        pred = model(z_t, t)
                    else:
                        pred = model(z_t, t, y)

                    loss = F.mse_loss(pred, target)

                    val_running += loss.item()
                    bar.set_postfix(loss=f"{val_running/step:.4f}")

        val_loss = val_running / len(val_loader)

        torch.save(model.state_dict(), latest_path)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)
            print(f"[ckpt] new best: epoch={epoch} val_loss={best_val:.6f} -> {best_path}")

        print(f"[epoch] {epoch}: train_loss={train_loss:.6f} val_loss={val_loss:.6f}")


if __name__ == "__main__":
    main()
