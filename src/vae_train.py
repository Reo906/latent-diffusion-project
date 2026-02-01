import argparse
import os

import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm

from models import VAE
from utils import build_mnist_loaders, load_yaml, pick_device, set_seed


def vae_loss_func(x_recon, x, mu, logvar, beta=1.0):
    B = x.size(0)
    recon_loss = F.mse_loss(x_recon, x, reduction="sum") / B
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / B
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    seed = int(cfg.get("seed", 0))
    if seed != 0:
        set_seed(seed)

    device = pick_device(cfg.get("device", "auto"))
    print(f"[info] device = {device}")

    checkpoint_cfg = cfg["checkpoint"]
    os.makedirs(os.path.dirname(checkpoint_cfg["latest_path"]), exist_ok=True)
    os.makedirs(os.path.dirname(checkpoint_cfg["best_path"]), exist_ok=True)

    latest_path = checkpoint_cfg["latest_path"]
    best_path = checkpoint_cfg["best_path"]
    best_val = float("inf")

    train_loader, val_loader = build_mnist_loaders(cfg)

    model_cfg = cfg["model"]
    vae = VAE(
        feature_maps=list(model_cfg["feature_maps"]),
        latent_channels=int(model_cfg["latent_channels"]),
    ).to(device)

    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    beta_kl = float(cfg["train"]["beta_kl"])

    optimizer = optim.Adam(vae.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        vae.train()
        train_total = train_recon = train_kl = 0.0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} | Train", unit="batch")
        for batch_idx, (images, _) in enumerate(train_bar):
            images = images.to(device)

            optimizer.zero_grad(set_to_none=True)
            recon_x, mu, logvar = vae(images)
            total, recon, kl = vae_loss_func(recon_x, images, mu, logvar, beta=beta_kl)

            total.backward()
            optimizer.step()

            train_total += total.item()
            train_recon += recon.item()
            train_kl += kl.item()

            train_bar.set_postfix(
                total=f"{train_total/(batch_idx+1):.3f}",
                recon=f"{train_recon/(batch_idx+1):.3f}",
                kl=f"{train_kl/(batch_idx+1):.3f}",
            )
        train_bar.close()

        vae.eval()
        val_total = val_recon = val_kl = 0.0

        val_bar = tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} | Val", unit="batch")
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(val_bar):
                images = images.to(device)

                recon_x, mu, logvar = vae(images)
                total, recon, kl = vae_loss_func(recon_x, images, mu, logvar, beta=beta_kl)

                val_total += total.item()
                val_recon += recon.item()
                val_kl += kl.item()

                val_bar.set_postfix(
                    total=f"{val_total/(batch_idx+1):.3f}",
                    recon=f"{val_recon/(batch_idx+1):.3f}",
                    kl=f"{val_kl/(batch_idx+1):.3f}",
                )
        val_bar.close()

        val_avg = val_total / len(val_loader)

        torch.save(vae.state_dict(), latest_path)
        if val_avg < best_val:
            best_val = val_avg
            torch.save(vae.state_dict(), best_path)
            print(f"[ckpt] new best: epoch={epoch}, val_total={best_val:.6f}")

    print("[info] done")


if __name__ == "__main__":
    main()
