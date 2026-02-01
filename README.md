# Latent-Diffusion-Project

PyTorch implementation of a latent diffusion pipeline on MNIST:

- **VAE** encodes images into a latent space  
- **Diffusion model** generates samples in latent space, then the VAE decodes them back to images

## Setup

```bash
python -m venv ldm-venv
source ldm-venv/bin/activate
pip install -r requirements.txt
```

## Training

Run all scripts from the project root. Update paths/settings in:

* `configs/vae_config.yaml`
* `configs/diffusion_config.yaml`

Train VAE:

```bash
python3 src/vae_train.py --config configs/vae_config.yaml
```

Train diffusion:

```bash
python3 src/diffusion_train.py --config configs/diffusion_config.yaml
```

If VAE latents are not found, the diffusion script will encode MNIST with the trained VAE and save latents to `data/` for faster training.

## Experiments (Jupyter)

Register the venv as a Jupyter kernel:

```bash
python -m ipykernel install --user --name ldm-venv --display-name "Python (ldm-venv)"
```

Launch JupyterLab from the `experiments/` directory:

```bash
cd experiments
jupyter lab
```

Open and run notebooks to visualize VAE reconstructions and diffusion sampling results.
