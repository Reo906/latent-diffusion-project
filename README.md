# Latent Diffusion and Rectified Flow

A PyTorch implementation of latent-space generative modeling using Variational Autoencoders (VAEs) and Diffusion Transformers (DiTs). The project explores denoising diffusion, rectified flow, and class-conditional image generation on MNIST.

<p align="center">
  <img src="assets/generated_samples.png" width="80%" alt="Class-conditional generated MNIST digits">
</p>

## Architecture

The generative pipeline consists of two separately trained components:

- **Variational Autoencoder (VAE):** A convolutional encoder-decoder with residual blocks and spatial attention that maps images into compact spatial latent representations.
- **Diffusion Transformer (DiT):** A transformer-based generative model that learns to generate latent representations from Gaussian noise.

Under the default configuration, MNIST images of shape `1 × 28 × 28` are encoded into latent representations of shape `2 × 4 × 4`. Generative models operate on normalized latent representations, with generated samples rescaled and decoded into images using the trained VAE.

## Generative Methods

- **DDPM (Noise Prediction):** Predicts the noise added to latent representations during the forward diffusion process.
- **DDPM (Clean Latent Prediction):** Directly predicts the original clean latent representation from a noisy latent input.
- **Rectified Flow (RF):** Learns a velocity field that transports samples from a Gaussian noise distribution toward the data distribution in latent space.

Class-conditional generation is implemented through Feature-wise Linear Modulation (FiLM), which modulates transformer features based on the target digit class. Both DDPM and rectified flow support unconditional and class-conditional generation.

## Experimental Results

### Latent Space

A two-dimensional projection of the VAE latent representations using Principal Component Analysis (PCA), colored by digit class.

<p align="center">
  <img src="assets/latent_space.png" width="65%" alt="PCA projection of VAE latent representations">
</p>

### Sampling Trajectories

Sampling trajectories projected onto the latent space illustrate how DDPM and rectified flow transform Gaussian noise into latent representations of MNIST digits.

| DDPM | Rectified Flow |
| :---: | :---: |
| ![DDPM trajectories](assets/ddpm_trajectory.png) | ![Rectified flow trajectories](assets/rf_trajectory.png) |

### Class-Conditional Generation from Shared Noise

Conditional rectified flow generates different digit classes from an identical initial noise sample. Each trajectory corresponds to a different target digit from 0 to 9, illustrating the effect of class conditioning on the sampling trajectory and generated output.

<p align="center">
  <img src="assets/conditional_rf_same_noise.png" width="80%" alt="Class-conditional rectified flow trajectories from identical initial noise">
</p>

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv ldm-venv
source ldm-venv/bin/activate
pip install -r requirements.txt
```

## Training

Run all commands from the repository root.

### 1. Train the VAE

Configure the dataset path, model architecture, and training parameters in `configs/vae_config.yaml`.

```bash
python src/vae_train.py --config configs/vae_config.yaml
```

### 2. Train the Generative Model

Configure the generative model, VAE checkpoint path, and training parameters in `configs/diffusion_config.yaml`.

```bash
python src/diffusion_train.py --config configs/diffusion_config.yaml
```

The training pipeline uses normalized latent representations extracted from MNIST images using the trained VAE. Latent representations are cached for subsequent training runs.

The generative model can be configured through the following parameters:

| Parameter | Options |
|---|---|
| `diffusion.model.type` | `DiT`, `FiLMCondDiT` |
| `diffusion.model.method` | `ddpm`, `rf` |
| `diffusion.model.prediction_type` | `epsilon`, `x0` (DDPM only) |

Set `diffusion.checkpoint.pretrained_path` to `null` when training from scratch and configure separate checkpoint paths for different model variants.

## Experiments

The Jupyter notebooks provide experiments and visualizations of the learned latent representations and generative models.

- [VAE Experiments](experiments/vae_experiment.ipynb): Image reconstruction, latent sampling, and PCA visualization.
- [Generative Model Experiments](experiments/diffusion_experiment.ipynb): Image generation, sampling trajectories, and class-conditional generation.

Register the virtual environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name ldm-venv --display-name "Python (ldm-venv)"
```

Launch JupyterLab:

```bash
cd experiments
jupyter lab
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).