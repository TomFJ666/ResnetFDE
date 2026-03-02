# FDE-VPR: Fractional Differential Equations for Visual Place Recognition

A drop-in enhancement for [OpenVPRLab](https://github.com/amaralibey/OpenVPRLab) that augments standard ResNet backbones with **Fractional Differential Equation (FDE)** blocks, introducing a history-aware "memory effect" into the feature extraction pipeline.

---

## Overview

Standard ResNet residual connections can be interpreted as an Euler discretization of an ordinary differential equation (ODE):

$$y_{n+1} = y_n + f(y_n) \quad \Leftrightarrow \quad \frac{dy}{dt} = f(y)$$

This project extends that formulation to the **fractional** case using the Caputo fractional derivative of order β ∈ (0, 1]:

$$D^\beta y = f(t, y)$$

When β = 1 this reduces to the standard ODE (i.e., standard ResNet). When β < 1, the fractional derivative introduces a **memory effect** — the current state depends on the entire history of activations, not just the previous step. This richer temporal context can improve feature discrimination for place recognition tasks.

---

## Repository Structure

```
.
├── resnet_fde_openvpr.py     # ResNetFDE backbone (drop-in for OpenVPRLab's ResNet)
├── resnet_origin.py          # Original ResNet backbone (for reference)
├── gem.py                    # GeM pooling aggregator
├── convap.py                 # Conv-AP aggregator
├── mixvpr.py                 # MixVPR aggregator
├── boq.py                    # BoQ (Bag-of-Queries) aggregator
├── main.py                   # FDE solver sanity-check script
│
├── boq_resnet50.yaml         # Baseline: ResNet50 + BoQ
├── boq_resnet50_fde.yaml     # FDE variant: ResNetFDE50 + BoQ
├── convap_resnet50.yaml      # Baseline: ResNet50 + ConvAP
├── convap_resnet50_fde.yaml  # FDE variant: ResNetFDE50 + ConvAP
├── gem_resnet50.yaml         # Baseline: ResNet50 + GeM
├── gem_resnet50_fde.yaml     # FDE variant: ResNetFDE50 + GeM
├── resnet50_mixvpr.yaml      # Baseline: ResNet50 + MixVPR
└── mixvpr_resnet50_fde.yaml  # FDE variant: ResNetFDE50 + MixVPR
```

---

## Installation

This project requires [OpenVPRLab](https://github.com/amaralibey/OpenVPRLab) and the `torchfde` solver library.

```bash
# Install OpenVPRLab dependencies (follow its README)
git clone https://github.com/amaralibey/OpenVPRLab
cd OpenVPRLab
pip install -r requirements.txt

# Install the FDE solver
pip install torchfde
```

Then place `resnet_fde_openvpr.py` into OpenVPRLab's backbone directory:

```bash
cp resnet_fde_openvpr.py OpenVPRLab/src/models/backbones/resnet_fde.py
```

Register it in the backbone `__init__.py` as needed.

---

## Usage

### Drop-in Backbone Replacement

`ResNetFDE` is a direct drop-in replacement for OpenVPRLab's `ResNet` class. Simply swap the class name in your YAML config and add the `fde_*` parameters:

```yaml
backbone:
  module: src.models.backbones
  class: ResNetFDE          # was: ResNet
  params:
    backbone_name: "resnet50"
    pretrained: true
    num_unfrozen_blocks: 1
    crop_last_block: true
    # FDE parameters
    fde_strategy: "append"       # "append" | "replace" | "parallel"
    fde_beta: 0.8                # fractional order, (0, 1]
    fde_t_end: 1.0
    fde_step_size: 0.25
    fde_method: "predictor"      # solver method
    fde_learnable_beta: false    # make β a learnable parameter
    fde_channel_reduce: 128      # channel bottleneck inside FDE block
    fde_memory:                  # short-memory length (null = full history)
```

Pre-configured YAML files are provided for all four aggregator combinations (see table below).

### FDE Strategies

| Strategy | Description |
|----------|-------------|
| `append` | FDE block is appended after all ResNet layers |
| `replace` | Last ResNet block is replaced by an FDE block |
| `parallel` | FDE path runs in parallel with the last ResNet block; outputs are fused |

### Solver Methods

The underlying `torchfde` library supports several solvers. The default `predictor` (Adams–Bashforth type predictor) offers a good speed/accuracy tradeoff. Other options include `implicitl1`, `gl`, and `trap`.

---

## Pre-configured Experiments

| Config file | Backbone | Aggregator | Notes |
|---|---|---|---|
| `boq_resnet50.yaml` | ResNet50 | BoQ | Baseline |
| `boq_resnet50_fde.yaml` | ResNetFDE50 | BoQ | crop_last_block=true, ch_reduce=128 |
| `convap_resnet50.yaml` | ResNet50 | ConvAP | Baseline |
| `convap_resnet50_fde.yaml` | ResNetFDE50 | ConvAP | ch_reduce=128 |
| `gem_resnet50.yaml` | ResNet50 | GeM | Baseline |
| `gem_resnet50_fde.yaml` | ResNetFDE50 | GeM | ch_reduce=128 |
| `resnet50_mixvpr.yaml` | ResNet50 | MixVPR | Baseline |
| `mixvpr_resnet50_fde.yaml` | ResNetFDE50 | MixVPR | crop_last_block=true, ch_reduce=128 |

---

## FDE Block Design

The `FDEBlock` module:

1. Optionally **reduces** input channels via a 1×1 conv (saves memory for high-channel layers like ResNet50's 2048-dim output).
2. Solves the FDE `D^β y = f(t, y)` using `torchfde.fdeint`.
3. **Expands** back to original channels if reduction was applied.
4. Adds output to the identity via a learnable **gate** (initialized near zero for training stability).

The dynamics network `f(t, y)` uses depthwise-separable convolutions with GroupNorm (instead of BatchNorm, since the solver calls `f` multiple times per forward pass).

---

## Solver Sanity Check

`main.py` verifies the FDE solver against a known analytical solution with β = 0.5:

```bash
python main.py
```

Expected output (approximate):

```
Euler Predictor:   <value>
Euler Predictor Memory:  <value>
Implicit L1:  <value>
GL:   <value>
Trap: <value>
ground truth: 90.0
```

---

## Aggregators

This repo includes standalone implementations of four aggregators for reference and testing:

- **GeM** — Generalized Mean Pooling ([Radenović et al., 2018](https://arxiv.org/abs/2204.02287))
- **ConvAP** — Convolutional Adaptive Pooling ([Ali-bey et al., 2022](https://arxiv.org/abs/2210.10239))
- **MixVPR** — Feature Mixing for VPR ([Ali-bey et al., 2023](https://arxiv.org/abs/2303.02190))
- **BoQ** — Bag of Queries ([Ali-bey et al., 2024](https://arxiv.org/abs/2405.07364))

---

## Dependencies

- Python ≥ 3.8
- PyTorch ≥ 1.12
- torchvision
- [torchfde](https://github.com/zknus/torchfde)
- OpenVPRLab (for full training pipeline)

---

## Citation

If you use this work, please also cite the relevant aggregator papers and the `torchfde` library:

```bibtex
@inproceedings{ali2023mixvpr,
    title={{MixVPR}: Feature Mixing for Visual Place Recognition},
    author={Ali-bey, Amar and Chaib-draa, Brahim and Gigu{\`e}re, Philippe},
    booktitle={WACV},
    year={2023}
}

@InProceedings{Ali-bey_2024_CVPR,
    author    = {Ali-bey, Amar and Chaib-draa, Brahim and Gigu\`ere, Philippe},
    title     = {{BoQ}: A Place is Worth a Bag of Learnable Queries},
    booktitle = {CVPR},
    year      = {2024},
}

@article{radenovic2018fine,
    title={Fine-tuning CNN image retrieval with no human annotation},
    author={Radenovi{\'c}, Filip and Tolias, Giorgos and Chum, Ond{\v{r}}ej},
    journal={IEEE TPAMI},
    year={2018}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
