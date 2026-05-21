# Weak-Form Physics-Informed Learning for Noise-Limited Scientific Image Dynamics

*Under review*

WeakPINN moves derivatives off noisy observations and onto smooth, boundary-vanishing test functions via integration by parts. We apply it to two second-order PDE inverse problems: operational solar flare forecasting from resistive MHD induction (`solar/`) and diffusion-coefficient recovery in microscopy from linear reaction-diffusion (`frap/`).

## Results

**Flare-PINN (solar, chronological test set, corrected integrated weak-moment arm)**

| Arm | TSS 6 h | TSS 12 h | TSS 24 h | Grand mean |
|---|---|---|---|---|
| **Integrated weak moments** | **0.7896 ± 0.0387** | **0.8141 ± 0.0158** | **0.7816 ± 0.0099** | **0.7951 ± 0.0173** |
| Data-only, capped at 40 k | 0.7123 | 0.6809 | 0.7456 | 0.7130 |
| Difference | +0.0772 | +0.1332 | +0.0360 | **+0.0822** |

The recipe is 40,000 data-only steps, then an integrated weak-moment continuation scored at step 44,000. A control trained for the same steps without the physics term reaches only 0.7155, so continued training accounts for +0.0025 of the gain and the physics term for +0.0796. On the validation window adjacent to training, the same term is worth −0.0130: it buys out-of-distribution generalization rather than fit. Receipts are in [`recovery/no_physics_control/`](recovery/no_physics_control/).

Earlier releases headlined 24 h TSS 0.798 from a local-integrand configuration whose development used test-set information, beside a strong-form configuration never re-run under the corrected protocol. Those figures are superseded.

**FRAP (synthetic, pooled noisy)**

| Method | D-MAE (norm units) | % err vs. D_norm_true |
|---|---|---|
| **Weak-form PINN** | **3.88e-4** | **1.96 %** |
| Strong-form PINN | 2.16e-3 | 10.94 % |
| Data-only ablation | no D gradient | n/a |

Weak-form reduces D-MAE by 82.1 % relative to strong-form across the noisy synthetic sweep. On 10 experimental DeepFRAP stacks (top-5 quality-ranked per molecular-weight condition, 5 training seeds per stack per method), weak-form is more stable than strong-form on 10/10 stacks (median cross-seed std reduction 60.7%, mean 49.0%). The effect is largest in the slow-diffusion 56ww condition (59.6 to 77.0% reduction on all 5 stacks; mean −66.7%).

## Install

```bash
conda env create -f environment.yml
conda activate weakpinn
```

Tested on macOS / Apple silicon (MPS) and Linux CUDA. The solar pipeline assumes at least 32 GB of system RAM during data preparation; training runs on a single GPU.

## Reproduce

Each domain README walks through its pipeline end to end:

- [`solar/README.md`](solar/README.md): JSOC fetch, windowing, training, evaluation.
- [`frap/README.md`](frap/README.md): synthetic generation, lambda tuning, main matrix, figures.

Windowed magnetogram data, training checkpoints and the raw DeepFRAP unzip are not in this repo; each domain README points to the corresponding figshare / Zenodo deposit.

## Repository layout

| Path | Contents |
|---|---|
| `figures/` | publication figures (`main/`, `supplement/`) |
| `solar/` | Flare-PINN: model, training, data scripts, curated results |
| `frap/` | FRAP weak-form PINN: models, scripts, tests, results |
| `recovery/` | no-physics control, protocols, receipts |

## Citation

```bibtex
@article{weakpinn2026,
  title   = {Weak-Form Physics-Informed Learning for Noise-Limited Scientific Image Dynamics},
  author  = {Author details withheld for double-anonymized review},
  journal = {Under review},
  year    = {2026}
}
```

The solar data are SDO/HMI SHARP cutouts; the FRAP experimental stacks are from the public [DeepFRAP dataset](https://doi.org/10.5281/zenodo.3874218) (Röding et al., 2020).

## License

MIT, see [LICENSE](LICENSE).
