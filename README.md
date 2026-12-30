# [AAAI 2027] When Muon Meets Task Interference: A Spectral Perspective on Continual Learning and Model Merging

Official implementation of the **model merging** experiments in **Muon-TI**. This release covers **Non-linear FT + Muon**, **TTA + Muon**, and **OrthoReg + Muon** from Table 1.

Shangge Liu, Yuehan Yin, Yinghuan Shi, Lei Wang, and Wenbin Li

[[Results](#-results)] &nbsp; [[Installation](#-installation)] &nbsp; [[Datasets](#-datasets)] &nbsp; [[Quick Start](#-quick-start)] &nbsp; [[Citation](#-citation)]

---

## 🎯 Abstract

How much does the optimizer used to train each expert matter after merging? On CLIP ViT-B/32, AdamW and Muon achieve similar average single-task accuracies of 90.35% and 90.70%. After Task Arithmetic, the gap grows from 0.35 to **5.02 percentage points**.

We study this gap through **task interference**. An update that improves one task can change the model's predictions on another. Our analysis links this effect to the spectral norm of each layer's weight update. Muon approximately orthogonalizes matrix updates during fine-tuning, which controls their spectral norms at each step. Across three CLIP backbones, this change improves eight-task accuracy while keeping the training objective and merging rule fixed.

<p align="center">
  <img src="assets/vit-b-32.png" alt="ViT-B/32 accuracy across eight tasks. The AdamW and Muon curves nearly overlap for individual experts. After merging, Muon achieves 75.34% mean accuracy and AdamW achieves 70.32%." width="790"/>
  <br>
  <em>ViT-B/32 accuracy before and after merging. Each axis represents one task.</em>
</p>

### ✨ Key Contributions

- 📐 **Theory** — We derive a layer-wise bound on task interference that isolates the spectral norm of the weight update.
- 🔧 **Method** — We use [Muon](muon.py) to train independent CLIP experts with frozen zero-shot classifiers.
- 📊 **Experiments** — Muon improves merged accuracy across three CLIP backbones with non-linear fine-tuning, Tangent Task Arithmetic, and OrthoReg.

### Task Arithmetic with Muon

Each task starts from the same pretrained image encoder $\theta_0$. After fine-tuning, we subtract the initial weights from each expert to form its task vector $\tau_t$. We then add the vectors with a shared coefficient $\alpha$.

$$
\tau_t = \theta_t^\star - \theta_0, \qquad
\theta_{\mathrm{merged}} = \theta_0 + \alpha \sum_{t=1}^{8} \tau_t.
$$

The merged encoder uses each task's original zero-shot classifier. Merging requires no further training. The three [methods](methods.py) differ in how they train and evaluate the image encoder.

| Method | What changes |
|---|---|
| Non-linear FT | Train the full image encoder with cross-entropy and evaluate it at the merged weights. |
| [Tangent Task Arithmetic (TTA)](https://github.com/gortizji/tangent_task_arithmetic) | Train and evaluate the first-order approximation of the image features around the pretrained weights. |
| [OrthoReg](https://github.com/lshangge/OrthoReg) | Add an orthogonality penalty on two-dimensional weight updates during non-linear fine-tuning. |

---

## 📊 Results

Eight-task addition results from Table 1. Each cell shows **Abs.Acc. / Norm.Acc.** in percent. The AdamW rows are paper baselines for comparison.

| Method | ViT-B/32 | ViT-B/16 | ViT-L/14 |
|---|:---:|:---:|:---:|
| Non-linear FT + AdamW | 70.32 / 77.56 | 75.39 / 75.39 | 84.07 / 89.19 |
| **Non-linear FT + Muon** | **75.34 / 82.79** | **78.81 / 84.64** | **87.89 / 93.26** |
| TTA + AdamW | 74.68 / 85.27 | 78.97 / 87.48 | 86.19 / 93.14 |
| **TTA + Muon** | **77.41 / 87.39** | **80.72 / 87.98** | **88.03 / 93.78** |
| OrthoReg + AdamW | 73.41 / 93.93 | 77.68 / 93.62 | 88.23 / 100.08 |
| **OrthoReg + Muon** | **78.05 / 102.87** | **82.21 / 102.10** | **89.83 / 107.35** |

**Abs.Acc.** averages the merged encoder's top-1 accuracy across tasks. **Norm.Acc.** divides each task's merged accuracy by its expert accuracy on the same split, then averages the ratios. It can exceed 100% when the merged encoder outperforms the individual experts on average.

---

## 🛠 Installation

Run the commands below from the `Muon-TI/` directory. We use Python 3.10, PyTorch 2.2.2, and OpenCLIP 2.10.1.

```bash
conda create -n muon-ti python=3.10 -y
conda activate muon-ti
python -m pip install -r requirements.txt
```

Use a single CUDA GPU with bfloat16 support for training. For small checks, both scripts accept `--device cpu`. OpenCLIP downloads the OpenAI weights on first use. For offline runs, put the model file (e.g. `ViT-B-32.pt`) in `~/.cache/clip/` or pass `--cache-dir` to both scripts.

---

## 📦 Datasets

We follow the eight-task benchmark from [Task Arithmetic](https://github.com/mlfoundations/task_vectors) and [Tangent Task Arithmetic](https://github.com/gortizji/tangent_task_arithmetic).

**Cars · DTD · EuroSAT · GTSRB · MNIST · RESISC45 · SUN397 · SVHN**

Follow the [dataset preparation instructions](https://github.com/mlfoundations/task_vectors/issues/1) and set `DATA_ROOT` to the shared dataset directory. Torchvision downloads MNIST and SVHN if missing. Only the tasks selected with `--tasks` need to be available.

```bash
export DATA_ROOT=/path/to/datasets
```

<details>
<summary><b>Expected directory layout and validation splits</b></summary>

```text
DATA_ROOT/
├── stanford_cars/
│   ├── devkit/{cars_meta.mat,cars_train_annos.mat}
│   ├── cars_train/
│   ├── cars_test/
│   └── cars_test_annos_withlabels.mat
├── dtd/{train,val}/<class>/
├── EuroSAT_splits/{train,val,test}/<class>/
├── gtsrb/
│   ├── GTSRB/Training/
│   ├── GTSRB/Final_Test/Images/
│   └── GT-final_test.csv
├── MNIST/raw/
├── resisc45/
│   ├── NWPU-RESISC45/<class>/
│   └── resisc45-{train,test}.txt
├── sun397/{train,val}/<class>/
└── svhn/{train,test}_32x32.mat
```

EuroSAT uses its own validation split. For the other tasks, [data.py](data.py) reserves 10% of the training images, up to 5,000, using split seed 0. For DTD and SUN397, the `val` directory contains the **test** images. Keep SUN397's letter prefixes, such as `a_abbey`, and the original EuroSAT class names, such as `AnnualCrop`.

</details>

---

## 🚀 Quick Start

Choose one method and backbone. Use the same settings for training and evaluation. The defaults are `nonlinear` and `ViT-B-32`.

```bash
METHOD=nonlinear # nonlinear, tta, or orthoreg
MODEL=ViT-B-32   # ViT-B-32, ViT-B-16, or ViT-L-14
```

For **TTA + Muon**, set `METHOD=tta`. For **OrthoReg + Muon**, set `METHOD=orthoreg`. Run both steps for each method.

### Step 1 — Fine-tune the experts

```bash
python train.py \
    --method "$METHOD" \
    --model "$MODEL" \
    --data-root "$DATA_ROOT"
```

[train.py](train.py) saves one expert per task. Rerun the command to continue with unfinished tasks. Use `--overwrite` to retrain completed experts. When changing the learning rate or regularization strength, use a fresh `--output-root` for both commands.

### Step 2 — Evaluate the experts and merge

```bash
python evaluate.py \
    --method "$METHOD" \
    --model "$MODEL" \
    --data-root "$DATA_ROOT"
```

[evaluate.py](evaluate.py) measures each expert's test accuracy, merges the task vectors with the [default coefficient](#-key-arguments), and evaluates the merged encoder on all eight test sets.

- Use `--experts-only` to stop after single-task evaluation.
- Use `--select-alpha` to choose the coefficient that maximizes normalized validation accuracy over 0, 0.05, …, 1.0.
- Use `--alpha` to supply a fixed coefficient. With `--alpha 0`, the merged weights equal the pretrained weights.

<details>
<summary><b>Try a shorter two-task run</b></summary>

Use a separate output directory to keep these one-epoch experts apart from the full benchmark.

```bash
python train.py --method orthoreg --data-root "$DATA_ROOT" --tasks MNIST SVHN --epochs 1 --output-root outputs/quick
python evaluate.py --method orthoreg --data-root "$DATA_ROOT" --tasks MNIST SVHN --alpha 0.5 --output-root outputs/quick
```

</details>

---

## 🔧 Key Arguments

| Argument | Default | Description |
|---|:---:|---|
| `--method` | `nonlinear` | `nonlinear`, `tta`, or `orthoreg` |
| `--model` | `ViT-B-32` | OpenAI CLIP backbone |
| `--data-root` | Required | Shared dataset directory |
| `--tasks` | All eight | Space-separated list of task names |
| `--output-root` | `outputs` | Root directory for checkpoints and metrics |
| `--batch-size` | 128 or 64 | Images per forward pass for ViT-B or ViT-L/14 |
| `--num-workers` | 4 | Data loading workers |
| `--epochs` | Per task | Override the training schedule |
| `--muon-lr` | See below | Muon learning rate during training |
| `--ortho-lambda` | 10 | Regularization strength for `--method orthoreg` |
| `--alpha` | See below | Shared merging coefficient |

**Training and merging defaults** are shown as Muon learning rate / $\alpha$.

| Method | ViT-B/32 | ViT-B/16 | ViT-L/14 |
|---|:---:|:---:|:---:|
| `nonlinear` | `1e-4` / 0.25 | `1e-4` / 0.25 | `1e-4` / 0.35 |
| `tta` | `5e-4` / 0.20 | `1e-4` / 0.25 | `1e-4` / 0.35 |
| `orthoreg` | `1e-4` / 0.05 | `1e-4` / 0.05 | `1e-4` / 0.05 |

The defaults follow the training and validation records for the Table 1 runs where available. For TTA on ViT-B/16 and ViT-L/14, the defaults follow Appendix C and have not been verified against the original checkpoints. Use `--select-alpha` to tune the coefficient for a new run.

<details>
<summary><b>Training settings for Table 1</b></summary>

| Parameter group | Optimizer | Settings |
|---|---|---|
| Transformer matrices, flattened patch convolution, final visual projection | Muon | Nesterov momentum 0.95, five quintic Newton–Schulz iterations |
| Class embedding, normalization parameters, biases | AdamW | Learning rate `1e-5`, betas (0.9, 0.95), epsilon `1e-10` |

The Table 1 runs used Muon for the patch convolution and final projection, which Appendix C.2 groups with AdamW. The two-dimensional positional embedding uses AdamW for non-linear FT and OrthoReg. The original TTA parameter list assigns it to Muon.

TTA uses a Jacobian–vector product to compute $f(x;\theta_0) + J_{\theta_0}(x)(\theta - \theta_0)$ before feature normalization. OrthoReg sums the unsquared Frobenius norms of the Gram residuals, using the smaller of the two Gram matrices for each two-dimensional weight update.

Both groups use weight decay 0.1, 500 warm-up steps, and cosine decay. We clip the gradient norm to 1.0 and set the training seed to 1993. For a smaller memory footprint, choose a batch size that divides 128. The trainer accumulates gradients for 128 images per update and processes the remaining images at the end of each epoch.

| Task | Cars | DTD | EuroSAT | GTSRB | MNIST | RESISC45 | SUN397 | SVHN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Epochs | 35 | 76 | 12 | 11 | 5 | 15 | 14 | 4 |

For comparisons with Table 1, use CUDA and the default batch sizes. Numerical differences across devices can change predictions near a decision boundary.

</details>

---

## 📁 Checkpoints

Each expert checkpoint stores the method, image encoder weights, frozen classifier, and class names. The original non-linear paths remain valid.

| Method | Expert checkpoint |
|---|---|
| Non-linear FT | `outputs/<model>/<task>.pt` |
| TTA | `outputs/<model>/tta/<task>.pt` |
| OrthoReg | `outputs/<model>/orthoreg/<task>.pt` |

Evaluation writes the following files in a `<task1>+<task2>+…/` directory next to the experts.

| File | Contents |
|---|---|
| `merged.pt` | Merged image encoder, task heads, class names, and coefficient |
| `metrics.json` | Per-task accuracy, Abs.Acc., and Norm.Acc. as fractions |
| `experts.json` | Single-task accuracies from `--experts-only` |

<details>
<summary><b>Load a merged checkpoint</b></summary>

Use the output path printed by `evaluate.py`. Construct the encoder **before** loading the merged weights so TTA keeps the correct pretrained expansion point.

```python
import open_clip
import torch
from methods import TaskEncoder

checkpoint = torch.load("path/to/merged.pt", map_location="cpu", weights_only=True)
model, _, preprocess = open_clip.create_model_and_transforms(
    checkpoint["model"], pretrained="openai"
)
encoder = TaskEncoder(model.visual.eval(), checkpoint.get("method", "nonlinear")).eval()
encoder.visual.load_state_dict(checkpoint["visual"])
heads = checkpoint["heads"]
classes = checkpoint["classes"]

# Given a batch of preprocessed images and one of the merged tasks:
@torch.no_grad()
def predict(images, task):
    features = torch.nn.functional.normalize(encoder(images), dim=-1)
    labels = (features @ heads[task].T).argmax(dim=-1)
    return [classes[task][i] for i in labels.tolist()]
```

</details>

---

## 📝 Citation

If you use this work, please cite our paper.

```bibtex
@misc{liu2026muonti,
  title  = {When {Muon} Meets Task Interference: A Spectral Perspective on Continual Learning and Model Merging},
  author = {Liu, Shangge and Yin, Yuehan and Shi, Yinghuan and Wang, Lei and Li, Wenbin},
  year   = {2026}
}
```

---

## 📞 Contact

Please open a GitHub issue if you have questions about the code or need help reproducing the results.

---

## 📬 Acknowledgements

Our implementation builds on [Muon](https://github.com/KellerJordan/Muon), [Task Arithmetic](https://github.com/mlfoundations/task_vectors), [Tangent Task Arithmetic](https://github.com/gortizji/tangent_task_arithmetic), [OrthoReg](https://github.com/lshangge/OrthoReg), and [OpenCLIP](https://github.com/mlfoundations/open_clip). We thank the authors for sharing their code. See [LICENSE](LICENSE) for the MIT notices.

---

*For continual learning, we similarly use Muon for eligible adapter matrices and AdamW for the remaining trainable parameters.*
