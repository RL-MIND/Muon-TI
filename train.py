"""Train one independent Muon expert per task from the same CLIP weights."""

import math
import random

import numpy as np
import open_clip
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from common import classify, load_clip, make_parser, parse_args, save_checkpoint
from data import EPOCHS, get_dataset
from methods import TaskEncoder
from muon import MuonWithAuxAdamW
from prompts import TEMPLATES


@torch.no_grad()
def build_head(model, task, classes, device):
    """Average normalized prompt embeddings and apply CLIP's logit scale."""
    model.eval()
    rows = []
    for name in tqdm(classes, desc=f"{task} zero-shot classifier"):
        prompts = [template(name) for template in TEMPLATES[task]]
        tokens = open_clip.tokenize(prompts).to(device)
        features = F.normalize(model.encode_text(tokens), dim=-1)
        rows.append(F.normalize(features.mean(dim=0), dim=0))
    return torch.stack(rows).float() * model.logit_scale.exp()


def lr_factor(step, total_steps):
    if step < 500:
        return (step + 1) / 500
    progress = (step - 500) / max(1, total_steps - 500)
    return (1 + math.cos(math.pi * progress)) / 2


def train_expert(args, task, model, transform):
    random.seed(1993)
    np.random.seed(1993)
    torch.manual_seed(1993)
    dataset, classes = get_dataset(args.data_root, task, "train", transform)
    head = build_head(model, task, classes, args.device)
    # Match the fixed single-rank sampling order of the reference training run.
    sampler = DistributedSampler(dataset, num_replicas=1, rank=0, seed=0)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    visual = model.visual.train()
    encoder = TaskEncoder(visual, args.method)
    optimizer = MuonWithAuxAdamW(visual, args.method, args.muon_lr)
    epochs = args.epochs or EPOCHS[task]
    accumulation = 128 // args.batch_size
    total_steps = epochs * math.ceil(len(loader) / accumulation)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total_steps)
    )

    for epoch in range(epochs):
        progress = tqdm(loader, desc=f"{task} {epoch + 1}/{epochs}")
        for index, (images, labels) in enumerate(progress, start=1):
            images = images.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)
            loss = F.cross_entropy(classify(encoder, images, head), labels)
            if args.method == "orthoreg":
                loss = loss + args.ortho_lambda * encoder.orthoreg_loss()
            # The original ViT-L/14 update sums two 64-image losses. Preserve
            # the gradient scale when a smaller physical batch is requested.
            group_start = (index - 1) // accumulation * 128
            group_size = min(128, len(dataset) - group_start)
            weight = len(labels) / group_size * math.ceil(group_size / args.reference_batch)
            (loss * weight).backward()
            if index % accumulation == 0 or index == len(loader):
                torch.nn.utils.clip_grad_norm_(visual.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            if index % 100 == 0 or index == len(loader):
                progress.set_postfix(loss=f"{loss.item():.4f}")

    save_checkpoint(
        {
            "model": args.model,
            "method": args.method,
            "muon_lr": args.muon_lr,
            "ortho_lambda": args.ortho_lambda,
            "task": task,
            "epochs": epochs,
            "classes": classes,
            "visual": visual.state_dict(),
            "head": head.cpu(),
        },
        args.run_dir / f"{task}.pt",
    )


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--muon-lr", type=float, help="Override the default Muon learning rate")
    parser.add_argument("--ortho-lambda", type=float, help="OrthoReg coefficient (default: 10)")
    parser.add_argument("--epochs", type=int, help="Override the per-task training schedule")
    parser.add_argument("--overwrite", action="store_true", help="Retrain completed tasks")
    args = parse_args(parser)
    if 128 % args.batch_size:
        parser.error("Training batch size must divide 128.")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.muon_lr is None:
        args.muon_lr = 5e-4 if (args.method, args.model) == ("tta", "ViT-B-32") else 1e-4
    if not math.isfinite(args.muon_lr) or args.muon_lr <= 0:
        parser.error("--muon-lr must be positive and finite.")
    if args.ortho_lambda is not None and args.method != "orthoreg":
        parser.error("--ortho-lambda requires --method orthoreg.")
    if args.method == "orthoreg":
        if args.ortho_lambda is None:
            args.ortho_lambda = 10.0
        if not math.isfinite(args.ortho_lambda) or args.ortho_lambda < 0:
            parser.error("--ortho-lambda must be nonnegative and finite.")

    print(f"{args.method} / {args.model} / Muon lr={args.muon_lr:g} / {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    model, transform, _ = load_clip(args)
    base = {name: value.clone() for name, value in model.visual.state_dict().items()}
    model.requires_grad_(False).to(args.device)
    model.visual.requires_grad_(True)
    for task in args.tasks:
        path = args.run_dir / f"{task}.pt"
        if path.exists() and not args.overwrite:
            print(f"Skipping existing expert {path}")
            continue
        model.visual.load_state_dict(base)
        train_expert(args, task, model, transform)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
