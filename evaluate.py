"""Evaluate the experts, add their task vectors, and score the merged encoder."""

import json
import math
from statistics import mean

import torch
from torch.utils.data import DataLoader

from common import DEFAULT_ALPHA, classify, load_clip, make_parser, parse_args, save_checkpoint
from data import get_dataset
from methods import TaskEncoder


def make_loader(args, task, split, transform, expected_classes):
    dataset, classes = get_dataset(args.data_root, task, split, transform)
    if classes != expected_classes:
        raise ValueError(f"{task} {split} labels differ from the training checkpoint.")
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )


@torch.no_grad()
def accuracy(encoder, head, loader, device):
    head = head.to(device)
    correct = 0
    for images, labels in loader:
        logits = classify(encoder, images.to(device, non_blocking=True), head)
        correct += (logits.argmax(1).cpu() == labels).sum().item()
    return correct / len(loader.dataset)


def merge(base, delta, alpha):
    """Apply a shared coefficient to the sum of task vectors."""
    return {
        name: value + alpha * delta[name] if name in delta else value
        for name, value in base.items()
    }


def metrics(merged, experts):
    ratios = {}
    for task, score in merged.items():
        if experts[task] == 0:
            raise ValueError(f"Cannot normalize by zero expert accuracy on {task}.")
        ratios[task] = score / experts[task]
    return {
        "experts": experts,
        "merged": merged,
        "normalized": ratios,
        "abs_acc": mean(merged.values()),
        "norm_acc": mean(ratios.values()),
    }


def select_alpha(encoder, base, delta, heads, loaders, experts, device):
    best_score = -1
    for i in range(21):
        alpha = i / 20
        encoder.visual.load_state_dict(merge(base, delta, alpha))
        scores = {
            task: accuracy(encoder, heads[task], loader, device)
            for task, loader in loaders.items()
        }
        score = metrics(scores, experts)["norm_acc"]
        print(f"Validation alpha={alpha:.2f}  Norm.Acc. {score:.2%}", flush=True)
        if score > best_score:
            best_alpha, best_score = alpha, score
    return best_alpha


def main():
    parser = make_parser(__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--experts-only", action="store_true", help="Skip merging")
    mode.add_argument("--alpha", type=float, help="Override the method's merging coefficient")
    mode.add_argument("--select-alpha", action="store_true", help="Choose alpha on validation data")
    args = parse_args(parser)
    if args.alpha is not None and not math.isfinite(args.alpha):
        parser.error("--alpha must be finite.")
    paths = {task: args.run_dir / f"{task}.pt" for task in args.tasks}
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Missing {path}. Train the requested experts first.")

    model, _, transform = load_clip(args)
    visual = model.visual.eval()
    del model
    if not args.experts_only:
        base = {k: v.clone() for k, v in visual.state_dict().items()}
        delta = {k: torch.zeros_like(v) for k, v in base.items() if v.is_floating_point()}
    # Capture the TTA expansion point once, before loading any expert or merge.
    encoder = TaskEncoder(visual, args.method).to(args.device).eval()

    heads, classes = {}, {}
    test_loaders, val_loaders = {}, {}
    test_experts, val_experts = {}, {}
    for task, path in paths.items():
        expert = torch.load(path, map_location="cpu", weights_only=True)
        if expert["model"] != args.model or expert["task"] != task:
            raise ValueError(f"Wrong model or task in {path}")
        if expert.get("method", "nonlinear") != args.method:
            raise ValueError(f"Wrong fine-tuning method in {path}")
        visual.load_state_dict(expert["visual"])
        heads[task], classes[task] = expert["head"], expert["classes"]
        if not args.experts_only:
            for name in delta:
                delta[name].add_(expert["visual"][name] - base[name])
        del expert

        test_loaders[task] = make_loader(args, task, "test", transform, classes[task])
        test_experts[task] = accuracy(encoder, heads[task], test_loaders[task], args.device)
        print(f"{task} expert {test_experts[task]:.2%}", flush=True)
        if args.select_alpha:
            val_loaders[task] = make_loader(args, task, "val", transform, classes[task])
            val_experts[task] = accuracy(encoder, heads[task], val_loaders[task], args.device)

    output = args.run_dir / "+".join(args.tasks)
    output.mkdir(exist_ok=True)
    if args.experts_only:
        report = {"model": args.model, "method": args.method, "experts": test_experts}
        (output / "experts.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved results in {output}")
        return

    if args.select_alpha:
        alpha = select_alpha(encoder, base, delta, heads, val_loaders, val_experts, args.device)
    else:
        alpha = DEFAULT_ALPHA[args.method][args.model] if args.alpha is None else args.alpha
    print(f"Merge coefficient {alpha:g}")
    merged = merge(base, delta, alpha)
    visual.load_state_dict(merged)
    scores = {}
    for task, loader in test_loaders.items():
        scores[task] = accuracy(encoder, heads[task], loader, args.device)
        print(f"{task} merged {scores[task]:.2%}", flush=True)
    report = {
        "model": args.model,
        "method": args.method,
        "alpha": alpha,
        **metrics(scores, test_experts),
    }
    save_checkpoint(
        {
            "model": args.model,
            "method": args.method,
            "alpha": alpha,
            "visual": merged,
            "heads": heads,
            "classes": classes,
        },
        output / "merged.pt",
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Abs.Acc. {report['abs_acc']:.2%}  Norm.Acc. {report['norm_acc']:.2%}")
    print(f"Saved results in {output}")


if __name__ == "__main__":
    main()
