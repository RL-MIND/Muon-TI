"""Shared command-line options and CLIP utilities."""

import argparse
from pathlib import Path

import open_clip
import torch
from torch.nn import functional as F

from data import EPOCHS

MODELS = ("ViT-B-32", "ViT-B-16", "ViT-L-14")
DEFAULT_ALPHA = {
    "nonlinear": {"ViT-B-32": 0.25, "ViT-B-16": 0.25, "ViT-L-14": 0.35},
    "tta": {"ViT-B-32": 0.20, "ViT-B-16": 0.25, "ViT-L-14": 0.35},
    "orthoreg": dict.fromkeys(MODELS, 0.05),
}


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--model", choices=MODELS, default="ViT-B-32")
    parser.add_argument("--method", choices=DEFAULT_ALPHA, default="nonlinear")
    parser.add_argument("--tasks", nargs="+", choices=EPOCHS, default=list(EPOCHS))
    parser.add_argument("--batch-size", type=int, help="Images per forward pass")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-dir", help="Directory for the OpenAI CLIP weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def parse_args(parser):
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Each task can occur only once.")
    args.reference_batch = 64 if args.model == "ViT-L-14" else 128
    if args.batch_size is None:
        args.batch_size = args.reference_batch
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers must be nonnegative.")
    args.run_dir = args.output_root / args.model
    # Keep the original paths for existing non-linear checkpoints.
    if args.method != "nonlinear":
        args.run_dir = args.run_dir / args.method
    return args


def load_clip(args):
    return open_clip.create_model_and_transforms(
        args.model, pretrained="openai", cache_dir=args.cache_dir
    )


def classify(visual, images, head):
    return F.linear(F.normalize(visual(images), dim=-1), head)


def save_checkpoint(payload, path):
    # An interrupted save should never look like a finished expert.
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
