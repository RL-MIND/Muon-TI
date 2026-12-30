"""Task Arithmetic, Tangent Task Arithmetic, and OrthoReg for CLIP."""

from copy import deepcopy

import torch
from torch import nn
from torch.func import functional_call, jvp


class TaskEncoder(nn.Module):
    """Wrap the pretrained visual tower before loading any expert weights."""

    def __init__(self, visual, method):
        super().__init__()
        self.visual = visual
        self.method = method
        if method == "tta" or (method == "orthoreg" and visual.training):
            self.reference = deepcopy(visual).requires_grad_(False).eval()

    def forward(self, images):
        if self.method != "tta":
            return self.visual(images)

        # Linearize the image features, before normalization and classification.
        base = dict(self.reference.named_parameters())
        delta = {name: p - base[name] for name, p in self.visual.named_parameters()}

        def features(params):
            return functional_call(self.reference, params, (images,))

        # Fused attention kernels in PyTorch 2.2 do not support forward AD.
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=False, enable_math=True
        ):
            output, tangent = jvp(features, (base,), (delta,))
        return output + tangent

    def orthoreg_loss(self):
        """Sum the Frobenius residuals on the smaller Gram matrix of each 2D update."""
        base = dict(self.reference.named_parameters())
        loss = 0.0
        for name, p in self.visual.named_parameters():
            if p.requires_grad and p.ndim == 2:
                delta = p - base[name]
                if delta.shape[0] < delta.shape[1]:
                    delta = delta.T
                gram = delta.T @ delta
                identity = torch.eye(gram.shape[0], device=p.device, dtype=p.dtype)
                loss = loss + torch.linalg.matrix_norm(gram - identity, ord="fro")
        return loss
