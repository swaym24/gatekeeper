"""Model definition and image transforms, shared by training, evaluation and the API.
Kept free of pandas/scikit-learn so the API container stays small."""
from __future__ import annotations

import io
import random

import timm
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def pick_device() -> str:
    """NVIDIA GPU -> Apple Silicon GPU (MPS) -> CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RandomDownscale:
    """Shrink then enlarge again: imitates low-resolution exports from PACS or viewers."""
    def __init__(self, p=0.3, lo=64, hi=160):
        self.p, self.lo, self.hi = p, lo, hi

    def __call__(self, im):
        if random.random() >= self.p:
            return im
        w, h = im.size
        s = random.randint(self.lo, self.hi)
        return im.resize((s, s), Image.BILINEAR).resize((w, h), Image.BILINEAR)


class RandomJPEG:
    """Re-save at low JPEG quality: imitates compressed exports."""
    def __init__(self, p=0.3, lo=15, hi=60):
        self.p, self.lo, self.hi = p, lo, hi

    def __call__(self, im):
        if random.random() >= self.p:
            return im
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=random.randint(self.lo, self.hi))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


class RandomGrayNoise:
    """Grayscale sensor noise on a [0,1] tensor (same on all 3 channels, as in a real X-ray)."""
    def __init__(self, p=0.4, max_sigma=0.08):
        self.p, self.max_sigma = p, max_sigma

    def __call__(self, x):
        if random.random() >= self.p:
            return x
        n = torch.randn(1, *x.shape[1:]) * random.uniform(0.01, self.max_sigma)
        return (x + n).clamp(0, 1)


def make_tf(train: bool, size: int = 224, robust: bool = False):
    if train:
        aug = [T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)), T.RandomHorizontalFlip(),
               T.RandomRotation(15), T.ColorJitter(brightness=0.3, contrast=0.3)]
        if robust:  # differences between hospitals: blur, low resolution, compression, noise
            aug += [T.RandomApply([T.GaussianBlur(5, sigma=(0.3, 2.0))], p=0.3), RandomDownscale(), RandomJPEG()]
            return T.Compose(aug + [T.ToTensor(), RandomGrayNoise(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    else:
        aug = [T.Resize((size, size))]  # images are already letterboxed squares: keep the whole field
    return T.Compose(aug + [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def build_model(n_classes: int, arch: str = "efficientnet_b0", pretrained: bool = True) -> nn.Module:
    return timm.create_model(arch, pretrained=pretrained, num_classes=n_classes, drop_rate=0.3)


class Ensemble(nn.Module):
    """Averages the probabilities of several models; returns log-probabilities so it can be
    used anywhere a single model's logits are expected (softmax of the output = averaged probs)."""
    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        p = torch.stack([torch.softmax(m(x).float(), 1) for m in self.members]).mean(0)
        return p.clamp_min(1e-8).log()


def load_model(path, device: str = "cpu"):
    """Load models/<name>.pt. If it is an ensemble file, load and average its members.
    Returns (model in eval mode on device, checkpoint dict)."""
    from pathlib import Path
    path = Path(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "ensemble" in ck:
        members = []
        for name in ck["ensemble"]:
            m, sub = load_model(path.parent / f"{name}.pt", device)
            members.append(m)
        ck = {**sub, **ck}
        return Ensemble(members).eval().to(device), ck
    m = build_model(len(ck["classes"]), ck["arch"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(device), ck


def gradcam(model: nn.Module, x: torch.Tensor, target: int):
    """Grad-CAM heatmap (H x W, 0..1, numpy) for class `target` on the last feature map.
    For an ensemble, the members' maps are averaged."""
    import numpy as np
    import torch.nn.functional as F
    if hasattr(model, "members"):
        c = np.mean([gradcam(m, x, target) for m in model.members], 0)
        return c / (c.max() + 1e-8)
    layer = getattr(model, "bn2", None) or getattr(model, "conv_head")
    store = {}
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    with torch.enable_grad():
        x = x.detach().clone().requires_grad_(True)
        out = model(x)
        h.remove()
        a = store["a"]
        g = torch.autograd.grad(out[0, target], a)[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().float().cpu().numpy()
