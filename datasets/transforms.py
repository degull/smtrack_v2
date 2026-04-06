# datasets/transforms.py

from __future__ import annotations

import random
from typing import Callable, Optional, Sequence, Tuple

import torch
import torchvision.transforms.functional as TF
from PIL import Image


def _is_pil_image(x) -> bool:
    return isinstance(x, Image.Image)


def _is_tensor_image(x) -> bool:
    return isinstance(x, torch.Tensor) and x.dim() == 3


def _to_tensor_if_needed(x):
    if _is_pil_image(x):
        return TF.to_tensor(x)
    if _is_tensor_image(x):
        return x
    raise TypeError(f"Expected PIL.Image or torch.Tensor [C,H,W], got {type(x)}")


class ComposePair:
    """
    Compose pair-wise transforms.

    Input:
        template, search

    Output:
        transformed template, transformed search
    """

    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, template, search):
        for t in self.transforms:
            template, search = t(template, search)
        return template, search

    def __repr__(self) -> str:
        fmt = self.__class__.__name__ + "("
        for t in self.transforms:
            fmt += f"\n  {t}"
        fmt += "\n)"
        return fmt


class ToTensorPair:
    """
    Convert PIL images to tensors.
    If already tensors, keep as-is.
    """

    def __call__(self, template, search):
        template = _to_tensor_if_needed(template)
        search = _to_tensor_if_needed(search)
        return template, search

    def __repr__(self) -> str:
        return "ToTensorPair()"


class NormalizePair:
    """
    Normalize tensor images with mean/std.
    """

    def __init__(
        self,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        self.mean = mean
        self.std = std

    def __call__(self, template, search):
        template = _to_tensor_if_needed(template)
        search = _to_tensor_if_needed(search)

        template = TF.normalize(template, self.mean, self.std)
        search = TF.normalize(search, self.mean, self.std)
        return template, search

    def __repr__(self) -> str:
        return f"NormalizePair(mean={self.mean}, std={self.std})"


class RandomHorizontalFlipPair:
    """
    Apply horizontal flip to both template and search with probability p.
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, template, search):
        if random.random() < self.p:
            template = TF.hflip(template)
            search = TF.hflip(search)
        return template, search

    def __repr__(self) -> str:
        return f"RandomHorizontalFlipPair(p={self.p})"


class RandomGrayscalePair:
    """
    Convert both images to grayscale with probability p.
    Output remains 3-channel.
    """

    def __init__(self, p: float = 0.2):
        self.p = p

    def __call__(self, template, search):
        if random.random() < self.p:
            template = TF.rgb_to_grayscale(template, num_output_channels=3)
            search = TF.rgb_to_grayscale(search, num_output_channels=3)
        return template, search

    def __repr__(self) -> str:
        return f"RandomGrayscalePair(p={self.p})"


class ColorJitterPair:
    """
    Apply same color jitter parameters to both template and search.
    """

    def __init__(
        self,
        p: float = 0.8,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.05,
    ):
        self.p = p
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def _sample_factor(self, amount: float, center: float = 1.0):
        if amount <= 0:
            return center
        low = max(0.0, center - amount)
        high = center + amount
        return random.uniform(low, high)

    def _sample_hue(self, amount: float):
        if amount <= 0:
            return 0.0
        return random.uniform(-amount, amount)

    def __call__(self, template, search):
        if random.random() >= self.p:
            return template, search

        brightness_factor = self._sample_factor(self.brightness, center=1.0)
        contrast_factor = self._sample_factor(self.contrast, center=1.0)
        saturation_factor = self._sample_factor(self.saturation, center=1.0)
        hue_factor = self._sample_hue(self.hue)

        fn_ids = [0, 1, 2, 3]
        random.shuffle(fn_ids)

        for fn_id in fn_ids:
            if fn_id == 0 and self.brightness > 0:
                template = TF.adjust_brightness(template, brightness_factor)
                search = TF.adjust_brightness(search, brightness_factor)
            elif fn_id == 1 and self.contrast > 0:
                template = TF.adjust_contrast(template, contrast_factor)
                search = TF.adjust_contrast(search, contrast_factor)
            elif fn_id == 2 and self.saturation > 0:
                template = TF.adjust_saturation(template, saturation_factor)
                search = TF.adjust_saturation(search, saturation_factor)
            elif fn_id == 3 and self.hue > 0:
                template = TF.adjust_hue(template, hue_factor)
                search = TF.adjust_hue(search, hue_factor)

        return template, search

    def __repr__(self) -> str:
        return (
            "ColorJitterPair("
            f"p={self.p}, brightness={self.brightness}, contrast={self.contrast}, "
            f"saturation={self.saturation}, hue={self.hue})"
        )


class IdentityPair:
    """
    Do nothing transform.
    """

    def __call__(self, template, search):
        return template, search

    def __repr__(self) -> str:
        return "IdentityPair()"


def build_train_transforms(cfg):
    """
    Build train transforms from config.

    Recommended order:
        optional PIL ops -> ToTensor -> tensor ops -> Normalize
    """
    transforms = [
        RandomHorizontalFlipPair(p=cfg.data.horizontal_flip_prob),
        ColorJitterPair(
            p=cfg.data.color_jitter_prob,
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        ),
        ToTensorPair(),
        RandomGrayscalePair(p=cfg.data.grayscale_prob),
        NormalizePair(mean=cfg.data.mean, std=cfg.data.std),
    ]
    return ComposePair(transforms)


def build_eval_transforms(cfg):
    """
    Build eval/test transforms.
    """
    transforms = [
        ToTensorPair(),
        NormalizePair(mean=cfg.data.mean, std=cfg.data.std),
    ]
    return ComposePair(transforms)


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from configs.default import get_config
    from utils.dummy_input import get_dummy_template_search

    cfg = get_config()

    train_tf = build_train_transforms(cfg)
    eval_tf = build_eval_transforms(cfg)

    template, search = get_dummy_template_search(
        batch_size=1,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    # dummy_input returns batched tensors [B,C,H,W], so here we test single images
    template = template[0]
    search = search[0]

    t1, s1 = train_tf(template, search)
    t2, s2 = eval_tf(template, search)

    print("=== transforms.py test ===")
    print("train template :", t1.shape, t1.dtype, t1.min().item(), t1.max().item())
    print("train search   :", s1.shape, s1.dtype, s1.min().item(), s1.max().item())
    print("eval template  :", t2.shape, t2.dtype, t2.min().item(), t2.max().item())
    print("eval search    :", s2.shape, s2.dtype, s2.min().item(), s2.max().item())