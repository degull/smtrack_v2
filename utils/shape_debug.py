# utils/shape_debug.py

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence, Union

import torch


TensorLike = Union[torch.Tensor, None]


def _to_float_tensor(x: torch.Tensor) -> torch.Tensor:
    """
    Safely cast tensor to float for stats computation.
    """
    if x.is_floating_point():
        return x.detach()
    return x.detach().float()


def _numel_str(x: torch.Tensor) -> str:
    return f"{x.numel():,}"


def _shape_str(x: torch.Tensor) -> str:
    return str(list(x.shape))


def _device_str(x: torch.Tensor) -> str:
    return str(x.device)


def _dtype_str(x: torch.Tensor) -> str:
    return str(x.dtype).replace("torch.", "")


def _stats_dict(x: torch.Tensor) -> Dict[str, Any]:
    """
    Basic numeric stats for a tensor.
    """
    y = _to_float_tensor(x)

    if y.numel() == 0:
        return {
            "min": "n/a",
            "max": "n/a",
            "mean": "n/a",
            "std": "n/a",
        }

    return {
        "min": float(y.min().item()),
        "max": float(y.max().item()),
        "mean": float(y.mean().item()),
        "std": float(y.std(unbiased=False).item()),
    }


def _format_float(v: Any, digits: int = 4) -> str:
    if isinstance(v, str):
        return v
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def tensor_summary(
    x: TensorLike,
    name: str = "tensor",
    print_values: bool = False,
    max_values: int = 10,
    digits: int = 4,
) -> str:
    """
    Return a one-block human-readable summary string for a tensor.

    Args:
        x: torch.Tensor or None
        name: display name
        print_values: whether to show first few flattened values
        max_values: max number of displayed values
        digits: float print precision
    """
    if x is None:
        return f"[{name}] None"

    if not isinstance(x, torch.Tensor):
        return f"[{name}] not a torch.Tensor | type={type(x)} | value={x}"

    stats = _stats_dict(x)
    lines = [
        f"[{name}]",
        f"  shape   : {_shape_str(x)}",
        f"  dtype   : {_dtype_str(x)}",
        f"  device  : {_device_str(x)}",
        f"  numel   : {_numel_str(x)}",
        f"  requires_grad : {x.requires_grad}",
        f"  min/max : {_format_float(stats['min'], digits)} / {_format_float(stats['max'], digits)}",
        f"  mean/std: {_format_float(stats['mean'], digits)} / {_format_float(stats['std'], digits)}",
    ]

    if print_values:
        flat = x.detach().flatten()
        shown = flat[:max_values].cpu().tolist()
        shown = [_format_float(v, digits) for v in shown]
        lines.append(f"  values[:{max_values}] : {shown}")

    return "\n".join(lines)


def print_tensor(
    x: TensorLike,
    name: str = "tensor",
    print_values: bool = False,
    max_values: int = 10,
    digits: int = 4,
) -> None:
    """
    Print summary for one tensor.
    """
    print(tensor_summary(
        x=x,
        name=name,
        print_values=print_values,
        max_values=max_values,
        digits=digits,
    ))


def print_tensors(
    tensors: Dict[str, TensorLike],
    print_values: bool = False,
    max_values: int = 10,
    digits: int = 4,
    title: Optional[str] = None,
) -> None:
    """
    Print summaries for multiple tensors in a dict.
    """
    if title is not None:
        print(f"\n=== {title} ===")

    for name, x in tensors.items():
        print_tensor(
            x=x,
            name=name,
            print_values=print_values,
            max_values=max_values,
            digits=digits,
        )


def assert_shape(
    x: torch.Tensor,
    expected: Sequence[Optional[int]],
    name: str = "tensor",
) -> None:
    """
    Assert tensor shape with support for wildcard None.

    Example:
        assert_shape(x, [B, N, C], "tokens")
        assert_shape(x, [None, 256, 256], "heatmap")
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} is not a torch.Tensor: {type(x)}")

    actual = list(x.shape)
    expected = list(expected)

    if len(actual) != len(expected):
        raise AssertionError(
            f"{name} shape rank mismatch: expected {expected}, got {actual}"
        )

    for i, (a, e) in enumerate(zip(actual, expected)):
        if e is None:
            continue
        if a != e:
            raise AssertionError(
                f"{name} shape mismatch at dim {i}: expected {expected}, got {actual}"
            )


def assert_ndim(x: torch.Tensor, ndim: int, name: str = "tensor") -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} is not a torch.Tensor: {type(x)}")
    if x.dim() != ndim:
        raise AssertionError(f"{name} ndim mismatch: expected {ndim}, got {x.dim()} | shape={list(x.shape)}")


def assert_finite(x: torch.Tensor, name: str = "tensor") -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} is not a torch.Tensor: {type(x)}")
    if not torch.isfinite(x).all():
        raise AssertionError(f"{name} contains inf or nan values")


def compare_shapes(
    x: torch.Tensor,
    y: torch.Tensor,
    x_name: str = "x",
    y_name: str = "y",
) -> None:
    """
    Print compact shape comparison.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("Both inputs must be torch.Tensor")
    print(f"[shape compare] {x_name}: {list(x.shape)} | {y_name}: {list(y.shape)}")


def print_model_output(output: Any, name: str = "output", indent: int = 0) -> None:
    """
    Recursively print model outputs.
    Useful when forward returns tensor / tuple / list / dict.
    """
    prefix = " " * indent

    if isinstance(output, torch.Tensor):
        print(prefix + tensor_summary(output, name=name))
        return

    if output is None:
        print(prefix + f"[{name}] None")
        return

    if isinstance(output, dict):
        print(prefix + f"[{name}] dict(len={len(output)})")
        for k, v in output.items():
            print_model_output(v, name=str(k), indent=indent + 2)
        return

    if isinstance(output, (list, tuple)):
        print(prefix + f"[{name}] {type(output).__name__}(len={len(output)})")
        for i, v in enumerate(output):
            print_model_output(v, name=f"{name}[{i}]", indent=indent + 2)
        return

    print(prefix + f"[{name}] type={type(output)} | value={output}")


def inspect_batch(batch: Dict[str, Any], title: str = "batch") -> None:
    """
    Print tensor/non-tensor info inside a batch dict.
    """
    print(f"\n=== Inspect {title} ===")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print_tensor(v, name=k)
        else:
            print(f"[{k}] type={type(v)} | value={v}")


def quick_check(
    x: torch.Tensor,
    name: str = "tensor",
    expected_ndim: Optional[int] = None,
    expected_shape: Optional[Sequence[Optional[int]]] = None,
    finite: bool = True,
    print_summary: bool = True,
) -> None:
    """
    Common one-shot validation utility.
    """
    if expected_ndim is not None:
        assert_ndim(x, expected_ndim, name=name)
    if expected_shape is not None:
        assert_shape(x, expected_shape, name=name)
    if finite:
        assert_finite(x, name=name)
    if print_summary:
        print_tensor(x, name=name)


if __name__ == "__main__":
    # ---------------------------------------------------------
    # Standalone sanity test
    # ---------------------------------------------------------
    a = torch.randn(2, 64, 256)
    b = torch.randn(8, 3, 128, 128)
    c = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    print_tensor(a, name="tokens")
    print()
    print_tensor(b, name="template")
    print()
    print_tensors(
        {
            "tokens": a,
            "template": b,
            "small": c,
            "none_case": None,
        },
        title="Multiple Tensor Debug",
    )

    print("\n=== Shape Assertions ===")
    assert_ndim(a, 3, "tokens")
    assert_shape(a, [2, 64, 256], "tokens")
    assert_shape(b, [8, 3, 128, 128], "template")
    assert_finite(c, "small")
    print("All checks passed.")

    print("\n=== Model Output Recursion Test ===")
    dummy_output = {
        "feat": a,
        "pred": {
            "bbox": torch.randn(2, 4),
            "score": torch.randn(2, 1),
        },
        "aux": [torch.randn(2, 16), None],
    }
    print_model_output(dummy_output, name="forward_output")