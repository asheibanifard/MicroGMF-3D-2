"""
CUDA environment verification.

Run before training to confirm PyTorch can see the GPU and
that the installed CUDA build matches the driver version.

    python scripts/check_cuda.py
"""

from __future__ import annotations

import sys
import torch


def main() -> None:
    print(f"Python        : {sys.version.split()[0]}")
    print(f"PyTorch       : {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\nNo CUDA device found.")
        print("  - If you have a GPU, check that the nvidia driver is installed:")
        print("      nvidia-smi")
        print("  - Ensure you installed the CUDA build of PyTorch:")
        print("      pip install -r requirements.txt")
        print("  - For CPU-only training set  train.precision: '32-true'  in params.yaml")
        sys.exit(1)

    n = torch.cuda.device_count()
    print(f"GPU count     : {n}")
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / 1024 ** 3
        print(f"\n  GPU {i}: {props.name}")
        print(f"    VRAM        : {mem_gb:.1f} GB")
        print(f"    CUDA cap    : {props.major}.{props.minor}")
        print(f"    Multi-proc  : {props.multi_processor_count}")

    print(f"\nCUDA version  : {torch.version.cuda}")
    print(f"cuDNN version : {torch.backends.cudnn.version()}")
    print(f"cuDNN enabled : {torch.backends.cudnn.enabled}")

    # Quick tensor round-trip on the first GPU
    print("\nRunning GPU tensor smoke test...")
    device = torch.device("cuda:0")
    x = torch.randn(1024, 1024, device=device)
    y = x @ x.T
    print(f"  Matrix multiply (1024×1024) on {device}: OK  — result shape {y.shape}")

    # AMP check
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        z = x @ x.T
    print(f"  AMP float16 matmul: OK  — dtype {z.dtype}")

    print("\nAll checks passed. Set  train.precision: '16-mixed'  in params.yaml for AMP training.")


if __name__ == "__main__":
    main()
