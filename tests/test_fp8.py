
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchao.float8 import (
    Float8LinearConfig,
    convert_to_float8_training,
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)

    print("GPU:", props.name)
    print("Compute capability:", f"{props.major}.{props.minor}")

    if (props.major, props.minor) < (8, 9):
        raise RuntimeError("GPU architecture is below the expected FP8 baseline.")

    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.GELU(),
        nn.Linear(256, 64),
    ).to(device=device, dtype=torch.bfloat16)

    model = convert_to_float8_training(
        model,
        config=Float8LinearConfig(),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    x = torch.randn(16, 128, device=device, dtype=torch.bfloat16)
    target = torch.randn(16, 64, device=device, dtype=torch.bfloat16)

    optimizer.zero_grad(set_to_none=True)

    output = model(x)
    loss = F.mse_loss(output.float(), target.float())

    loss.backward()

    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Non-finite gradient: {name}")

    optimizer.step()
    torch.cuda.synchronize()

    print("FP8 forward: PASS")
    print("FP8 backward: PASS")
    print("Optimizer step: PASS")
    print("Loss:", loss.item())


if __name__ == "__main__":
    main()
