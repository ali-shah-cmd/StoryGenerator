
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchao.quantization import quantize_
from torchao.quantization.qat import (
    IntxFakeQuantizeConfig,
    QATConfig,
)


def main():
    # CPU is the default so this test can run without competing
    # with the existing GPU training job.
    device = torch.device("cpu")

    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.GELU(),
        nn.Linear(256, 64),
    ).to(device)

    activation_config = IntxFakeQuantizeConfig(
        dtype=torch.int8,
        granularity="per_token",
        is_symmetric=False,
    )

    weight_config = IntxFakeQuantizeConfig(
        dtype=torch.int8,
        group_size=32,
        is_symmetric=True,
    )

    qat_config = QATConfig(
        activation_config=activation_config,
        weight_config=weight_config,
        step="prepare",
    )

    quantize_(model, qat_config)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    x = torch.randn(8, 128, device=device)
    target = torch.randn(8, 64, device=device)

    optimizer.zero_grad(set_to_none=True)

    output = model(x)
    loss = F.mse_loss(output, target)

    loss.backward()
    optimizer.step()

    print("INT8 QAT preparation: PASS")
    print("Forward pass: PASS")
    print("Backward pass: PASS")
    print("Optimizer step: PASS")
    print("Loss:", loss.item())


if __name__ == "__main__":
    main()
