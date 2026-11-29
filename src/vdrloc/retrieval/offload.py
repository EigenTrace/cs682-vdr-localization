"""Keep only part of a frozen model on the GPU. Owner: Member C.

ColQwen2.5 in bf16 has about 7.1 GiB of weights, more than an 8 GB laptop GPU has free. On Windows
the overflow silently goes to system RAM and encoding becomes very slow. Its vision tower and
language model run one after the other, so they never need to be on the GPU together.

The weights never change during inference, so the CPU tensors stay the master copy: moving a part
to the GPU makes a temporary copy, and moving it back just drops that copy.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn


class StagedModules:
    """Switch which group of CPU-resident modules is on ``device``.

    Args:
        stages: ``{stage name: [modules]}``. The modules must be on the CPU and must not share
            parameters across stages.
        device: where the active stage runs.
        move: returns a tensor's copy on ``device`` (replaced in tests, which have no GPU).
    """

    def __init__(
        self,
        stages: dict[str, Sequence[nn.Module]],
        device: torch.device,
        move: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        self.device = device
        self._move = move or (lambda tensor: tensor.to(device))
        self.active: str | None = None
        self._stages = {
            name: [(t, t.data) for m in modules for t in (*m.parameters(), *m.buffers())]
            for name, modules in stages.items()
        }

    def use(self, name: str) -> None:
        """Put stage ``name`` on the device and everything else back on the CPU."""
        wanted = self._stages[name]
        if name == self.active:
            return
        self.release()
        for tensor, master in wanted:
            tensor.data = self._move(master)
        self.active = name

    def release(self) -> None:
        """Move the active stage back to the CPU and free its device memory."""
        if self.active is None:
            return
        for tensor, master in self._stages[self.active]:
            tensor.data = master
        self.active = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def keep_embedding_on_cpu(embedding: nn.Module, device: torch.device) -> None:
    """Look tokens up in a CPU embedding table and hand the vectors to ``device``.

    A table lookup gives the same values on either device, and Qwen2.5's table is 0.58 GiB.
    """
    embedding.register_forward_pre_hook(lambda module, args: (args[0].to(module.weight.device),))
    embedding.register_forward_hook(lambda module, args, output: output.to(device))
