"""Layer statistics are averaged and stored in float32.

``StorageBuffer.store_responses`` cast every response to float16 before it
reduced unit tensors to layer means, so a stored mean kept about three
significant digits. After the pre-stimulus level is subtracted, the evoked
response of a weakly driven sample was only a few float16 steps high, and
per-sample peak ratios became ratios of small step counts (7.0, 29.0).
"""

import numpy as np
import torch

from dynvision.base.storage import StorageBuffer
from dynvision.utils.visualization_utils import layer_response_avg


def _units(baseline: float = 0.018, evoked: float = 2e-5) -> torch.Tensor:
    """[batch=1, time=4, channels, y, x]: a tiny evoked step on a baseline."""
    torch.manual_seed(0)
    noise = 1e-3 * torch.randn(1, 1, 8, 6, 6).expand(1, 4, 8, 6, 6)  # same each step
    steps = torch.tensor([0.0, 0.0, evoked, 2 * evoked]).view(1, 4, 1, 1, 1)
    return baseline + steps + noise


def test_layer_statistics_are_float32_and_keep_small_differences():
    units = _units()
    storage = StorageBuffer(
        max_responses=1,
        response_strategy="fixed",
        response_resolution="layer",
        cpu_offload=False,
        thread_safe=False,
    )
    storage.store_responses({"V1": units, "classifier": torch.randn(1, 4, 10)})
    stored = storage.responses.to_dict(dim=0)

    avg = stored["V1_response_avg"]
    assert avg.dtype == torch.float32
    assert stored["V1_response_std"].dtype == torch.float32
    # Classifier logits still follow the precision argument
    assert stored["classifier"].dtype == torch.float16

    expected = units.abs().double().mean(dim=(2, 3, 4)).float()
    np.testing.assert_allclose(avg.numpy(), expected.numpy(), rtol=1e-6)
    # The 2e-5 evoked step survives; float16 has a spacing of 1.5e-5 here
    evoked = (avg[0, 2:] - avg[0, :2].mean()).numpy()
    np.testing.assert_allclose(evoked, [2e-5, 4e-5], rtol=0.05)


def test_layer_response_avg_accumulates_float16_input_in_float32():
    units = _units().half()
    avg = layer_response_avg(units)
    assert avg.dtype == torch.float32
    expected = units.double().abs().mean(dim=(2, 3, 4))
    np.testing.assert_allclose(avg.numpy(), expected.numpy(), rtol=1e-6)
