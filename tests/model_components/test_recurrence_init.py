"""The recurrence modules start at their intended init (U(+-max_weight_init), zero bias).

Before this fix, LocalSeparableConnection had no _init_parameters and
RecurrentConnectedConv2d swallowed the AttributeError, so the local stage of a
'localdepthwise' recurrence kept PyTorch's default init (weights up to about
+-0.3, non-zero biases), and a 'local' recurrence kept its default bias.
"""

import pytest
import torch
import torch.nn as nn

from dynvision.model_components.recurrence import RecurrentConnectedConv2d
from dynvision.models import DyRCNNx8

RECURRENCE_TYPES = [
    "full",
    "self",
    "depthpointwise",
    "pointdepthwise",
    "local",
    "localdepthwise",
]


def _recurrence_convs(model):
    return [
        (name, module)
        for name, module in model.named_modules()
        if ".recurrence" in name and isinstance(module, nn.Conv2d)
    ]


@pytest.mark.parametrize("recurrence_type", RECURRENCE_TYPES)
def test_recurrence_weights_within_bound_and_biases_zero(recurrence_type):
    torch.manual_seed(0)
    model = DyRCNNx8(
        input_dims=(4, 3, 32, 32), n_classes=10, recurrence_type=recurrence_type
    )
    bound = model.max_weight_init
    convs = _recurrence_convs(model)
    if recurrence_type != "self":
        assert convs, "no recurrence convolution found"
    for name, conv in convs:
        assert conv.weight.detach().abs().max() <= bound + 1e-12, name
        if conv.bias is not None:
            assert torch.count_nonzero(conv.bias.detach()) == 0, name


@pytest.mark.parametrize("recurrence_type", ["local", "localdepthwise"])
def test_null_input_gives_no_activity_at_init(recurrence_type):
    """Non-zero recurrence biases made the network active without input."""
    torch.manual_seed(0)
    model = DyRCNNx8(
        input_dims=(6, 3, 32, 32), n_classes=10, recurrence_type=recurrence_type
    ).eval()
    activity = []
    hooks = [
        getattr(model, layer).register_forward_hook(
            lambda module, inputs, output: activity.append(output.detach().abs().max())
        )
        for layer in ("V1", "V2", "V4", "IT")
    ]
    model.reset()
    with torch.no_grad():
        model(torch.zeros(2, 6, 3, 32, 32))
    for hook in hooks:
        hook.remove()
    assert max(float(a) for a in activity) == 0.0


@pytest.mark.parametrize("recurrence_type", RECURRENCE_TYPES)
def test_a_recurrence_without_bias_initializes(recurrence_type):
    """The RCC no longer swallows initializer errors, so bias=False must init."""
    model = DyRCNNx8(
        input_dims=(4, 3, 32, 32),
        n_classes=10,
        recurrence_type=recurrence_type,
        bias=False,
    )
    model._init_parameters()


def test_an_error_in_a_recurrence_initializer_surfaces():
    layer = RecurrentConnectedConv2d(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        dim_y=8,
        dim_x=8,
        recurrence_type="full",
        dt=2,
        t_recurrence=2,
    )

    def broken():
        raise RuntimeError("broken initializer")

    layer.recurrence._init_parameters = broken
    with pytest.raises(RuntimeError, match="broken initializer"):
        layer._init_parameters()
