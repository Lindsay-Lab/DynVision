"""ActivityLoss monitors something, or refuses to run.

Since commit 92f724e the loss monitored only modules marked with
``_activity_monitor``, and DyRCNN marks none, so every DyRCNN trained since
then ran with an activity loss of exactly zero, whatever ``activityloss`` its
name carried. The loss now falls back to the pre-marker selection (Conv2d,
ConvTranspose2d and Linear outputs) when nothing is marked, and raises when a
model offers no module to monitor.
"""

import logging

import pytest
import torch
import torch.nn as nn

from dynvision.losses import ActivityLoss
from dynvision.losses.activity_loss import DEFAULT_MONITORED_TYPES
from dynvision.models.dyrcnn import DyRCNNx8

N_TIMESTEPS = 4
IMAGE_SIZE = 32


class _ConvReluLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(4, 5)

    def forward(self, x):
        return self.linear(self.flatten(self.pool(self.relu(self.conv(x)))))


def _hooked_names(loss_fn, model, x):
    model(x)
    names = set(loss_fn._hook_call_count)
    loss_fn.compute_loss()  # clears the accumulators
    return names


def test_unmarked_model_monitors_the_default_types():
    """Conv and Linear outputs are monitored; the ReLU and pooling are not."""
    torch.manual_seed(0)
    model = _ConvReluLinear()
    loss_fn = ActivityLoss(reduction="mean", ord=1)
    loss_fn.register_hooks(model)

    assert _hooked_names(loss_fn, model, torch.randn(2, 3, 8, 8)) == {
        "conv",
        "linear",
    }


def test_default_selection_reproduces_the_pre_marker_loss():
    """Mean over modules and timesteps of the L1 norm per unit, as before 92f724e."""
    torch.manual_seed(0)
    model = _ConvReluLinear()
    loss_fn = ActivityLoss(reduction="mean", ord=1)
    loss_fn.register_hooks(model)

    per_step = []
    for _ in range(N_TIMESTEPS):
        x = torch.randn(2, 3, 8, 8)
        model(x)
        with torch.no_grad():
            conv = model.conv(x)
            linear = model.linear(model.flatten(model.pool(model.relu(conv))))
            per_step.append(
                conv.abs().flatten(1).sum(1) / conv[0].numel()
                + linear.abs().sum(1) / linear[0].numel()
            )
    expected = (torch.stack(per_step).sum(0) / (2 * N_TIMESTEPS)).mean()

    assert torch.allclose(loss_fn(), expected, rtol=1e-6)


def test_marked_modules_replace_the_default_selection():
    """One marked module switches the default off: only it is monitored."""
    model = _ConvReluLinear()
    model.relu._activity_monitor = "absolute"
    loss_fn = ActivityLoss()
    loss_fn.register_hooks(model)

    assert _hooked_names(loss_fn, model, torch.randn(2, 3, 8, 8)) == {"relu"}


def test_model_without_monitorable_module_raises():
    """A loss that could only be zero is an error, not a silent no-op."""
    model = nn.Sequential(nn.ReLU(), nn.Identity())
    with pytest.raises(RuntimeError, match="no module to monitor"):
        ActivityLoss().register_hooks(model)


def _dyrcnn(**kwargs):
    return DyRCNNx8(
        input_dims=(N_TIMESTEPS, 3, IMAGE_SIZE, IMAGE_SIZE),
        n_timesteps=N_TIMESTEPS,
        n_classes=10,
        dt=2.0,
        tau=5.0,
        t_feedforward=0.0,
        t_recurrence=6.0,
        t_skip=0.0,
        skip=True,
        feedback=False,
        recurrence_type="full",
        shuffle_presentation_pattern=False,
        **kwargs,
    )


def _activity_criterion(model):
    found = [fn for fn, _ in model.criterion if isinstance(fn, ActivityLoss)]
    assert len(found) == 1
    return found[0]


def test_dyrcnn_trains_with_a_nonzero_activity_loss():
    """The regression: DyRCNN with activityloss=1.0 got zero hooks and loss 0."""
    torch.manual_seed(0)
    model = _dyrcnn(activity_loss_weight=1.0)
    model._init_loss()
    loss_fn = _activity_criterion(model)

    n_default = sum(isinstance(m, DEFAULT_MONITORED_TYPES) for m in model.modules())
    assert len(loss_fn.hooks) == n_default > 0

    model(torch.rand(2, N_TIMESTEPS, 3, IMAGE_SIZE, IMAGE_SIZE))
    loss = loss_fn()
    assert loss.item() > 0
    assert loss.requires_grad


def test_init_loss_does_not_swallow_the_guard(monkeypatch):
    """_init_loss used to wrap register_hooks in ``except Exception: pass``."""
    monkeypatch.setattr(
        ActivityLoss, "_should_monitor_module", lambda self, module: False
    )
    model = _dyrcnn(activity_loss_weight=1.0)
    with pytest.raises(RuntimeError, match="no module to monitor"):
        model._init_loss()


def test_setup_probe_does_not_leak_into_the_first_batch():
    """The shape-inference pass in setup ran the hooks without a loss call.

    Its activity and hook calls stayed in the accumulators and entered the
    first training batch's loss (0.273 instead of 0.187 in this setting).
    """
    torch.manual_seed(0)
    model = _dyrcnn(activity_loss_weight=1.0)
    model.setup("fit")  # runs the skip-connection shape probe
    loss_fn = _activity_criterion(model)
    assert loss_fn.batch_activity, "the probe should have run the hooks"

    model.eval()
    x = torch.rand(2, N_TIMESTEPS, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        model(x)
        first = loss_fn()
        model(x)
        second = loss_fn()

    assert torch.allclose(first, second, rtol=1e-6)


def test_zero_weight_registers_no_activity_loss():
    """Weight 0 skips the criterion, so the guard cannot fire for it."""
    model = _dyrcnn(activity_loss_weight=0.0)
    model._init_loss()
    assert not any(isinstance(fn, ActivityLoss) for fn, _ in model.criterion)


def test_registration_reports_the_selection(caplog):
    model = _ConvReluLinear()
    with caplog.at_level(logging.INFO, logger="dynvision.losses.activity_loss"):
        ActivityLoss().register_hooks(model)
    assert "monitors 2 modules" in caplog.text
    assert "default types" in caplog.text
