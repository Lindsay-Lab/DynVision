"""Dynamics metrics measure the evoked response, on a millisecond axis.

Three choices made dt=1 and dt=2 results disagree for reasons unrelated to the
models:

- ``summed_response`` summed the raw trace over the whole trial. The
  spontaneous level entered as a constant that compressed short durations
  toward the longest one, so a model with a high baseline looked strongly
  sublinear. It now integrates the response above its pre-stimulus level.
- ``peak_ratio`` compared raw peaks, so the same constant pulled every ratio
  toward 1. It now compares the peaks above the pre-stimulus level.
- ``peak_ratio`` required its two peaks to lie 5 samples apart: 10 ms at
  dt=2, 5 ms at dt=1. The separation is now 10 ms at every dt, also in the
  raw-tensor loader ``load_responses``, which reported peak times in steps.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from dynvision.processing.time_base import ensure_time_base
from dynvision.utils.visualization_utils import (
    load_responses,
    peak_ratio,
    subtract_prestimulus_level,
    summed_evoked_response,
)
from dynvision.visualization import plot_dynamics as pd_mod

# --- peak_ratio ----------------------------------------------------------------


def _three_peaks(t):
    """Main peak at 10 ms, a spurious one at 16 ms, the second pulse at 30 ms."""

    def bump(center, height):
        return height * np.exp(-0.5 * ((t - center) / 1.0) ** 2)

    return bump(10, 1.0) + bump(16, 0.8) + bump(30, 0.6)


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_peak_ratio_separation_is_in_ms(dt):
    """With times in ms, every dt skips the bump 6 ms after the main peak."""
    t = np.arange(1, 41) * dt
    t = t[t <= 40]
    signal = torch.tensor([_three_peaks(t)], dtype=torch.float32)

    ratio = peak_ratio(signal, min_delay=10.0, times=t)[0].item()

    assert ratio == pytest.approx(0.6, abs=1e-3)


def test_peak_ratio_without_times_counts_samples():
    """Without times the separation stays in samples, as before."""
    t = np.arange(1, 41) * 1.0
    signal = torch.tensor([_three_peaks(t)], dtype=torch.float32)

    # 5 samples = 5 ms at dt=1: the spurious bump 6 ms away qualifies
    assert peak_ratio(signal, min_delay=5)[0].item() == pytest.approx(0.8, abs=1e-3)


def test_peak_ratio_rejects_mismatched_times():
    with pytest.raises(ValueError, match="one entry per sample"):
        peak_ratio(torch.zeros(1, 5), min_delay=1.0, times=[1.0, 2.0])


# --- summed_evoked_response ----------------------------------------------------


def _evoked(t, onset=2.0):
    """A smooth evoked response that starts at the onset and decays to zero."""
    s = np.clip(t - onset, 0, None)
    return (s / 5.0) ** 2 * np.exp(-s / 5.0)


@pytest.mark.parametrize("baseline", [0.0, 0.3, 5.0])
def test_constant_baseline_does_not_change_the_sum(baseline):
    t = np.arange(1, 81) * 1.0
    on = (t > 2) & (t <= 12)
    reference = summed_evoked_response(t, _evoked(t), on)
    assert summed_evoked_response(t, baseline + _evoked(t), on) == pytest.approx(
        reference
    )


def test_sum_is_an_integral_in_ms():
    """The same continuous response gives the same value at dt=1 and dt=2."""
    values = {}
    for dt in (0.5, 1.0, 2.0):
        t = np.arange(1, int(round(80 / dt)) + 1) * dt
        on = (t > 2) & (t <= 12)
        values[dt] = summed_evoked_response(t, 0.2 + _evoked(t), on)
    exact = 5.0 * 2.0  # integral of (s/5)^2 exp(-s/5) ds = 5 * Gamma(3)
    assert values[0.5] == pytest.approx(exact, rel=1e-2)
    assert values[1.0] == pytest.approx(exact, rel=1e-2)
    assert values[2.0] == pytest.approx(exact, rel=2e-2)


def test_sum_needs_a_prestimulus_sample():
    t = np.arange(1, 11) * 1.0
    with pytest.raises(ValueError, match="first sample"):
        summed_evoked_response(t, np.ones(10), np.ones(10, bool))
    with pytest.raises(ValueError, match="never on"):
        summed_evoked_response(t, np.ones(10), np.zeros(10, bool))


# --- calculate_metrics ---------------------------------------------------------


def _duration_table(dt: float, baseline: float) -> pd.DataFrame:
    """A box response to stimuli of 2-40 ms starting at 2 ms, on top of a baseline.

    Step k covers (k dt, (k+1) dt]; label_index marks the stimulus samples, as
    the test loaders write it.
    """
    rows = []
    for t_stimulus in (2.0, 10.0, 20.0, 40.0):
        for k in range(int(round(80 / dt))):
            end = (k + 1) * dt
            on = 2.0 < end <= 2.0 + t_stimulus
            rows.append(
                {
                    "times_index": k,
                    "sample_index": 0,
                    "tstim": t_stimulus,
                    "label_index": 3 if on else -1,
                    "V2_response_avg": baseline + (1.0 if on else 0.0),
                }
            )
    table = ensure_time_base(pd.DataFrame(rows), dt=dt)
    table["model"] = f"dt={dt:g}, baseline={baseline:g}"
    return table


def test_summed_response_is_linear_for_a_linear_response():
    """A box response sums to D / D_max, whatever the baseline or dt.

    Before, the raw sum over the trial gave (baseline * 80 + D) / (baseline *
    80 + 40): with baseline 0.3 the 2 ms stimulus scored 0.41 instead of 0.05.
    """
    df = pd.concat(
        [
            _duration_table(dt, baseline)
            for dt in (1.0, 2.0)
            for baseline in (0.0, 0.3)
        ],
        ignore_index=True,
    )

    result = pd_mod.calculate_metrics(
        df, "V2", parameter="tstim", category="model", metric="summed_response"
    )

    summed = result.groupby(["model", "tstim"])["V2_summed_response"].first()
    for model, values in summed.groupby(level=0):
        values = values.droplevel(0)
        np.testing.assert_allclose(
            values.values, values.index.values / 40.0, atol=1e-9, err_msg=model
        )


def test_summed_response_left_empty_without_stimulus_labels(caplog):
    df = _duration_table(2.0, 0.3).drop(columns=["label_index"])
    result = pd_mod.calculate_metrics(
        df, "V2", parameter="tstim", category="model", metric="summed_response"
    )
    assert result["V2_summed_response"].isna().all()
    assert "needs label_valid or label_index" in caplog.text


def test_summed_response_left_empty_without_a_prestimulus_sample(caplog):
    """An undefined group stays empty after normalization, not 0."""
    df = _duration_table(2.0, 0.3)
    df["label_index"] = 3  # stimulus on from the first sample
    result = pd_mod.calculate_metrics(
        df, "V2", parameter="tstim", category="model", metric="summed_response"
    )
    assert result["V2_summed_response"].isna().all()
    assert "undefined for 4 groups" in caplog.text


def _interval_table(baseline: float) -> pd.DataFrame:
    """The three-peak response at dt=1 and dt=2, stimulus on after 2 ms."""
    frames = []
    for dt in (1.0, 2.0):
        n = int(round(40 / dt))
        t = (np.arange(n) + 1) * dt
        frames.append(
            ensure_time_base(
                pd.DataFrame(
                    {
                        "times_index": np.arange(n),
                        "sample_index": 0,
                        "tinterval": 8.0,
                        "label_index": np.where(t > 2.0, 3, -1),
                        "V1_response_avg": baseline + _three_peaks(t),
                        "model": f"dt={dt:g}",
                    }
                ),
                dt=dt,
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("baseline", [0.0, 0.3])
def test_peak_ratio_metric_is_evoked_and_agrees_across_dt(baseline):
    """Same peaks at dt=1 and dt=2, and a baseline does not pull the ratio to 1.

    On raw peaks the 0.3 baseline gave (0.3 + 0.6) / (0.3 + 1.0) = 0.69.
    """
    result = pd_mod.calculate_metrics(
        _interval_table(baseline),
        "V1",
        parameter="tinterval",
        category="model",
        metric="peak_ratio",
    )

    ratios = result.groupby("model")["V1_peak_ratio"].first()
    assert ratios.to_dict() == pytest.approx({"dt=1": 0.6, "dt=2": 0.6}, abs=1e-3)


def test_peak_ratio_metric_left_empty_without_stimulus_labels(caplog):
    df = _interval_table(0.3).drop(columns=["label_index"])
    result = pd_mod.calculate_metrics(
        df, "V1", parameter="tinterval", category="model", metric="peak_ratio"
    )
    assert result["V1_peak_ratio"].isna().all()
    assert "peak_ratio needs label_valid or label_index" in caplog.text


# --- subtract_prestimulus_level ------------------------------------------------


def test_prestimulus_level_is_subtracted_per_trace():
    response = np.array([[0.5, 0.5, 2.0, 1.0], [1.0, 3.0, 4.0, 3.0]])
    on = np.array([False, False, True, True])
    np.testing.assert_allclose(
        subtract_prestimulus_level(response, on),
        [[0.0, 0.0, 1.5, 0.5], [-1.0, 1.0, 2.0, 1.0]],
    )


def test_prestimulus_level_rejects_mismatched_labels():
    with pytest.raises(ValueError, match="one entry per time sample"):
        subtract_prestimulus_level(np.zeros(4), np.zeros(3, bool))


# --- load_responses ------------------------------------------------------------


def _write_response_files(tmp_path, dt: float, baseline: float = 0.3):
    """Layer-resolution responses of 2 samples and the matching outputs CSV."""
    n = int(round(40 / dt))
    t = (np.arange(n) + 1) * dt
    trace = baseline + _three_peaks(t)
    name = f"DyRCNNx8:tsim=40+dt={dt:g}+rctype=full_7000_tstim=10"
    pt_file = tmp_path / f"{name}_test_responses.pt"
    csv_file = tmp_path / f"{name}_test_outputs.csv"
    torch.save(
        {"V1": torch.tensor(np.stack([trace, 2 * trace]), dtype=torch.float32)},
        pt_file,
    )
    pd.DataFrame(
        [
            {
                "sample_index": sample,
                "times_index": k,
                "class_index": 0,
                "label_index": 3 if t[k] > 2.0 else -1,
            }
            for sample in range(2)
            for k in range(n)
        ]
    ).to_csv(csv_file, index=False)
    return pt_file, csv_file


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_load_responses_measures_in_ms_on_the_evoked_trace(tmp_path, dt):
    """Peak time in ms; peak ratio on evoked peaks at least 10 ms apart.

    Before, the peak time was a step index (4 at dt=2 for a 10 ms peak), the
    separation was 5 samples, and a [batch, time] tensor collapsed to a scalar
    in ``response_avg``.
    """
    pt_file, csv_file = _write_response_files(tmp_path, dt)

    df, layers = load_responses(
        [pt_file],
        [csv_file],
        data_arg_key="tstim",
        measures=["response_avg", "peak_time", "peak_ratio"],
        category="rctype",
    )

    assert layers == ["V1"]
    per_sample = df.groupby("sample_index")
    assert per_sample["V1_peak_time"].unique().tolist() == [[10.0], [10.0]]
    np.testing.assert_allclose(
        per_sample["V1_peak_ratio"].first().values, [0.6, 0.6], atol=1e-3
    )
    assert df["V1_response_avg"].max() == pytest.approx(2 * (0.3 + 1.0), rel=1e-3)


def test_load_responses_needs_dt_in_the_path(tmp_path):
    pt_file, csv_file = _write_response_files(tmp_path, 2.0)
    renamed = pt_file.with_name(pt_file.name.replace("+dt=2", ""))
    pt_file.rename(renamed)
    with pytest.raises(ValueError, match="No 'dt=' key"):
        load_responses(
            [renamed], [csv_file], data_arg_key="tstim", measures=["peak_time"]
        )


# --- unit of analysis: the seed ------------------------------------------------


def _seeded_interval_table() -> pd.DataFrame:
    """Two seeds × three samples at dt=2; seed 1 scales its second pulse.

    Sample 2 of each seed responds weakly (first peak 0.05), so its own
    peak ratio is extreme while the mean trace barely notices it.
    """
    frames = []
    t = (np.arange(20) + 1) * 2.0

    def bump(center, height):
        return height * np.exp(-0.5 * ((t - center) / 1.0) ** 2)

    for seed, second in ((7000, 0.6), (7001, 0.8)):
        for sample, (first, gain2) in enumerate(((1.0, 1.0), (1.0, 1.0), (0.05, 6.0))):
            frames.append(
                pd.DataFrame(
                    {
                        "times_index": np.arange(20),
                        "sample_index": sample,
                        "seed": seed,
                        "tinterval": 8.0,
                        "label_index": np.where(t > 2.0, 3, -1),
                        "V1_response_avg": 0.3
                        + bump(10, first)
                        + bump(30, second * first * gain2),
                        "model": "full",
                    }
                )
            )
    return ensure_time_base(pd.concat(frames, ignore_index=True), dt=2.0)


def test_metric_is_one_value_per_seed_from_the_mean_trace():
    df = _seeded_interval_table()
    result = pd_mod.calculate_metrics(df, "V1", "tinterval", "model", "peak_ratio")
    table = pd_mod.metric_table(result, "V1_peak_ratio", "model", "tinterval")

    assert len(table) == 2  # one row per seed, not per sample and timestep
    by_seed = table.set_index("seed")["V1_peak_ratio"]
    # mean trace of seed 7000: first peak (1+1+0.05)/3, second (0.6+0.6+0.18)/3
    assert by_seed[7000] == pytest.approx((0.6 + 0.6 + 0.18) / 2.05, abs=1e-3)
    assert by_seed[7001] == pytest.approx((0.8 + 0.8 + 0.24) / 2.05, abs=1e-3)


def test_metric_summary_reports_spread_over_seeds_and_samples():
    df = _seeded_interval_table()
    summary = pd_mod.metric_summary(df, "V1", "tinterval", "model", "peak_ratio")

    assert len(summary) == 1
    row = summary.iloc[0]
    seed_values = np.array([1.38 / 2.05, 1.84 / 2.05])
    assert row["n_seeds"] == 2
    assert row["mean_over_seeds"] == pytest.approx(seed_values.mean(), abs=1e-3)
    assert row["sd_over_seeds"] == pytest.approx(seed_values.std(ddof=1), abs=1e-3)
    # per sample: 0.6, 0.6, 3.6 (weak sample) and 0.8, 0.8, 4.8
    sample_values = np.array([0.6, 0.6, 3.6, 0.8, 0.8, 4.8])
    assert row["n_samples"] == 6
    assert row["median_over_samples"] == pytest.approx(0.8, abs=1e-3)
    assert row["sd_over_samples"] == pytest.approx(sample_values.std(ddof=1), abs=1e-2)


def test_write_metric_summary_names_the_file_after_the_figure(tmp_path):
    df = _seeded_interval_table()
    summary = pd_mod.metric_summary(df, "V1", "tinterval", "model", "peak_ratio")
    path = pd_mod.write_metric_summary(
        summary, tmp_path / "dynamics.png", "V1", "peak_ratio"
    )
    assert path == tmp_path / "dynamics_V1_peak_ratio_summary.csv"
    assert pd.read_csv(path)["sd_over_samples"].notna().all()


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_peak_time_is_measured_from_stimulus_onset(dt):
    """Stimulus from 2 ms, peak at 12 ms: 10 ms after onset, at either dt."""
    n = int(round(40 / dt))
    t = (np.arange(n) + 1) * dt
    df = ensure_time_base(
        pd.DataFrame(
            {
                "times_index": np.arange(n),
                "sample_index": 0,
                "contrast": 1.0,
                "label_index": np.where(t > 2.0, 3, -1),
                "V1_response_avg": -((t - 12.0) ** 2),
                "model": "m",
            }
        ),
        dt=dt,
    )
    result = pd_mod.calculate_metrics(df, "V1", "contrast", "model", "peak_time")
    assert result["V1_peak_time"].iloc[0] == pytest.approx(10.0)
