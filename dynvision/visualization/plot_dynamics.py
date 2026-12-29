"""plot_dynamics.py
Unified plot showing layer dynamics across different parameter values with consistent layout.

This script creates a 4-panel visualization of neural network layer responses:
    - Panel A (upper left): Different layers for a reference parameter value
    - Panel B (lower left): Focus layer across different parameter values
    - Panel C (upper right): Empty panel for custom content
    - Panel D (lower right): Summary plot showing parameter effect on metrics

Example:
    ```bash
    python plot_dynamics.py --data responses.csv --output dynamics_plot.png --parameter tau \
        --category tinterval --focus-layer V1
    ```

Time comes from the data: every file gets ``dt`` and ``time_ms`` from
``ensure_time_base``, and ``t = 0`` is the end of the idle period.
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from dynvision.utils.visualization_utils import (  # noqa: F401
    save_plot,
    load_config_from_args,
    get_display_name,
    order_layers,
    peak_ratio,
    peak_time,
    peak_height,
    stimulus_on_by_time,
    subtract_prestimulus_level,
    summed_evoked_response,
    PEAK_RATIO_MIN_SEPARATION_MS,
    format_parameter_value,
    is_ms_parameter,
    load_result_data,
    ms_parameter_key,
    require_time_ms,
)
from dynvision.processing.time_base import TIME_MS

# Import functions from plot_responses.py
from dynvision.visualization.plot_responses import (  # noqa: F401
    _plot_response_ridges,
    _add_horizontal_legend,
    _extract_dimension_values,
    _get_colors_for_dimension,
    _filter_data_for_column,
    _add_layer_circle,
    shared_middle_value,
    FORMATTING as RESPONSES_FORMATTING,
    LAYOUT as RESPONSES_LAYOUT,
)

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(levelname)s:%(name)s:%(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

#: Metrics that need the stimulus onset
ONSET_METRICS = ("peak_ratio", "summed_response", "peak_time")


# Layout parameters for the 4-panel figure
DYNAMICS_LAYOUT = {
    "figure_width": 15,
    "figure_height": 10,
    "plots_start": 0.05,
    "left_plots_width": 0.6,
    "right_plots_width": 0.3,
    "gap_width": 0.1,
    # Vertical positions
    "upper_top": 0.98,
    "upper_bottom": 0.65,
    "lower_top": 0.62,  # edited
    "lower_bottom": 0.01,
    "legend_height": 0.1,
    "legend_margin": 0.02,
    # Positioning helpers
    "y_label_x_position": -0.01,
    "panel_label_x_offset": -0.04,
    "panel_label_y_offset": 0.02,
}
#
# Style constants
DYNAMICS_STYLE = {
    "fontsize_panel_labels": 16,
    "marker_edge_width": 1.2,
}


def determine_experiment_info(experiment, config=None):
    """Determine experiment type and corresponding labels from experiment name.

    Args:
        experiment: Experiment name (e.g., 'duration', 'contrast', 'interval')
        config: Optional config dict containing 'naming' for display names

    Returns:
        Dictionary with experiment info including type, labels, and metric
    """
    # Get naming dict from config
    naming = config.get("naming", {}) if config else {}

    if "duration" in experiment.lower():
        param_name = naming.get("duration", "Duration")
        experiment_name = naming.get("duration_experiment", param_name)
        return {
            "type": "duration",
            "label": param_name,
            "full_label": f"{experiment_name} ({param_name})",
            "metric": "summed_response",
            "y_label": "Summed Response",
        }
    elif "contrast" in experiment.lower():
        param_name = naming.get("contrast", "Contrast")
        experiment_name = naming.get("contrast_experiment", param_name)
        return {
            "type": "contrast",
            "label": param_name,
            "full_label": f"{experiment_name} ({param_name})",
            "metric": "peak_time",
            "y_label": "Time to Peak (ms)",
        }
    elif "interval" in experiment.lower():
        param_name = naming.get("interval", "Interval")
        experiment_name = naming.get("interval_experiment", param_name)
        return {
            "type": "interval",
            "label": param_name,
            "full_label": f"{experiment_name} ({param_name})",
            "metric": "peak_ratio",
            "y_label": "Peak Ratio",
        }
    else:
        param_name = naming.get(experiment.lower(), experiment.capitalize())
        experiment_name = naming.get(f"{experiment.lower()}_experiment", param_name)
        return {
            "type": "unknown",
            "label": param_name,
            "full_label": f"{experiment_name} ({param_name})",
            "metric": "peak_height",
            "y_label": "Peak Height",
        }


def add_panel_labels(fig):
    """Add panel labels A), B), C), D) to the figure."""
    panel_x_offset = DYNAMICS_LAYOUT["panel_label_x_offset"]
    panel_y_offset = DYNAMICS_LAYOUT["panel_label_y_offset"]
    plots_start = DYNAMICS_LAYOUT["plots_start"]
    left_width = DYNAMICS_LAYOUT["left_plots_width"]
    gap_width = DYNAMICS_LAYOUT["gap_width"]
    upper_top = DYNAMICS_LAYOUT["upper_top"]
    lower_top = DYNAMICS_LAYOUT["lower_top"]

    # Left side panel labels (A and B)
    fig.text(
        x=plots_start + panel_x_offset,
        y=upper_top + panel_y_offset,
        s="A)",
        fontsize=DYNAMICS_STYLE["fontsize_panel_labels"],
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        x=plots_start + panel_x_offset,
        y=lower_top + panel_y_offset,
        s="B)",
        fontsize=DYNAMICS_STYLE["fontsize_panel_labels"],
        fontweight="bold",
        ha="left",
        va="top",
    )

    # Right side panel labels (C and D)
    right_x = plots_start + left_width + gap_width + 1.5 * panel_x_offset
    fig.text(
        x=right_x,
        y=upper_top + panel_y_offset,
        s="C)",
        fontsize=DYNAMICS_STYLE["fontsize_panel_labels"],
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        x=right_x,
        y=lower_top + panel_y_offset,
        s="D)",
        fontsize=DYNAMICS_STYLE["fontsize_panel_labels"],
        fontweight="bold",
        ha="left",
        va="top",
    )


def _trace_metrics(times, traces, stimulus_on, dt, metric):
    """Metric of each row of ``traces`` (``[n, time]``) on the grid ``times``.

    Returns an array of n values; summed_response is not yet normalized.

    Raises:
        ValueError: If an onset metric has no pre-stimulus sample.
    """
    traces = np.atleast_2d(np.asarray(traces, dtype=float))
    if metric in ("peak_ratio", "summed_response"):
        evoked = subtract_prestimulus_level(traces, stimulus_on)
    if metric == "peak_ratio":
        return (
            peak_ratio(
                torch.from_numpy(evoked.astype(np.float32)),
                min_delay=PEAK_RATIO_MIN_SEPARATION_MS,
                times=times,
            )
            .numpy()
            .astype(float)
        )
    if metric == "peak_time":
        # The argmax needs no baseline, only the onset
        stimulus_on = np.asarray(stimulus_on, dtype=bool)
        if not stimulus_on.any():
            raise ValueError("the stimulus is never on: no onset")
        onset_ms = times[int(np.argmax(stimulus_on))] - dt
        return times[np.argmax(traces, axis=1)] - onset_ms
    if metric == "summed_response":
        return np.array(
            [summed_evoked_response(times, row, stimulus_on) for row in traces]
        )
    if metric == "peak_height":
        return traces.max(axis=1)
    raise ValueError(f"Unknown metric '{metric}'")


def _metric_groups(df, response_col, parameter, category, metric):
    """Yield ``(key, rows, times, sample_traces, stimulus_on, dt)`` per group.

    A group is one (category, seed, parameter value); ``sample_traces`` is
    ``[n_samples, time]``, one row per sample (or per first label without
    ``sample_index``).
    """
    has_seed = "seed" in df.columns
    entity = "sample_index" if "sample_index" in df.columns else "first_label_index"
    group_cols = [category] + (["seed"] if has_seed else []) + [parameter]
    for key, group in df.groupby(group_cols, sort=False):
        traces = group.pivot_table(
            index=entity, columns=TIME_MS, values=response_col, aggfunc="mean"
        ).sort_index(axis=1)
        if traces.empty or np.isnan(traces.values).all():
            continue
        times = traces.columns.values.astype(float)
        stimulus_on = None
        if metric in ONSET_METRICS:
            stimulus_on = (
                stimulus_on_by_time(group, TIME_MS).reindex(traces.columns).values
            )
        dt = float(pd.to_numeric(group["dt"]).iloc[0]) if "dt" in group else None
        yield key, group, times, traces.values, stimulus_on, dt


def _check_metric_inputs(df, response_col, category, metric):
    """Return False, with a warning, when the metric cannot be computed."""
    if response_col not in df.columns:
        logger.warning(f"No column {response_col}; {metric} is left empty")
        return False
    if metric in ONSET_METRICS and not (
        {"label_valid", "label_index"} & set(df.columns)
    ):
        logger.warning(
            f"{metric} needs label_valid or label_index to find the "
            "stimulus onset; the metric is left empty"
        )
        return False
    if "seed" not in df.columns:
        logger.warning(
            f"No seed column: {metric} is computed once per {category} value "
            "from all its rows, and has no error bars"
        )
    return True


def _normalize_summed(values, norm_keys):
    """Divide summed responses by their maximum within each normalization key.

    An undefined (NaN) value stays NaN; a group without a positive maximum
    becomes 0.
    """
    values = pd.Series(values, dtype=float)
    maxima = values.groupby(norm_keys).transform("max")
    return (values / maxima).where(maxima > 0, 0.0).where(values.notna())


def calculate_metrics(df, focus_layer, parameter, category, metric):
    """Calculate one metric value per (category, seed, parameter value).

    The seed is the unit of analysis: for each category value, seed and
    parameter value, the response is averaged over all samples at each
    ``time_ms``, and the metric is taken from that mean trace. Error bars over
    the returned values are therefore across seeds, the independent
    replicates. Metrics used to be computed per sample and plotted from rows
    that repeated each sample's value at every timestep, which shrank the
    standard error by sqrt(n_timesteps); per-sample peak ratios also divided by
    near-zero first peaks of weakly driven samples. The spread across samples
    is reported by :func:`metric_summary`.

    Without a ``seed`` column, all rows of a category value form one group.

    'peak_ratio', 'summed_response' and 'peak_time' need the stimulus samples,
    from ``label_valid`` or ``label_index``; without them, or without a
    pre-stimulus sample, the metric is left empty with a warning.

    - 'peak_ratio': ratio of the two strongest peaks of the response above its
      pre-stimulus level (:func:`subtract_prestimulus_level`), at least
      ``PEAK_RATIO_MIN_SEPARATION_MS`` apart in ``time_ms``.
    - 'summed_response': integral of the evoked response over ``time_ms``
      (:func:`summed_evoked_response`), divided by the maximum over parameter
      values of the same category value and seed.
    - 'peak_time': time of the peak after stimulus onset, in ms. The onset is
      the start of the first stimulus step, ``time_ms - dt`` of that step;
      Groen et al. (2022) measure time-to-peak from onset as well.
    - 'peak_height': maximum of the mean trace.

    Returns:
        ``df`` with the column ``{focus_layer}_{metric}``, holding each
        group's value in every row of the group. Use :func:`metric_table` to
        plot one row per group.
    """
    require_time_ms(df)
    df = df.copy()
    metric_col = f"{focus_layer}_{metric}"
    if metric_col in df.columns:
        return df
    df[metric_col] = np.nan
    response_col = f"{focus_layer}_response_avg"
    if not _check_metric_inputs(df, response_col, category, metric):
        return df
    logger.info(
        f"Calculating {metric} for {focus_layer}: {df[category].nunique()} "
        f"categories × {df[parameter].nunique()} parameter values × "
        f"{df['seed'].nunique() if 'seed' in df.columns else 1} seeds, each "
        "from the mean trace over its samples"
    )

    undefined = []
    for key, group, times, traces, stimulus_on, dt in _metric_groups(
        df, response_col, parameter, category, metric
    ):
        if metric == "peak_ratio" and key[-1] == 0:
            continue  # interval=0 is a single pulse: no second peak
        try:
            value = _trace_metrics(
                times, np.nanmean(traces, axis=0), stimulus_on, dt, metric
            )[0]
        except ValueError as e:
            undefined.append((key, str(e)))
            continue
        if metric == "peak_ratio" and value == 0:
            logger.warning(
                f"peak_ratio=0 for {key}: <2 positive evoked peaks, or peaks "
                f"<{PEAK_RATIO_MIN_SEPARATION_MS:g} ms apart"
            )
        df.loc[group.index, metric_col] = value

    if undefined:
        logger.warning(
            f"{metric} is undefined for {len(undefined)} groups and left empty "
            f"for them; first: {undefined[0][0]}: {undefined[0][1]}"
        )

    if metric == "summed_response":
        norm_cols = [category] + (["seed"] if "seed" in df.columns else [])
        df[metric_col] = _normalize_summed(
            df[metric_col], [df[c] for c in norm_cols]
        ).values
    return df


def metric_summary(df, focus_layer, parameter, category, metric):
    """Mean and spread of a metric across seeds and across samples.

    For each (category, parameter value):

    - ``mean_over_seeds``, ``sd_over_seeds``, ``n_seeds``: from the per-seed
      values of :func:`calculate_metrics` (metric of the sample-averaged
      trace); the plotted error bars are the SE of these.
    - ``mean_over_samples``, ``median_over_samples``, ``sd_over_samples``,
      ``n_samples``: from the metric of every single sample's trace, pooled
      over seeds. summed_response is normalized per sample (by its maximum
      over parameter values). Per-sample peak ratios divide by the sample's
      own first evoked peak, so weakly driven samples give extreme values;
      the median is less sensitive to them than the mean.

    Returns:
        DataFrame with one row per (category, parameter value).
    """
    require_time_ms(df)
    response_col = f"{focus_layer}_response_avg"
    metric_col = f"{focus_layer}_{metric}"
    if not _check_metric_inputs(df, response_col, category, metric):
        return pd.DataFrame()
    has_seed = "seed" in df.columns

    per_seed = metric_table(
        calculate_metrics(df, focus_layer, parameter, category, metric),
        metric_col,
        category,
        parameter,
    )

    rows = []
    for key, _, times, traces, stimulus_on, dt in _metric_groups(
        df, response_col, parameter, category, metric
    ):
        if metric == "peak_ratio" and key[-1] == 0:
            continue
        try:
            values = _trace_metrics(times, traces, stimulus_on, dt, metric)
        except ValueError:
            continue
        for sample, value in enumerate(values):
            rows.append(
                {
                    category: key[0],
                    "seed": key[1] if has_seed else None,
                    parameter: key[-1],
                    "sample": sample,
                    "value": value,
                }
            )
    per_sample = pd.DataFrame(rows)
    if per_sample.empty:
        return pd.DataFrame()
    if metric == "summed_response":
        per_sample["value"] = _normalize_summed(
            per_sample["value"],
            [
                per_sample[category],
                per_sample["seed"].fillna(-1),
                per_sample["sample"],
            ],
        ).values

    seeds = per_seed.groupby([category, parameter], sort=False, observed=True)[
        metric_col
    ].agg(mean_over_seeds="mean", sd_over_seeds="std", n_seeds="count")
    samples = per_sample.groupby([category, parameter], sort=False)["value"].agg(
        mean_over_samples="mean",
        median_over_samples="median",
        sd_over_samples="std",
        n_samples="count",
    )
    summary = seeds.join(samples, how="outer").reset_index()
    summary.insert(2, "metric", metric)
    summary.insert(3, "layer", focus_layer)
    return summary


def write_metric_summary(summary, output, focus_layer, metric):
    """Write a :func:`metric_summary` table beside a figure.

    The file is ``{figure stem}_{layer}_{metric}_summary.csv`` in the
    figure's directory; it returns that path, or None for an empty table.
    """
    from pathlib import Path

    if summary is None or summary.empty:
        return None
    output = Path(output)
    path = output.with_name(f"{output.stem}_{focus_layer}_{metric}_summary.csv")
    summary.to_csv(path, index=False)
    logger.info(f"Metric summary written to {path}")
    return path


def tidy_metric_summary(summary, category, parameter, **labels):
    """Give a :func:`metric_summary` table columns shared by every grouping.

    The category and parameter columns are renamed to ``group_value`` and
    ``parameter_value``, their names go to ``grouping`` and ``parameter``, and
    each keyword becomes a constant column (e.g. ``experiment="interval"``),
    so tables of different experiments and groupings concatenate.
    """
    if summary is None or summary.empty:
        return pd.DataFrame()
    tidy = summary.rename(
        columns={category: "group_value", parameter: "parameter_value"}
    )
    tidy.insert(0, "grouping", category)
    tidy.insert(1, "parameter", parameter)
    for position, (name, value) in enumerate(labels.items()):
        tidy.insert(position, name, value)
    return tidy


def metric_table(df, metric_col, category, parameter):
    """One row per (category, seed, parameter value) with its metric value.

    :func:`calculate_metrics` writes each group's value into every row of the
    group; plotting those rows would weight every value by its row count and
    shrink the error bars. Seaborn's error bars over this table are across
    seeds.
    """
    cols = [category] + (["seed"] if "seed" in df.columns else []) + [parameter]
    return (
        df.dropna(subset=[metric_col])
        .groupby(cols, as_index=False, sort=False, observed=True)[metric_col]
        .first()
    )


def create_panel_a(
    fig,
    df,
    layer_names,
    parameter,
    category,
    param_value,
    hue_values,
    colors,
    config,
):
    """Create Panel A: Ridge plot for layers at middle parameter value."""
    plots_start = DYNAMICS_LAYOUT["plots_start"]
    left_width = DYNAMICS_LAYOUT["left_plots_width"]
    upper_top = DYNAMICS_LAYOUT["upper_top"]
    upper_bottom = DYNAMICS_LAYOUT["upper_bottom"]

    # Filter data for middle parameter value
    panel_data = _filter_data_for_column(df, parameter, param_value)

    # Calculate layout parameters for ridge plots compatible with plot_responses
    panel_height = upper_top - upper_bottom

    # Create ridge plots for layers with proper layout parameters
    ridge_axes = _plot_response_ridges(
        fig=fig,
        column_left=plots_start,
        column_width=left_width,
        data=panel_data,
        subplot_var="layers",
        subplot_key="layers",
        subplot_values=layer_names,
        hue_var="category",
        hue_key=category,
        hue_values=hue_values,
        colors=colors,
        show_ylabel=False,  # We'll add custom y-label
        config=config,
        # Override layout parameters to position correctly in Panel A
        title_bot=upper_top,
        title_pad=0.0,  # No title in this panel
        accuracy_height=0.0,  # No accuracy panel
        accuracy_pad=0.0,
        legend_height=0.0,  # No legend in individual panels
        legend_pad=0.0,
        ridge_top=upper_top,
        ridge_height=panel_height,
        ridge_overlap=0.2,
        **RESPONSES_FORMATTING,
    )

    # Remove x-axis margins for all ridge plot axes
    for ax in ridge_axes:
        if hasattr(ax, "get_xlim"):
            xlim = ax.get_xlim()
            # Set xlim to data range with no margins
            ax.set_xlim(left=0, right=xlim[1])
            # ax.margins(x=0)

    # Add custom Y-axis label for the panel
    exp_info = determine_experiment_info(parameter, config)
    param_display = format_parameter_value(param_value, parameter)
    fig.text(
        x=DYNAMICS_LAYOUT["y_label_x_position"],
        y=(upper_top + upper_bottom) / 2,
        s=f"Layer Response ({exp_info['label']} = {param_display})",
        rotation=90,
        verticalalignment="center",
        fontsize=RESPONSES_FORMATTING["fontsize_label"],
        fontweight="bold",
    )

    return ridge_axes


def create_panel_b(
    fig,
    df,
    focus_layer,
    parameter,
    category,
    param_values,
    hue_values,
    colors,
    config,
    normalize=False,
):
    """Create Panel B: Ridge plot for focus layer across all parameter values.

    With ``normalize='max'``, each model (hue) is scaled by one factor across
    all parameter values, so ridges stay comparable within a model.
    """
    plots_start = DYNAMICS_LAYOUT["plots_start"]
    left_width = DYNAMICS_LAYOUT["left_plots_width"]
    lower_top = DYNAMICS_LAYOUT["lower_top"]
    lower_bottom = DYNAMICS_LAYOUT["lower_bottom"]

    panel_data = df.copy()

    # Add focus layer response as the y-variable for each parameter subplot
    focus_response_col = f"{focus_layer}_response_avg"
    if focus_response_col not in panel_data.columns:
        logger.error(
            f"Focus layer response column '{focus_response_col}' not found in data"
        )
        return []

    # Calculate layout parameters
    panel_height = lower_top - lower_bottom

    # For Panel B, we plot parameter values as subplots and category as hue
    # But we need to use a single focus layer response column for all subplots
    ridge_axes = _plot_response_ridges(
        fig=fig,
        column_left=plots_start,
        column_width=left_width,
        data=panel_data,
        subplot_var="parameter",
        subplot_key=parameter,
        subplot_values=param_values,
        hue_var="category",
        hue_key=category,
        hue_values=hue_values,
        colors=colors,
        show_ylabel=False,  # We'll add custom y-label
        config=config,
        # Override layout parameters to position correctly in Panel B
        title_bot=lower_top,
        title_pad=0.0,  # No title in this panel
        accuracy_height=0.0,  # No accuracy panel
        accuracy_pad=0.0,
        legend_height=0.0,  # No legend in individual panels
        legend_pad=0.0,
        ridge_top=lower_top,
        ridge_height=panel_height,
        ridge_overlap=0.2,
        # Add focus layer info so the function knows which response to plot
        focus_layer=focus_layer,
        normalize=normalize,
        **RESPONSES_FORMATTING,
    )

    # Remove x-axis margins for all ridge plot axes
    for ax in ridge_axes:
        if hasattr(ax, "get_xlim"):
            xlim = ax.get_xlim()
            # Set xlim to data range with no margins
            ax.set_xlim(left=0, right=xlim[1])

    # Add custom Y-axis label
    layer_display = get_display_name(focus_layer, config) or focus_layer.upper()
    label = (
        f"Normalized Layer Response ({layer_display})"
        if normalize
        else f"Layer Response ({layer_display})"
    )
    fig.text(
        x=DYNAMICS_LAYOUT["y_label_x_position"],
        y=(lower_top + lower_bottom) / 2,
        s=label,
        rotation=90,
        verticalalignment="center",
        fontsize=RESPONSES_FORMATTING["fontsize_label"],
        fontweight="bold",
    )

    return ridge_axes


def create_panel_c(fig):
    """Create Panel C: Empty panel for custom content."""
    plots_start = DYNAMICS_LAYOUT["plots_start"]
    left_width = DYNAMICS_LAYOUT["left_plots_width"]
    gap_width = DYNAMICS_LAYOUT["gap_width"]
    right_width = DYNAMICS_LAYOUT["right_plots_width"]
    upper_top = DYNAMICS_LAYOUT["upper_top"]
    upper_bottom = DYNAMICS_LAYOUT["upper_bottom"]

    panel_height = upper_top - upper_bottom
    ax = fig.add_axes(
        [
            plots_start + left_width + gap_width,
            upper_bottom,
            right_width,
            panel_height,
        ]
    )
    ax.patch.set_alpha(0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    return ax


def create_panel_d(
    fig, df, focus_layer, parameter, category, exp_info, hue_values, colors, config
):
    """Create Panel D: Summary plot showing parameter effect on metrics."""
    plots_start = DYNAMICS_LAYOUT["plots_start"]
    left_width = DYNAMICS_LAYOUT["left_plots_width"]
    gap_width = DYNAMICS_LAYOUT["gap_width"]
    right_width = DYNAMICS_LAYOUT["right_plots_width"]
    lower_top = DYNAMICS_LAYOUT["lower_top"]
    lower_bottom = DYNAMICS_LAYOUT["lower_bottom"]

    # Calculate the actual visual height of Panel B ridge plots to match alignment
    # Ridge plots use overlap, so actual bottom is different from panel bottom
    n_param_values = len(df[parameter].unique())
    panel_height = lower_top - lower_bottom
    ridge_overlap = 0.2
    spacing = panel_height / n_param_values * (1 - ridge_overlap)
    plot_height = panel_height / n_param_values * 1.4
    actual_bottom = lower_top - (n_param_values - 1) * spacing - plot_height

    # Use the ridge plots visual area for Panel D
    summary_height = lower_top - actual_bottom
    summary_bottom = actual_bottom
    summary_left = plots_start + left_width + gap_width

    summary_ax = fig.add_axes(
        [summary_left, summary_bottom, right_width, summary_height]
    )
    summary_ax.patch.set_alpha(0)

    # Add title
    _ = get_display_name(focus_layer, config) or focus_layer.upper()
    _add_layer_circle(
        x=0.5, y=1.1, ax=summary_ax, layer_name=focus_layer, config=config
    )

    # Calculate metrics
    metric = exp_info["metric"]
    metric_col = f"{focus_layer}_{metric}"

    if metric_col not in df.columns:
        df = calculate_metrics(
            df=df,
            focus_layer=focus_layer,
            parameter=parameter,
            category=category,
            metric=metric,
        )

    df[category] = df[category].astype(str)
    hue_values_str = [str(val) for val in hue_values]

    if df[metric_col].notna().any():
        sns.lineplot(
            data=metric_table(df, metric_col, category, parameter),
            x=parameter,
            y=metric_col,
            ax=summary_ax,
            marker=None,
            hue=category,
            hue_order=hue_values_str,
            palette=colors,
            legend=False,
            errorbar="se",  # across seeds
            err_style="bars",
            linewidth=RESPONSES_FORMATTING["linewidth_main"],
            alpha=RESPONSES_FORMATTING["alpha_line"],
        )

        for line in summary_ax.get_lines():
            line.set_markeredgecolor("white")
            line.set_markeredgewidth(DYNAMICS_STYLE["marker_edge_width"])

        param_values = df[parameter].unique()
        param_values_sorted = sorted(param_values)
        summary_ax.set_xticks(param_values_sorted)

        # Remove x-axis and y-axis margins
        if len(param_values_sorted) > 0:
            summary_ax.set_xlim(min(param_values_sorted), max(param_values_sorted))
        summary_ax.margins(y=0)

        summary_ax.grid(True, which="major", linestyle=":", alpha=0.3)

        if exp_info["metric"] == "peak_ratio":
            summary_ax.axhline(
                y=1, color="gray", linestyle="--", linewidth=1, alpha=0.7
            )
        elif exp_info["metric"] == "summed_response":
            # Add linear prediction reference line
            # Linear prediction: normalized value = parameter / max_parameter
            param_values_unique = sorted(param_values)
            max_param = max(param_values_unique)
            linear_prediction = [p / max_param for p in param_values_unique]
            summary_ax.plot(
                param_values_unique,
                linear_prediction,
                "k--",
                linewidth=1.5,
                alpha=0.5,
                label="Linear prediction",
                zorder=1,
            )
    else:
        summary_ax.text(
            x=0.5,
            y=0.5,
            s="No summary data available",
            ha="center",
            va="center",
            fontsize=RESPONSES_FORMATTING["fontsize_label"],
            alpha=0.7,
        )

    xlabel = exp_info["full_label"]
    if is_ms_parameter(parameter):
        xlabel = f"{xlabel} (ms)"
    summary_ax.set_xlabel(xlabel, fontsize=RESPONSES_FORMATTING["fontsize_label"])
    summary_ax.set_ylabel(
        exp_info["y_label"],
        fontsize=RESPONSES_FORMATTING["fontsize_label"],
        fontweight="bold",
    )
    summary_ax.tick_params(
        axis="both", labelsize=RESPONSES_FORMATTING["fontsize_tick"]
    )
    sns.despine(ax=summary_ax, left=True, bottom=True)

    return summary_ax


def plot_unified_dynamics(
    df,
    focus_layer,
    *,
    parameter="tau",
    category="interval",
    experiment=None,
    save_path=None,
    config=None,
):
    """Create unified 4-panel dynamics visualization.

    ``df`` must carry ``time_ms`` (see ``load_result_data``).
    """
    logger.info("=" * 60)
    logger.info("Starting unified dynamics plotting")
    logger.info("=" * 60)

    # Validate inputs
    require_time_ms(df)
    if parameter not in df.columns:
        raise ValueError(f"Parameter column '{parameter}' not found")
    if category not in df.columns:
        raise ValueError(f"Category column '{category}' not found")

    # Initialize config if not provided
    if config is None:
        config = {"palette": {}, "naming": {}, "ordering": {}}

    # Determine experiment info
    experiment = experiment or parameter
    exp_info = determine_experiment_info(experiment, config)

    # Extract dimension values using plot_responses functions
    layer_names = _extract_dimension_values(df, "layers", "layers", config)
    hue_values = _extract_dimension_values(df, "category", category, config)
    param_values = _extract_dimension_values(df, "parameter", parameter, config)

    logger.info(f"Layers: {layer_names}")
    logger.info(f"Category values: {hue_values}")
    logger.info(f"Parameter values: {param_values}")

    # Get colors using plot_responses function
    colors = _get_colors_for_dimension(hue_values, category, config)

    # Select the middle parameter value that every category was run with
    middle_param_value = shared_middle_value(df, parameter, category, param_values)
    logger.info(f"Using middle parameter value: {middle_param_value}")

    # Create figure
    fig = plt.figure(
        figsize=(DYNAMICS_LAYOUT["figure_width"], DYNAMICS_LAYOUT["figure_height"])
    )
    sns.set_style("ticks")
    sns.set_context("talk")

    # Add panel labels
    add_panel_labels(fig)

    # Create panels
    logger.info("Creating Panel A: Layers")
    _ = create_panel_a(
        fig,
        df,
        layer_names,
        parameter,
        category,
        middle_param_value,
        hue_values,
        colors,
        config,
    )

    logger.info("Creating Panel B: Parameter variation")
    _ = create_panel_b(
        fig,
        df,
        focus_layer,
        parameter,
        category,
        param_values,
        hue_values,
        colors,
        config,
    )

    logger.info("Creating Panel C: Empty panel")
    _ = create_panel_c(fig)

    logger.info("Creating Panel D: Summary metrics")
    _ = create_panel_d(
        fig,
        df,
        focus_layer,
        parameter,
        category,
        exp_info,
        hue_values,
        colors,
        config,
    )

    # Add horizontal legend (positioned manually for dynamics layout)
    legend_left = DYNAMICS_LAYOUT["plots_start"]
    legend_width = DYNAMICS_LAYOUT[
        "left_plots_width"
    ]  # + DYNAMICS_LAYOUT["right_plots_width"]
    legend_height = DYNAMICS_LAYOUT["legend_height"]
    legend_bottom = DYNAMICS_LAYOUT["lower_top"] + DYNAMICS_LAYOUT["legend_margin"]

    _add_horizontal_legend(
        fig=fig,
        hue_var="category",
        hue_key=category,
        hue_values=hue_values,
        colors=colors,
        config=config,
        legend_bot=legend_bottom,
        # Override legend positioning for dynamics layout
        **(
            RESPONSES_FORMATTING
            | {
                "legend_height": legend_height,
                "left_margin": legend_left,
                "column_width": legend_width,
                "max_elements": 4,
            }
        ),
    )

    # Save figure
    if save_path:
        logger.info(f"Saving figure to {save_path}")
        save_plot(file_path=Path(save_path), dpi=300)

    logger.info("=" * 60)
    logger.info("Dynamics plotting complete")
    logger.info("=" * 60)

    return fig


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Create unified dynamics visualization"
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="Path(s) to response data CSV file(s). Multiple paths will be concatenated.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path to save output figure"
    )
    parser.add_argument(
        "--parameter", type=str, required=True, help="Parameter column name"
    )
    parser.add_argument("--experiment", type=str, help="Experiment name")
    parser.add_argument(
        "--category", type=str, required=True, help="Category column name"
    )
    parser.add_argument(
        "--focus-layer", type=str, default="V1", help="Layer to focus on"
    )
    parser.add_argument("--palette", type=str, help="JSON color palette")
    parser.add_argument("--naming", type=str, help="JSON naming dict")
    parser.add_argument("--ordering", type=str, help="JSON ordering dict")

    args = parser.parse_args()

    # Load data; every file gets its time base (dt, time_ms) from itself
    df = load_result_data(args.data)
    logger.info(f"Loaded {len(df)} rows from {len(args.data)} file(s)")

    # Load config
    config = load_config_from_args(
        palette_str=args.palette,
        naming_str=args.naming,
        ordering_str=args.ordering,
    )

    # Create plot; legacy step parameters are plotted by their ms columns
    plot_unified_dynamics(
        df=df,
        focus_layer=args.focus_layer,
        parameter=ms_parameter_key(df, args.parameter),
        category=ms_parameter_key(df, args.category),
        experiment=args.experiment,
        save_path=args.output,
        config=config,
    )


if __name__ == "__main__":
    main()
