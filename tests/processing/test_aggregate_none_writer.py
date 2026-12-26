"""A category value 'none' survives aggregation as the string 'none'.

guess_type turns rctype=none, parsed from the model path, into None; written
as an empty field, pd.read_csv read it back as missing and groupby dropped
the variant.
"""

import pandas as pd

from dynvision.processing import aggregate_experiment_data as agg
from dynvision.processing.process_test_data import FileMetadata


def _write_inputs(tmp_path):
    data = tmp_path / "test_data.csv"
    pd.DataFrame(
        {"times_index": [0, 1], "dt": [2.0, 2.0], "V1_response_avg": [0.1, 0.2]}
    ).to_csv(data, index=False)
    config = tmp_path / "test_outputs.csv.config.yaml"
    config.write_text("data.tstim: 10\n")
    return data, config


def test_none_category_is_written_as_the_string_none(tmp_path, monkeypatch):
    data, config = _write_inputs(tmp_path)
    monkeypatch.setattr(
        agg,
        "extract_metadata_for_aggregation",
        lambda **kwargs: FileMetadata(
            parameter_value="10", category_value=None, extra_values={}
        ),
    )
    df = agg.load_test_data_with_metadata(
        test_data_file=data,
        config_file=config,
        data_arg_key="tstim",
        category="rctype",
        extra_parameters=[],
    )
    assert (df["rctype"] == "none").all()

    out = tmp_path / "aggregated.csv"
    df.to_csv(out, index=False)
    reread = pd.read_csv(out)
    assert reread["rctype"].notna().all()
    assert list(reread.groupby("rctype").groups) == ["none"]


def test_other_category_values_are_unchanged(tmp_path, monkeypatch):
    data, config = _write_inputs(tmp_path)
    monkeypatch.setattr(
        agg,
        "extract_metadata_for_aggregation",
        lambda **kwargs: FileMetadata(
            parameter_value="10", category_value="full", extra_values={}
        ),
    )
    df = agg.load_test_data_with_metadata(
        test_data_file=data,
        config_file=config,
        data_arg_key="tstim",
        category="rctype",
        extra_parameters=[],
    )
    assert (df["rctype"] == "full").all()
