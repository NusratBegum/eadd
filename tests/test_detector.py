import json

import pytest

from eadd import EADD
from eadd.cli import detect, main
from eadd.synthetic import drift_stream


def alarms(pattern, seed=3000):
    stream, truth = drift_stream(pattern, seed=seed)
    d = EADD(seed=seed)
    return [d.get_last_report() for x in stream if d.update(x)], truth


def test_no_alarm_on_stable_stream():
    assert alarms("stable")[0] == []


@pytest.mark.parametrize("pattern, first_t", [("abrupt", 3199), ("gradual", 3799), ("incremental", 3749)])
def test_same_alarm_as_thesis_detector(pattern, first_t):
    # sample indices checked against detectors/eadd.py of the thesis code with the final settings
    found, truth = alarms(pattern)
    assert found[0]["t"] == first_t >= truth[0]


def test_ranking_names_the_drifting_features():
    report = alarms("abrupt")[0][0]
    assert report["auc"] >= 0.7 and report["p_value"] <= 0.05 * 2 / 3
    assert set(list(report["features"])[:2]) == {"f0", "f1"}
    assert sum(report["features"].values()) == pytest.approx(100)


def test_reference_fills_before_any_test():
    d = EADD(n_reference_samples=100, n_current_samples=50, seed=0)
    assert not any(d.update({"a": float(i), "b": 0.0}) for i in range(100))
    assert len(d.reference_window) == 100 and d.current_window == []


def test_cli_detect_csv(tmp_path, capsys):
    stream, _ = drift_stream("abrupt", seed=3000)
    rows = list(stream)
    path = tmp_path / "s.csv"
    path.write_text("id," + ",".join(rows[0]) + "\n" + "".join(
        f"{i}," + ",".join(str(v) for v in r.values()) + "\n" for i, r in enumerate(rows)))
    assert detect(str(path), columns=list(rows[0]), seed=3000)[0]["t"] == 3199
    assert main(["detect", str(path), "--columns", "f0", "f1", "f2", "f3", "f4", "--seed", "3000", "--json"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["t"] == 3199


def test_cli_rejects_text_column(tmp_path, capsys):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,x\n")
    assert main(["detect", str(path)]) == 2
    assert "number" in capsys.readouterr().err


def test_unknown_pattern_rejected():
    with pytest.raises(ValueError):
        drift_stream("sideways")
