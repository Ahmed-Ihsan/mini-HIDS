from hids.datasets.lidds import (
    ScLine,
    exploit_start_ns,
    iter_lidds,
    parse_sc_line,
    read_metadata,
    verify_lidds,
)
from tests.fixtures.lidds import make_recording

L = "1631209047761484608 33 1001 apache2 1002 read > fd=9(<f>/etc/x) size=10"
T0 = 1_631_209_047_000_000_000
NORMAL = {"exploit": False, "time": {}}


def test_parse_entry_line():
    assert parse_sc_line(L) == ScLine(1631209047761484608, 1001, "apache2", 1002, "read", ">", None)


def test_parse_exit_ret_with_errno():
    assert parse_sc_line("5 0 1 a 1 open < res=-2(ENOENT) name=/x").ret == -2


def test_parse_exit_ret_na():
    assert parse_sc_line("5 0 1 a 1 open < res=<NA> name=/x").ret is None
    assert parse_sc_line("5 0 1 a 1 open < name=/x").ret is None


def test_malformed_lines_skipped_and_counted(tmp_path):
    make_recording(tmp_path / "S1/training", "r1",
        ["1 0 1 a 1 read > fd=1", "1 0 1 a 1 read < res=1", "garbage", "2 0 1 a X read >"], NORMAL)
    td = next(iter_lidds(tmp_path, frozenset()))
    assert td.stats.malformed_lines == 2 and td.events.height == 1


def test_metadata_python_literal_parsed(tmp_path):
    make_recording(tmp_path / "S1/training", "r1", ["1 0 1 a 1 read > fd=1"], NORMAL, literal=True)
    assert next(iter_lidds(tmp_path, frozenset())).trace["kind"] == "normal"
    assert read_metadata("{'exploit': False}") == {"exploit": False}


def test_attack_labels_by_exploit_time(tmp_path):
    lines = [f"{T0 + t} 0 1 a 1 read > fd=1" for t in (100, 200, 300)]
    make_recording(tmp_path / "S1/test/normal_and_attack", "a1", lines,
        {"exploit": True, "time": {"exploit": [{"absolute": T0 + 200, "name": "x", "source": "y"}]}})
    td = next(iter_lidds(tmp_path, frozenset()))
    assert td.events["label"].to_list() == [0, 1, 1]
    assert set(td.events["label_source"]) == {"exploit_time"}
    assert td.events["attack_type"].to_list() == [None, "S1", "S1"]
    assert (td.trace["exploit_start_ts"], td.trace["exploit_start_idx"], td.trace["native_split"]) == (T0 + 200, 1, "test")
    assert (td.trace["kind"], td.trace["group"], td.trace["run"]) == ("attack", "S1", None)
    assert td.trace["source_file"] == "lidds/S1/test/normal_and_attack/a1.zip"
    assert td.trace["session_id"] == "a1" and td.trace["start_ts"] == T0 + 100
    assert td.trace["duration_s"] == 200 / 1e9


def test_exploit_after_all_events(tmp_path):
    make_recording(tmp_path / "S1/test/normal_and_attack", "a1", [f"{T0} 0 1 a 1 read > fd=1"],
        {"exploit": True, "time": {"exploit": [{"absolute": T0 + 5}]}})
    td = next(iter_lidds(tmp_path, frozenset()))
    assert td.events["label"].to_list() == [0]
    assert td.trace["exploit_start_ts"] == T0 + 5 and td.trace["exploit_start_idx"] is None


def test_exploit_missing_time_is_attack_all_zero(tmp_path):
    make_recording(tmp_path / "S1/test/normal", "a1", ["1 0 1 a 1 read > fd=1"],
        {"exploit": True, "time": {}})
    td = next(iter_lidds(tmp_path, frozenset()))
    assert td.trace["kind"] == "attack" and td.trace["group"] == "S1"
    assert td.events["label"].to_list() == [0]
    assert set(td.events["label_source"]) == {"exploit_time"}
    assert td.trace["exploit_start_ts"] is None and td.trace["exploit_start_idx"] is None


def test_exploit_seconds_normalised():
    assert exploit_start_ns({"exploit": True, "time": {"exploit": [{"absolute": 1.5}]}}) == 1_500_000_000


def test_exploit_start_ns_min_and_none():
    m = {"exploit": True, "time": {"exploit": [{"absolute": T0 + 9}, {"absolute": T0 + 3}]}}
    assert exploit_start_ns(m) == T0 + 3
    assert exploit_start_ns({"exploit": False, "time": {"exploit": [{"absolute": T0}]}}) is None
    assert exploit_start_ns({"exploit": True, "time": {}}) is None
    assert exploit_start_ns({"exploit": True}) is None


def test_merge_and_non_syscall_drop(tmp_path):
    make_recording(tmp_path / "S1/validation", "r1",
        ["1 0 1 a 1 read > fd=1", "2 0 1 a 1 switch > next=2", "3 0 1 a 1 read < res=4"], NORMAL)
    td = next(iter_lidds(tmp_path, frozenset({"switch"})))
    assert td.events.select("syscall", "ret").rows() == [("read", 4)]
    assert (td.stats.non_syscall_dropped, td.stats.merged_pairs) == (1, 1)
    assert td.trace["native_split"] == "validation"
    assert set(td.events["label_source"]) == {"dataset_recording"} and td.events["label"].to_list() == [0]


def test_missing_member(tmp_path):
    make_recording(tmp_path / "S1/training", "r1", ["1 0 1 a 1 read > fd=1"], NORMAL, omit=("json",))
    make_recording(tmp_path / "S1/training", "r2", ["1 0 1 a 1 read > fd=1"], NORMAL, omit=("sc",))
    tds = list(iter_lidds(tmp_path, frozenset()))
    assert [t.stats.error for t in tds] == ["missing_member: r1.json", "missing_member: r2.sc"]
    assert all(t.events is None for t in tds)


def test_verify_lidds(tmp_path):
    for sub in ("training", "validation", "test/normal", "test/normal_and_attack"):
        make_recording(tmp_path / "S1" / sub, "r1", ["1 0 1 a 1 read > fd=1"], NORMAL)
    rep = verify_lidds(tmp_path)
    assert rep.ok and rep.problems == []
    assert rep.counts == {"S1/training": 1, "S1/validation": 1, "S1/test_normal": 1, "S1/test_attack": 1}


def test_verify_lidds_missing(tmp_path):
    assert not verify_lidds(tmp_path).ok


def test_out_of_order_lines_sorted_by_timestamp(tmp_path):
    lines = [f"{T0 + t} 0 1 a 1 read > fd=1" for t in (300, 100, 200)]
    make_recording(tmp_path / "S1/test/normal_and_attack", "a1", lines,
        {"exploit": True, "time": {"exploit": [{"absolute": T0 + 150}]}})
    td = next(iter_lidds(tmp_path, frozenset()))
    assert td.events["event_idx"].to_list() == [0, 1, 2]
    assert td.events["timestamp"].to_list() == [T0 + 100, T0 + 200, T0 + 300]
    assert td.events["label"].to_list() == [0, 1, 1]
    assert td.trace["exploit_start_idx"] == 1 and td.trace["start_ts"] == T0 + 100
    assert td.trace["duration_s"] >= 0


def _bad_then_good(tmp_path, prefix):
    make_recording(tmp_path / "S1/training", "r2", ["1 0 1 a 1 read > fd=1"], NORMAL)
    tds = list(iter_lidds(tmp_path, frozenset()))
    assert [t.trace["session_id"] for t in tds] == ["r1", "r2"]
    assert tds[0].events is None and tds[0].stats.error.startswith(prefix)
    assert tds[1].events is not None and tds[1].stats.error is None


def test_corrupt_zip_recorded_and_continues(tmp_path):
    d = tmp_path / "S1/training"
    d.mkdir(parents=True)
    (d / "r1.zip").write_bytes(b"not a zip at all")
    _bad_then_good(tmp_path, "bad_zip:")


def test_corrupt_metadata_recorded_and_continues(tmp_path):
    make_recording(tmp_path / "S1/training", "r1", ["1 0 1 a 1 read > fd=1"], NORMAL)
    import zipfile
    p = tmp_path / "S1/training/r1.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("r1.sc", "1 0 1 a 1 read > fd=1\n")
        z.writestr("r1.json", "{not valid")
    _bad_then_good(tmp_path, "bad_metadata:")


def test_non_numeric_absolute_recorded_and_continues(tmp_path):
    make_recording(tmp_path / "S1/training", "r1", ["1 0 1 a 1 read > fd=1"],
        {"exploit": True, "time": {"exploit": [{"absolute": "abc"}]}})
    _bad_then_good(tmp_path, "bad_metadata:")
