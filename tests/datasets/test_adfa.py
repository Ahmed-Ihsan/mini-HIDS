from hids.datasets.adfa import iter_adfa, load_i386_table, verify_adfa
from hids.datasets.common import TRACE_COLUMNS
from tests.fixtures.adfa import make_adfa


def _get(tmp_path, sid):
    return next(d for d in iter_adfa(make_adfa(tmp_path), load_i386_table()) if d.trace["session_id"] == sid)


def test_i386_known_numbers():
    t = load_i386_table()
    assert (t[3], t[5], t[102], t[192], t[140]) == ("read", "open", "socketcall", "mmap2", "_llseek")


def test_training_trace(tmp_path):
    td = _get(tmp_path, "UTD-0001")
    assert td.events["syscall"].to_list() == ["read", "write", "close"]
    assert td.events["event_idx"].to_list() == [0, 1, 2] and td.events["timestamp"].null_count() == 3
    assert td.trace["native_split"] == "training" and td.trace["kind"] == "normal"
    assert td.stats.unknown_syscalls == 0
    assert list(td.trace) == TRACE_COLUMNS and td.trace["n_events"] == 3
    assert td.trace["source_file"] == "adfa/Training_Data_Master/UTD-0001.txt"
    assert set(td.events["label_source"]) == {"dataset_trace"}


def test_attack_trace_labels_family_and_run(tmp_path):
    td = _get(tmp_path, "UAD-Adduser-1-1")
    assert td.events["label"].to_list() == [1, 1, 1] and set(td.events["attack_type"]) == {"Adduser"}
    assert td.events["syscall"][2] == "unknown_9999"
    assert (td.trace["group"], td.trace["run"], td.trace["native_split"]) == ("Adduser", 1, None)
    assert td.trace["kind"] == "attack"
    assert td.stats.unknown_syscalls == 1


def test_empty_trace_skipped_and_counted(tmp_path):
    td = _get(tmp_path, "UTD-0002")
    assert td.events is None and td.stats.error == "empty_trace"
    assert td.trace["n_events"] == 0 and list(td.trace) == TRACE_COLUMNS


def test_non_integer_tokens_counted(tmp_path):
    root = make_adfa(tmp_path)
    (root / "Validation_Data_Master" / "UVD-0001.txt").write_text("5 x 6 1.5")
    td = next(d for d in iter_adfa(root, load_i386_table()) if d.trace["session_id"] == "UVD-0001")
    assert td.events["syscall"].to_list() == ["open", "close"]
    assert td.stats.malformed_lines == 2


def test_verify_adfa(tmp_path):
    r = verify_adfa(make_adfa(tmp_path))
    assert r.ok and r.counts == {"training": 2, "validation": 1, "attack_traces": 1, "attack_runs": 1, "attack_families": 1}
    assert not verify_adfa(tmp_path / "missing").ok
