import polars as pl

from hids.datasets.merge import MergeStats, filter_non_syscall, merge_entry_exit

COLS = ["tid", "syscall", "dir", "timestamp", "ret"]


def raw(rows):
    return pl.DataFrame(
        rows,
        schema={"tid": pl.Int64, "syscall": pl.String, "dir": pl.String,
                "timestamp": pl.Int64, "ret": pl.Int64},
        orient="row",
    )


def test_pairs_entry_and_exit():
    out, st = merge_entry_exit(raw([(1, "read", ">", 100, None), (1, "read", "<", 105, 3)]))
    assert out.select("syscall", "timestamp", "ret").rows() == [("read", 100, 3)]
    assert st == MergeStats(1, 0, 0)


def test_interleaved_threads():
    out, _ = merge_entry_exit(raw([(1, "read", ">", 1, None), (2, "write", ">", 2, None),
                                   (1, "read", "<", 3, 5), (2, "write", "<", 4, 7)]))
    assert out.select("tid", "syscall", "ret").rows() == [(1, "read", 5), (2, "write", 7)]


def test_unmatched_entry_kept_with_null_ret():
    out, st = merge_entry_exit(raw([(1, "close", ">", 9, None)]))
    assert out["ret"][0] is None and st.unmatched_entries == 1


def test_unmatched_exit_kept_with_exit_timestamp():
    out, st = merge_entry_exit(raw([(1, "read", "<", 50, 7), (1, "open", ">", 60, None),
                                    (1, "open", "<", 61, 3)]))
    assert out.select("syscall", "timestamp", "ret").rows() == [("read", 50, 7), ("open", 60, 3)]
    assert st == MergeStats(1, 0, 1)


def test_entry_then_exit_of_other_syscall_are_both_unmatched():
    out, st = merge_entry_exit(raw([(1, "read", ">", 1, None), (1, "write", "<", 2, 4)]))
    assert out.height == 2 and st == MergeStats(0, 1, 1)


def test_filter_non_syscall():
    kept, dropped = filter_non_syscall(
        raw([(1, "switch", ">", 1, None), (1, "read", ">", 2, None)]), frozenset({"switch"}))
    assert kept["syscall"].to_list() == ["read"] and dropped == 1


def test_empty_input():
    out, st = merge_entry_exit(raw([]))
    assert out.height == 0 and st == MergeStats(0, 0, 0)
    assert out.columns == ["tid", "syscall", "timestamp", "ret"]


def test_row_count_invariant_and_passthrough():
    rows = [
        (1, "read", ">", 1, None), (2, "write", ">", 2, None),
        (3, "open", "<", 3, 9),            # unmatched exit
        (1, "read", "<", 4, 5), (2, "write", "<", 5, 7),
        (1, "close", ">", 6, None),        # unmatched entry
        (2, "read", ">", 7, None), (2, "write", "<", 8, 1),  # mismatched -> both unmatched
        (1, "read", ">", 9, None), (1, "read", "<", 10, 0),
    ]
    df = raw(rows).with_columns(
        pid=pl.col("tid") * 100, comm=pl.format("c{}", pl.col("tid")))
    snapshot = df.clone()
    out, st = merge_entry_exit(df)
    assert df.equals(snapshot)  # input not mutated
    consumed = st.merged_pairs
    assert out.height + consumed == df.height
    assert out.height == st.merged_pairs + st.unmatched_entries + st.unmatched_exits
    assert st == MergeStats(3, 2, 2)
    assert out.columns == ["tid", "syscall", "timestamp", "ret", "pid", "comm"]
    assert out.select("tid", "syscall", "timestamp", "ret").rows() == [
        (1, "read", 1, 5), (2, "write", 2, 7), (3, "open", 3, 9), (1, "close", 6, None),
        (2, "read", 7, None), (2, "write", 8, 1), (1, "read", 9, 0)]
    assert all(r[0] * 100 == r[1] and r[2] == f"c{r[0]}"
               for r in out.select("tid", "pid", "comm").rows())
