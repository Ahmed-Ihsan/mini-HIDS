"""The `hids` command line."""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

import polars as pl

import hids
from hids.bench.leakage import (L1_FILE, L3_FILE, L3_SUMMARY_FILE, L4_FILE, l1_table,
                                l2_table, l3_runs, l3_table, l4_table)
from hids.bench.provenance import code_version, data_fingerprint, plan_runs, save_plan
from hids.bench.runner import L2_FILE, atomic_write_parquet, compact_results
from hids.bench.scheduler import run_parallel
from hids.bench.splits import assign_splits, load_splits, save_splits
from hids.bench.worker import JobContext
from hids.collect.validate import main as validate_main
from hids.config import Config, load_alias_map, load_config
from hids.datasets.adfa import verify_adfa
from hids.datasets.ingest import IngestFailed, ingest_source
from hids.datasets.lidds import verify_lidds
from hids.features.store import SequenceStore, link_store, load_store, write_store
from hids.features.windows import cap_windows, make_windows, relabel_control, save_windows
from hids.lineage import (caps_file, splits_file, splits_lineage_file, splits_stale,
                          stale_windows, store_dir, windows_file, windows_lineage_file)
from hids.models.registry import REGISTRY
from hids.paths import Paths
from hids.report.html import write_rank_matrix, write_report
from hids.report.leaderboard import write_leaderboards
from hids.report.ranks import top_k_models

EXPERIMENTS = ["E1", "E2", "E3", "E3C", "E4", "L3"]
DEFAULT_FEATURE_SETS = {"E1": ["F1", "F2", "F3", "F4", "F5"],
                        "E2": ["F1", "F2", "F3", "F4"],
                        "E3": ["F1", "F2", "F3", "F4", "F5"],
                        "E3C": ["F1", "F2", "F3", "F4", "F5"],
                        "E4": ["F1", "F2", "F3", "F4"]}


def _csv(s: str | None, cast=str) -> list | None:
    return [cast(x) for x in s.split(",") if x] if s else None


def _saved_sizes(paths: Paths, exp: str) -> list[int]:
    d = paths.windows / exp
    # skip the w=<size>.caps.parquet sidecar (same filter as the report's datasets section)
    return sorted(int(f.stem.split("=")[1]) for f in d.glob("w=*.parquet")
                  if not f.name.endswith(".caps.parquet")) if d.is_dir() else []


def _cmd_data_verify(a, paths, cfg) -> int:
    ok = True
    for name, fn in (("adfa", verify_adfa), ("lidds", verify_lidds)):
        r = fn(paths.raw / name)
        print(f"{name}: ok={r.ok} counts={r.counts}")
        for p in r.problems:
            print(f"  problem: {p}")
        ok &= r.ok
    return 0 if ok else 1


def _cmd_ingest(a, paths, cfg) -> int:
    try:
        s = ingest_source(a.source, paths, cfg)
    except IngestFailed as e:
        print(str(e), file=sys.stderr)
        return 1
    print(f"{s.source}: ok={s.traces_ok} failed={s.traces_failed} events={s.events}")
    return 0


def _cmd_split(a, paths, cfg) -> int:
    df = assign_splits(pl.read_parquet(paths.traces_file), a.experiment, cfg)
    save_splits(paths, a.experiment, df)
    counts = df.group_by("dataset", "split", "role").agg(n=pl.len()).sort(
        "dataset", "split", "role")
    for r in counts.iter_rows(named=True):
        print(f"{r['dataset']} {r['split']} {r['role']}: {r['n']}")
    return 0


def _cmd_window(a, paths, cfg) -> int:
    if splits_stale(paths, a.experiment):
        print(f"error: split {a.experiment} was not derived from the current "
              f"traces.parquet (re-ingested?); rerun `hids split --experiment {a.experiment}`",
              file=sys.stderr)
        return 1
    splits = load_splits(paths, a.experiment)
    sizes = _csv(a.window_sizes, int) or cfg.window_sizes
    datasets = sorted(splits["dataset"].unique().to_list())
    ids_of = {d: sorted(splits.filter(pl.col("dataset") == d)["trace_id"].unique().to_list())
              for d in datasets}
    store_hashes: dict[str, str] = {}
    stores: dict[str, SequenceStore] = {}
    parts: dict[int, list[pl.DataFrame]] = {w: [] for w in sizes}
    for dataset in datasets:
        twin = next((d for d in datasets
                     if d < dataset and ids_of[d] == ids_of[dataset]), None)
        d_dir = store_dir(paths, a.experiment, dataset)
        if twin is not None:  # identical trace-id set: one physical store, links for the rest
            link_store(store_dir(paths, a.experiment, twin), d_dir)
            store_hashes[dataset] = store_hashes[twin]
            stores[dataset] = stores[twin]
        else:
            store_hashes[dataset] = write_store(
                paths, ids_of[dataset], d_dir,
                alias=load_alias_map() if a.experiment == "E4" else None)
            stores[dataset] = load_store(d_dir)
        for w in sizes:
            # restrict to this dataset's rows: experiments like L3 share traces across
            # datasets, so a trace's split/role/dataset differ per dataset
            parts[w].append(make_windows(
                stores[dataset], splits.filter(pl.col("dataset") == dataset), w, cfg))
    for w in sizes:
        df = pl.concat(parts[w])
        if a.experiment == "E3C":  # control-pool stand-ins become the attack class
            df = relabel_control(df)
        df, caps = cap_windows(df, cfg.max_windows_per_session, cfg.seed)
        save_windows(paths, a.experiment, w, df, store_hashes)
        caps.write_parquet(caps_file(paths, a.experiment, w))
        print(f"w={w}: {df.height} windows")
    return 0


def _timestamps_ok(paths: Paths, splits: pl.DataFrame) -> bool:
    """F5 needs usable timestamps for every source present in the experiment's traces."""
    traces = pl.read_parquet(paths.traces_file, columns=["trace_id", "source"])
    srcs = (traces.filter(pl.col("trace_id").is_in(splits["trace_id"]))
            ["source"].unique().to_list())
    if not srcs:
        return True
    sources = pl.read_parquet(paths.sources_file)
    return bool(sources.filter(pl.col("source").is_in(srcs))["timestamp_available"].all())


def _selected_models(a, paths: Paths, cfg: Config) -> list[str] | None:
    """Models for bench plan/run: explicit --models, else for E4 the per-modality top-k
    by median rank over E1 and E2, else every registered model (None)."""
    explicit = _csv(a.models)
    if explicit:
        return explicit
    if a.experiment == "E4":
        k = a.top_k if a.top_k is not None else cfg.top_k_models
        top = top_k_models(compact_results(paths), ["E1", "E2"], k)
        return sorted(set(top["tabular"]) | set(top["sequence"]))
    return None


def _bench_args(a, paths, cfg, splits, timestamps_ok=True):
    datasets = sorted(splits["dataset"].unique().to_list())
    if a.experiment == "L3":
        # one run per held-out session x selected model at the model's best E3 config
        k = a.top_k if a.top_k is not None else cfg.top_k_models
        runs = l3_runs(compact_results(paths), datasets, k, cfg.seed, REGISTRY)
        explicit = _csv(a.models)
        if explicit:
            unknown = [m for m in explicit if m not in REGISTRY]
            if unknown:
                raise SystemExit(f"unknown model(s): {unknown}")
            wanted = set(explicit)
            runs = [r for r in runs if r.model in wanted]
        models = sorted({r.model for r in runs})
        return runs, sorted({r.window_size for r in runs}), models
    models = _selected_models(a, paths, cfg)
    if models is None:
        models = list(REGISTRY)
    unknown = [m for m in models if m not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown model(s): {unknown}")
    sizes = _csv(a.window_sizes, int) or _saved_sizes(paths, a.experiment) or cfg.window_sizes
    fsets = _csv(a.feature_sets) or DEFAULT_FEATURE_SETS[a.experiment]
    reg = {m: REGISTRY[m] for m in models}
    return (plan_runs(a.experiment, datasets, reg, fsets, sizes, cfg.seed,
                      timestamps_ok=timestamps_ok), sizes, models)


def _fingerprints(paths: Paths, experiment: str, sizes: list[int]) -> dict[int, str]:
    return {w: data_fingerprint([
        splits_file(paths, experiment), splits_lineage_file(paths, experiment),
        windows_file(paths, experiment, w),
        windows_lineage_file(paths, experiment, w)]) for w in sizes}


def _print_plan(runs: list, verbose: bool) -> None:
    print(f"{len(runs)} runs")
    counts = Counter((REGISTRY[r.model].cost, REGISTRY[r.model].device) for r in runs)
    for cost in ("fast", "medium", "slow"):
        for device in ("cpu", "gpu"):
            if counts[cost, device]:
                print(f"{cost} {device}: {counts[cost, device]}")
    if verbose:
        for s in runs:
            print(f"{s.model} {s.feature_set} w={s.window_size} {s.dataset}")


def _bench_status(a, paths: Paths) -> int:
    rows = compact_results(paths).filter(pl.col("experiment") == a.experiment)
    plan_file = paths.results / "plan" / f"{a.experiment}.parquet"
    remaining = None
    if plan_file.exists():
        planned = pl.read_parquet(plan_file)["run_id"].to_list()
        rows = rows.filter(pl.col("run_id").is_in(planned))
        remaining = len(planned) - rows.height
    for r in rows.group_by("status").agg(n=pl.len()).sort("status").iter_rows():
        print(f"{r[0]}: {r[1]}")
    if remaining is not None:
        print(f"remaining: {remaining}")
    return 0


def _cmd_bench(a, paths, cfg) -> int:
    if a.action == "status":
        return _bench_status(a, paths)
    if a.top_k is not None and a.experiment not in ("E4", "L3"):
        print("error: --top-k applies to experiments E4 and L3 only", file=sys.stderr)
        return 1
    repo = Path(hids.__file__).resolve().parents[1]
    version, dirty = code_version(repo)
    if a.action == "run" and dirty and not a.allow_dirty:
        print("working tree is dirty; commit or pass --allow-dirty", file=sys.stderr)
        return 2
    splits = load_splits(paths, a.experiment)
    runs, sizes, models = _bench_args(a, paths, cfg, splits, _timestamps_ok(paths, splits))
    if not models:
        if a.experiment == "L3":
            print("error: no ok E3 runs to pick L3 models from; run E3 first",
                  file=sys.stderr)
        else:
            print("error: no ok E1/E2 runs to pick E4 models from; run E1 and E2 first",
                  file=sys.stderr)
        return 1
    stale = [w for w in sizes if stale_windows(paths, a.experiment, w)]
    if stale:
        print(f"error: window file(s) for w={stale} are missing lineage or were not derived "
              f"from the current traces and split; rerun `hids split --experiment "
              f"{a.experiment}` / `hids window --experiment {a.experiment}`", file=sys.stderr)
        return 1
    fingerprint = _fingerprints(paths, a.experiment, sizes)
    save_plan(paths, a.experiment, runs, REGISTRY, version, fingerprint)
    if a.action == "plan":
        if a.experiment in ("E4", "L3") and not _csv(a.models):
            print("models: " + ", ".join(models))
        _print_plan(runs, a.verbose)
        return 0
    if a.only_fast:
        runs = [r for r in runs if REGISTRY[r.model].cost == "fast"]
    job = JobContext(root=str(paths.root), experiment=a.experiment, code_version=version,
                     is_dirty=dirty, fingerprint=fingerprint)
    try:
        summary = run_parallel(runs, job, cfg,
                               workers=a.workers if a.workers is not None else cfg.cpu_workers,
                               slow_workers=cfg.slow_workers, retry_failed=a.retry_failed)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    compact_results(paths)
    print(f"executed={summary.executed} skipped_existing={summary.skipped_existing} "
          f"failed={summary.failed}")
    return 0


def _cmd_leak(a, paths, cfg) -> int:
    if a.action == "l2":
        table = l2_table(compact_results(paths), cfg)
        atomic_write_parquet(table, paths.results / L2_FILE)
        compact_results(paths)  # re-compact so host_leak_score/leak_flag reach runs.parquet
        print(f"{int(table['leak_flag'].sum())}/{table.height}")
        return 0
    if a.action == "l1":
        sizes = _saved_sizes(paths, "E3") or cfg.window_sizes
        table = l1_table(paths, cfg, sizes)
        atomic_write_parquet(table, paths.results / L1_FILE)
        print(table.filter(pl.col("fold").is_null()))
        return 0
    if a.action == "l3":
        table, summary = l3_table(paths)
        atomic_write_parquet(table, paths.results / L3_FILE)
        atomic_write_parquet(summary, paths.results / L3_SUMMARY_FILE)
        print(summary)
        return 0
    if a.action == "l4":
        l1_file = paths.results / L1_FILE
        l1 = pl.read_parquet(l1_file) if l1_file.exists() else None
        table = l4_table(compact_results(paths), l1)
        atomic_write_parquet(table, paths.results / L4_FILE)
        print(table)
        return 0
    raise ValueError(f"unknown leak check {a.action!r}")


def _cmd_report(a, paths, cfg) -> int:
    runs = compact_results(paths)
    for f in write_leaderboards(runs, paths.reports / "leaderboards"):
        print(f)
    print(write_rank_matrix(runs, paths.reports / "rank_matrix.csv"))
    print(write_report(paths, runs))
    return 0


def _cmd_gui(a, paths, cfg) -> int:
    import webbrowser

    from hids.gui.server import make_server

    try:
        server = make_server(paths, "127.0.0.1", a.port)
    except OSError as e:
        print(f"error: cannot listen on 127.0.0.1:{a.port} ({e.strerror}); "
              "pick another port with --port", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"miniHids results dashboard: {url}  (read-only, this machine only; Ctrl-C stops it)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_collect_validate(a, paths, cfg) -> int:
    return validate_main([str(paths.raw / "local" / a.session)])


def record_argv(cfg: Config, root: Path, session: str, activities: str) -> list[str]:
    return ["sudo", str(root / "collect" / "record.sh"), session,
            "--activities", activities,
            "--minutes", str(cfg.session_minutes),
            "--file-mb", str(cfg.capture_file_mb),
            "--snaplen", str(cfg.sysdig_snaplen),
            "--image", cfg.sysdig_image,
            "--profile", cfg.profile]


def _repo_root() -> Path:
    """The source checkout holding collect/ (the recorder writes under its data/)."""
    return Path(hids.__file__).resolve().parents[1]


def _cmd_collect_probe(a, paths, cfg) -> int:
    return subprocess.run(
        ["sudo", str(_repo_root() / "collect" / "probe_test.sh"), cfg.sysdig_image]
    ).returncode


def _cmd_collect_record(a, paths, cfg) -> int:
    return subprocess.run(record_argv(cfg, _repo_root(), a.session, a.activities)).returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hids")
    p.add_argument("--root", type=Path, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data").add_subparsers(dest="action", required=True)
    d.add_parser("verify").set_defaults(fn=_cmd_data_verify)
    i = sub.add_parser("ingest")
    i.add_argument("source", choices=["adfa", "lidds", "local"])
    i.set_defaults(fn=_cmd_ingest)
    s = sub.add_parser("split")
    s.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    s.set_defaults(fn=_cmd_split)
    w = sub.add_parser("window")
    w.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    w.add_argument("--window-sizes")
    w.set_defaults(fn=_cmd_window)
    b = sub.add_parser("bench")
    b.add_argument("action", choices=["plan", "run", "status"])
    b.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    b.add_argument("--models")
    b.add_argument("--feature-sets")
    b.add_argument("--window-sizes")
    b.add_argument("--top-k", type=int)
    b.add_argument("--workers", type=int)
    b.add_argument("--retry-failed", action="store_true")
    b.add_argument("--only-fast", action="store_true")
    b.add_argument("--verbose", action="store_true")
    b.add_argument("--allow-dirty", action="store_true")
    b.set_defaults(fn=_cmd_bench)
    c = sub.add_parser("collect")
    csub = c.add_subparsers(dest="action", required=True)
    cp = csub.add_parser("probe")
    cp.set_defaults(fn=_cmd_collect_probe)
    cr = csub.add_parser("record")
    cr.add_argument("session", help="session name under data/raw/local/, e.g. session_001")
    cr.add_argument("--activities", required=True)
    cr.set_defaults(fn=_cmd_collect_record)
    cv = csub.add_parser("validate")
    cv.add_argument("session", help="session name under data/raw/local/, e.g. session_001")
    cv.set_defaults(fn=_cmd_collect_validate)
    lk = sub.add_parser("leak")
    lk.add_argument("action", choices=["l1", "l2", "l3", "l4"])
    lk.set_defaults(fn=_cmd_leak)
    sub.add_parser("report").set_defaults(fn=_cmd_report)
    g = sub.add_parser("gui", help="open the read-only results dashboard in a browser")
    g.add_argument("--port", type=int, default=8731)
    g.add_argument("--no-browser", action="store_true", help="only print the URL")
    g.set_defaults(fn=_cmd_gui)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    paths = Paths(a.root if a.root is not None else Path.cwd())
    try:
        return a.fn(a, paths, load_config())
    except SystemExit:
        raise
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
