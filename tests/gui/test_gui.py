"""Tests for the read-only results dashboard (`hids gui`)."""
import http.client
import json
import os
import threading

import polars as pl
import pytest

from hids.bench.runner import RESULT_SCHEMA
from hids.cli import build_parser
from hids.gui.server import make_server
from hids.gui.state import build_state, read_log
from hids.paths import Paths

RUN_ID = "0123456789abcdef"


def write_runs(root, rows):
    df = pl.DataFrame(rows, schema={**RESULT_SCHEMA}, strict=False)
    (root / "results").mkdir(parents=True, exist_ok=True)
    df.write_parquet(root / "results" / "runs.parquet")


def run_row(**kw):
    row = dict.fromkeys(RESULT_SCHEMA)
    row.update(run_id=RUN_ID, experiment="E2", dataset="adfa", scenario="adfa",
               modality="tabular", paradigm="supervised", model="sk_rf", family="ensemble",
               feature_set="F1", window_size=100, status="ok", pr_auc=0.7,
               pr_auc_ci_low=0.6, pr_auc_ci_high=0.8, tpr_at_fpr=0.4)
    row.update(kw)
    return row


def test_state_empty_root_has_empty_sections(tmp_path):
    s = build_state(Paths(tmp_path))
    assert s["runs"] == [] and s["sessions"] == [] and s["splits"] == [] and s["ingest"] == []
    assert s["leakage"] == {"l1": None, "l2": None, "l3": None, "l4": None}
    assert s["runs_meta"]["updated_at"] is None and s["runs_meta"]["stale"] is False
    json.dumps(s, allow_nan=False)


def test_state_runs_are_json_safe_and_marks_logs(tmp_path):
    write_runs(tmp_path, [run_row(roc_auc=float("nan"), error="x" * 2000),
                          run_row(run_id="fedcba9876543210", status="failed", pr_auc=None)])
    (tmp_path / "results" / "logs").mkdir()
    (tmp_path / "results" / "logs" / f"{RUN_ID}.log").write_text("hello\n")
    s = build_state(Paths(tmp_path))
    by_id = {r["run_id"]: r for r in s["runs"]}
    assert by_id[RUN_ID]["roc_auc"] is None  # NaN must not reach JSON
    assert len(by_id[RUN_ID]["error"]) == 400
    assert by_id[RUN_ID]["has_log"] and not by_id["fedcba9876543210"]["has_log"]
    assert by_id[RUN_ID]["tpr_at_fpr"] == 0.4
    assert "lib_versions" not in by_id[RUN_ID]
    json.dumps(s, allow_nan=False)


def test_state_flags_stale_compacted_table(tmp_path):
    write_runs(tmp_path, [run_row()])
    runs_dir = tmp_path / "results" / "runs"
    runs_dir.mkdir()
    newer = runs_dir / f"{RUN_ID}.parquet"
    newer.write_bytes(b"")
    st = (tmp_path / "results" / "runs.parquet").stat()
    os.utime(newer, (st.st_atime + 10, st.st_mtime + 10))
    assert build_state(Paths(tmp_path))["runs_meta"]["stale"] is True


def test_state_reads_session_manifests(tmp_path):
    local = tmp_path / "data" / "raw" / "local"
    ok = local / "session_001"
    ok.mkdir(parents=True)
    (ok / "capture-000.scap.gz").write_bytes(b"")
    (ok / "manifest.json").write_text(json.dumps({
        "start_time": "2026-10-01T10:00:00+03:00", "end_time": "2026-10-01T10:30:00+03:00",
        "activities": ["coding"], "drops": {"drop_pct": None},
        "validation": {"status": "valid", "warnings": ["drops_unknown"],
                       "excluded_events_found": 0}}))
    (local / "session_002").mkdir()  # recording without a manifest
    rows = {r["session"]: r for r in build_state(Paths(tmp_path))["sessions"]}
    assert rows["session_001"]["status"] == "valid"
    assert rows["session_001"]["duration_min"] == 30 and rows["session_001"]["files"] == 1
    assert rows["session_002"]["status"] == "no_manifest"


@pytest.mark.parametrize("bad", ["../../etc/passwd", "0123", RUN_ID.upper(), f"{RUN_ID}/x"])
def test_read_log_rejects_bad_ids(tmp_path, bad):
    assert read_log(Paths(tmp_path), bad) is None


def test_read_log_returns_tail(tmp_path):
    logs = tmp_path / "results" / "logs"
    logs.mkdir(parents=True)
    (logs / f"{RUN_ID}.log").write_text("\n".join(str(i) for i in range(500)))
    tail = read_log(Paths(tmp_path), RUN_ID).splitlines()
    assert len(tail) == 200 and tail[-1] == "499"


@pytest.fixture
def server(tmp_path):
    write_runs(tmp_path, [run_row()])
    srv = make_server(Paths(tmp_path), "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def get(srv, path, host=None):
    port = srv.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Host": host or f"127.0.0.1:{port}"})
    r = c.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def test_server_serves_page_assets_and_state(server):
    status, headers, body = get(server, "/")
    assert status == 200 and b"miniHids" in body
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert get(server, "/app.js")[0] == 200 and get(server, "/app.css")[0] == 200
    status, _, body = get(server, "/api/state")
    assert status == 200 and json.loads(body)["runs"][0]["model"] == "sk_rf"


def test_server_rejects_foreign_host_header(server):
    # DNS rebinding: a foreign page resolving its name to 127.0.0.1 must not read results
    assert get(server, "/api/state", host=f"evil.example:{server.server_address[1]}")[0] == 403


def test_server_serves_only_known_paths(server):
    assert get(server, "/../pyproject.toml")[0] == 404
    assert get(server, "/static/app.js")[0] == 404
    assert get(server, "/api/log/../../etc/passwd")[0] == 404


def test_cli_gui_defaults():
    a = build_parser().parse_args(["gui"])
    assert a.port == 8731 and a.no_browser is False
