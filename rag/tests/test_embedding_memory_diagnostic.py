from __future__ import annotations

from scripts.measure_embedding_memory import _cgroup_readings


def test_cgroup_v2_reports_current_cumulative_peak_and_limit_as_mib(tmp_path):
    (tmp_path / "memory.current").write_text(str(512 * 1024 * 1024))
    (tmp_path / "memory.peak").write_text(str(768 * 1024 * 1024))
    (tmp_path / "memory.max").write_text(str(1024 * 1024 * 1024))

    readings = _cgroup_readings([tmp_path])

    assert readings == {
        "current_mib": 512.0,
        "cumulative_peak_mib": 768.0,
        "limit_mib": 1024.0,
        "peak_scope": "cumulative_since_cgroup_creation_or_reset",
    }


def test_cgroup_v1_unlimited_sentinel_is_not_reported_as_a_limit(tmp_path):
    (tmp_path / "memory.usage_in_bytes").write_text(str(256 * 1024 * 1024))
    (tmp_path / "memory.max_usage_in_bytes").write_text(str(512 * 1024 * 1024))
    (tmp_path / "memory.limit_in_bytes").write_text(str(2**63 - 4096))

    readings = _cgroup_readings([tmp_path])

    assert readings["current_mib"] == 256.0
    assert readings["cumulative_peak_mib"] == 512.0
    assert readings["limit_mib"] is None
    assert readings["peak_scope"] == "cumulative_since_cgroup_creation_or_reset"
