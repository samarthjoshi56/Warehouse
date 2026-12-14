from research_lab.manifest import build_manifest, cpu_description


def test_manifest_records_nonempty_cpu_and_logical_core_count():
    manifest = build_manifest("cpu-test", {"scenario": "B"})

    assert cpu_description()
    assert manifest["cpu"]
    assert "logical_cpu_count" in manifest
    assert "machine" in manifest
    assert manifest["schema_version"] == 2
