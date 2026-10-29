from datetime import UTC

from evidence_reflective_rag.ids import new_id, utc_now


def test_new_id_has_requested_prefix_and_is_unique():
    identifiers = {new_id("kb_") for _ in range(100)}
    assert len(identifiers) == 100
    assert all(value.startswith("kb_") for value in identifiers)


def test_utc_now_returns_timezone_aware_utc_datetime():
    value = utc_now()
    assert value.tzinfo == UTC
    assert value.isoformat().endswith("+00:00")
