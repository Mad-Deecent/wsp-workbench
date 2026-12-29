"""Cross-package wire contract test for W3C traceparent between wsp_evolve and evoswarm."""
from __future__ import annotations

from evoswarm.telemetry import format_traceparent as es_format
from evoswarm.telemetry import parse_traceparent as es_parse
from wsp_evolve.telemetry import format_traceparent as wsp_format
from wsp_evolve.telemetry import parse_traceparent as wsp_parse


def test_traceparent_round_trip_interop() -> None:
    tid = "0123456789abcdef0123456789abcdef"
    sid = "0123456789abcdef"

    es_header = es_format(tid, sid, "01")
    wsp_ctx = wsp_parse(es_header)
    assert wsp_ctx is not None
    assert wsp_ctx.trace_id == tid
    assert wsp_ctx.span_id == sid
    assert wsp_ctx.flags == "01"

    wsp_header = wsp_format(wsp_ctx.trace_id, wsp_ctx.span_id, wsp_ctx.flags)
    es_tuple = es_parse(wsp_header)
    assert es_tuple == (tid, sid, "01")


def test_invalid_traceparent_rejected_by_both() -> None:
    for bad in ("", None, "not-a-header", "00-" + "0" * 32 + "-" + "1" * 16 + "-01", "ff-" + "1" * 32 + "-" + "2" * 16 + "-01"):
        assert wsp_parse(bad) is None
        assert es_parse(bad) is None
