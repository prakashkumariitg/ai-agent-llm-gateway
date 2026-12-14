"""One tracing SDK for the whole test session (OpenTelemetry allows setting the global provider once), exporting
to memory so tests can inspect spans. Without it the OTel API is a no-op and nothing would be recorded."""

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_gateway.telemetry import setup_tracing

EXPORTER = InMemorySpanExporter()
setup_tracing("agent-gateway-test", exporter=EXPORTER)


@pytest.fixture
def spans():
    EXPORTER.clear()
    yield EXPORTER
    EXPORTER.clear()
