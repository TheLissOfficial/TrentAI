"""Shared fixtures for the generated API tests."""

from typing import Any

import pytest
from api.routers.api.internal.health import draining
from env.telemetry import env as telemetry_env
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mistralai_capabilities.fastapi.hooks import FastAPIHooks
from opentelemetry.metrics import set_meter_provider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

telemetry_env.telemetry_enabled = False

_shared_metric_reader = InMemoryMetricReader()
_metrics_provider: MeterProvider | None = None


class MetricReader:
    """A view over the one process-wide reader: `total` counts only this test's records."""

    def __init__(self, reader: InMemoryMetricReader) -> None:
        self.reader = reader
        self.baseline: dict[str, int] = {}

    def _counts(self) -> dict[str, int]:
        data = self.reader.get_metrics_data()
        counts: dict[str, int] = {}
        if data is None:
            return counts
        for resource_metric in data.resource_metrics:
            for scope_metric in resource_metric.scope_metrics:
                for metric in scope_metric.metrics:
                    for point in metric.data.data_points:
                        count = getattr(point, "count", 1)
                        counts[metric.name] = counts.get(metric.name, 0) + count
        return counts

    def _snapshot(self) -> None:
        self.baseline = self._counts()

    def total(self, name: str, attributes: dict[str, Any] | None = None) -> int:
        data = self.reader.get_metrics_data()
        if data is None:
            return 0
        count = 0
        for resource_metric in data.resource_metrics:
            for scope_metric in resource_metric.scope_metrics:
                for metric in scope_metric.metrics:
                    if metric.name != name:
                        continue
                    for point in metric.data.data_points:
                        if attributes is None or all(
                            point.attributes.get(key) == value for key, value in attributes.items()
                        ):
                            count += getattr(point, "count", 1)
        return count - self.baseline.get(name, 0)


@pytest.fixture
def metric_reader() -> MetricReader:
    global _metrics_provider
    if _metrics_provider is None:
        # The one provider per process: OpenTelemetry ignores later `set_meter_provider` calls, and
        # every meter created before it (a proxy meter) binds to it lazily.
        _metrics_provider = MeterProvider(metric_readers=[_shared_metric_reader])
        set_meter_provider(_metrics_provider)
    reader = MetricReader(_shared_metric_reader)
    reader._snapshot()
    yield reader


def build_app(
    *,
    hooks: FastAPIHooks | None = None,
    routers: str = "api.routers",
    prefix: str = "",
) -> FastAPI:
    # Importing api.main constructs its module-level app, so do it only after telemetry is disabled.
    from api.main import create_app

    app = create_app(hooks=hooks if hooks is not None else FastAPIHooks.empty())
    if routers != "api.routers" or prefix:
        from mistralai_capabilities.fastapi.routing import create_api_router

        app.router.routes.clear()
        app.include_router(create_api_router(routers, prefix=prefix))
    app.dependency_overrides[draining] = lambda: False
    return app


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app())
