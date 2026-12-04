"""What /v1/ingest refuses (review item 3)."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from conftest import KEY, gpu_batch


def post(client, body):
    return client.post("/v1/ingest", json=body, headers=KEY)


def post_raw(client, text):
    return client.post("/v1/ingest", content=text,
                       headers={**KEY, "content-type": "application/json"})


def test_a_normal_batch_is_accepted(client):
    r = post(client, gpu_batch("val-ok", node_total_w=450.0,
                               workloads=[{"id": "job", "cpu_share": 0.5, "mem_mb": 2048}]))
    assert r.status_code == 200, r.text


def test_a_body_over_the_limit_is_refused_with_413(client, api):
    big = json.dumps(gpu_batch("val-big", readings=[
        {"entity_id": "x" * 1000, "scope": "cpu", "watts": 1, "method": "measured"}] * 9000))
    assert len(big) > api.MAX_BODY_BYTES
    assert post_raw(client, big).status_code == 413


def test_a_body_without_length_is_counted_and_refused(client, api):
    row = b'{"entity_id":"' + b"x" * 1000 + b'","scope":"cpu","watts":1,"method":"measured"},'

    def chunks():
        yield b'{"host":"val-chunked","readings":['
        for _ in range(api.MAX_BODY_BYTES // len(row) + 10):
            yield row
        yield b'{"entity_id":"y","scope":"cpu","watts":1,"method":"measured"}]}'

    r = client.post("/v1/ingest", content=chunks(),
                    headers={**KEY, "content-type": "application/json"})
    assert r.status_code == 413


@pytest.mark.parametrize("change", [
    {"host": "h" * 300},
    {"host": ""},
    {"readings": [{"entity_id": "x" * 2000, "scope": "cpu", "watts": 1, "method": "measured"}]},
    {"gpus": [{"gpu_id": str(i), "watts": 1} for i in range(300)]},
    {"workloads": [{"id": str(i)} for i in range(10001)]},
])
def test_oversized_lists_and_strings_are_refused(client, change):
    batch = gpu_batch("val-size")
    batch.update(change)
    assert post(client, batch).status_code == 422


@pytest.mark.parametrize("extra", [
    '"node_total_w": -5', '"node_total_w": 1e9', '"node_total_w": NaN',
    '"node_total_w": Infinity',
    '"workloads": [{"id": "a", "cpu_share": 1.5}]',
    '"workloads": [{"id": "a", "cpu_share": -0.1}]',
    '"workloads": [{"id": "a", "mem_mb": -1}]',
    '"workloads": [{"id": "a", "mem_mb": 1e12}]',
])
def test_out_of_range_values_are_refused_not_crashed_on(client, extra):
    text = '{"host": "val-range", "gpus": [{"gpu_id": "gpu0", "watts": 100}], %s}' % extra
    r = post_raw(client, text)
    assert r.status_code == 422
    assert "input" not in r.json()["detail"][0]


def test_nan_watts_gets_422_not_500(client):
    r = post_raw(client, '{"host": "val-nan", "gpus": [{"gpu_id": "gpu0", "watts": NaN}]}')
    assert r.status_code == 422


def test_a_long_endpoint_error_is_cut_not_refused(client):
    r = post(client, gpu_batch("val-err", inference={
        "window_s": 10, "endpoints": [{"error": "e" * 5000}]}))
    assert r.status_code == 200


def test_captured_at_in_the_future_is_refused(client):
    now = datetime.now(timezone.utc)
    soon = post(client, gpu_batch("val-time", captured_at=(now + timedelta(minutes=2)).isoformat()))
    later = post(client, gpu_batch("val-time", captured_at=(now + timedelta(hours=1)).isoformat()))
    far = post(client, gpu_batch("val-time", captured_at="2099-01-01T00:00:00+00:00"))
    assert soon.status_code == 200
    assert later.status_code == 422 and "clock" in later.json()["detail"][0]["msg"]
    assert far.status_code == 422


def test_unreadable_captured_at_is_refused_and_missing_means_now(client):
    assert post(client, gpu_batch("val-time2", captured_at="yesterday")).status_code == 422
    assert post(client, gpu_batch("val-time2")).status_code == 200
