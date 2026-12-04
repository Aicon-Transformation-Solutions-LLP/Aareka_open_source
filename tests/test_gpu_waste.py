"""GPU states (review item 7), and the guard against readings from the future."""
import json
import time

import gpu_waste as waste
from conftest import KEY, gpu_batch

TH = waste.resolve_thresholds(None)


def test_classify_states():
    assert waste.classify(None, 100, True, False, 50, TH)[0] == waste.UNKNOWN
    assert waste.classify(80, 300, True, True, 50, TH)[0] == waste.WORKING
    assert waste.classify(1, 300, True, True, 50, TH)[0] == waste.LOADED_WAITING
    assert waste.classify(1, 51, True, False, 50, TH)[0] == waste.EMPTY
    # in use, but drawing no more than idle power: light use
    assert waste.classify(80, 52, True, True, 50, TH)[0] == waste.LIGHT_USE
    # without a learned idle level the power test is off, and it says why
    state, note = waste.classify(80, 300, True, True, None, TH)
    assert state == waste.WORKING and "learning" in note


def test_unknown_is_never_waste():
    assert waste.UNKNOWN not in TH["waste_states"]
    assert waste.UNKNOWN not in waste.WASTE_STATE_CHOICES


def test_tracker_ignores_a_reading_older_than_the_last():
    t = waste.GpuTracker()
    base = dict(watts=100.0, method="measured", util_pct=80, mem_used_mb=1,
                mem_total_mb=8, gpu_model=None, mode="passthrough", owners={})
    assert t.step(dict(base, ts=1000.0), TH) is not None
    assert t.step(dict(base, ts=1060.0), TH) is not None
    assert t.step(dict(base, ts=1030.0), TH) is None


def test_states_through_the_api(client):
    r = client.post("/v1/ingest", json=gpu_batch("waste-a", util=90), headers=KEY).json()
    assert r["gpu_states"][0]["state"] == waste.WORKING
    r = client.post("/v1/ingest", json=gpu_batch("waste-b", util=0, owner="trainer"),
                    headers=KEY).json()
    assert r["gpu_states"][0]["state"] == waste.LOADED_WAITING
    r = client.post("/v1/ingest", json=gpu_batch("waste-c", util=0), headers=KEY).json()
    assert r["gpu_states"][0]["state"] == waste.EMPTY
    r = client.post("/v1/ingest", json={"host": "waste-d", "gpus": [{"gpu_id": "gpu0", "watts": 90}]},
                    headers=KEY).json()
    assert r["gpu_states"][0]["state"] == waste.UNKNOWN


def _reading(ts):
    return dict(gpu_id="gpu0", ts=ts, watts=100.0, method="measured", mode="passthrough",
                util_pct=50, mem_used_mb=1000, mem_total_mb=8000, gpu_model=None, owners={})


def test_a_stored_future_reading_is_repaired_on_start(api):
    """An older version stored a reading stamped 2099; it froze the GPU's state.
    On start the processor rebuilds that state without it."""
    th = api.waste.resolve_thresholds(api.STORE.get_settings(api.SITE_ORG))
    host = "waste-future"
    for ts in (time.time() - 120, 4070908800.0):
        r = _reading(ts)
        api.STORE.insert_gpu_readings(api.SITE_ORG, host, None, "0.7.2", [r])
        api.STORE.apply_gpu_reading(api.SITE_ORG, host, r, th)
    assert api.STORE.apply_gpu_reading(api.SITE_ORG, host, _reading(time.time()), th) is None

    api._repair_future_states()

    state = api.STORE.conn.execute(
        "SELECT state FROM gpu_waste_state WHERE org_id=? AND host=?",
        (api.SITE_ORG, host)).fetchone()[0]
    assert json.loads(state)["prev"]["ts"] < time.time()
    assert api.STORE.apply_gpu_reading(api.SITE_ORG, host, _reading(time.time()), th) is not None
