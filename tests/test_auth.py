"""Who may read data, change settings and send readings (review item 1, 2)."""
from conftest import ADMIN, KEY, gpu_batch


def test_reads_need_a_credential(client):
    assert client.get("/v1/snapshot").status_code == 401
    assert client.get("/v1/snapshot", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/snapshot", headers=ADMIN).status_code == 200
    assert client.get("/v1/snapshot", headers=KEY).status_code == 200


def test_health_is_open_and_says_which_sign_in(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["auth"] == "admin-token"


def test_settings_need_the_admin_token_not_a_collector_key(client):
    body = {"settings": {}}
    assert client.put("/v1/settings", json=body).status_code == 401
    assert client.put("/v1/settings", json=body, headers=KEY).status_code == 401
    assert client.put("/v1/settings", json=body, headers=ADMIN).status_code == 200


def test_settings_are_rate_limited(client, api):
    codes = [client.put("/v1/settings", json={"settings": {}}, headers=ADMIN).status_code
             for _ in range(api.SETTINGS_PER_MINUTE + 1)]
    assert codes[:-1] == [200] * api.SETTINGS_PER_MINUTE
    assert codes[-1] == 429


def test_ingest_needs_a_valid_key(client):
    assert client.post("/v1/ingest", json=gpu_batch("auth-a")).status_code == 401
    assert client.post("/v1/ingest", json=gpu_batch("auth-a"),
                       headers={"X-Aareka-Key": "ak_wrong"}).status_code == 401
    assert client.post("/v1/ingest", json=gpu_batch("auth-a"), headers=KEY).status_code == 200


def test_a_host_bound_key_only_sends_for_its_host(client, api):
    key = {"X-Aareka-Key": api.new_site_key("gpu-node-7")}
    pattern = {"X-Aareka-Key": api.new_site_key("rack9-*")}
    assert client.post("/v1/ingest", json=gpu_batch("gpu-node-7"), headers=key).status_code == 200
    assert client.post("/v1/ingest", json=gpu_batch("gpu-node-8"), headers=key).status_code == 403
    assert client.post("/v1/ingest", json=gpu_batch("rack9-n1"), headers=pattern).status_code == 200
    assert client.post("/v1/ingest", json=gpu_batch("rack8-n1"), headers=pattern).status_code == 403
    api.STORE.revoke_host_keys(api.SITE_ORG, "gpu-node-7")
    assert client.post("/v1/ingest", json=gpu_batch("gpu-node-7"), headers=key).status_code == 401


def test_keys_are_stored_only_as_hashes(api):
    key = api.new_site_key()
    stored = [k for (k,) in api.STORE.conn.execute("SELECT api_key FROM org_keys")]
    assert key not in stored
    assert all(k.startswith("sha256:") for k in stored)
    assert api.org_for_api_key(key) == api.SITE_ORG


def test_org_endpoint_never_returns_a_key(client):
    assert client.get("/v1/org", headers=ADMIN).json()["collector_key"] is None


def test_processor_listens_on_loopback_by_default():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "Processor" / "ingest_api.py").read_text(
        encoding="utf-8")
    assert 'os.environ.get("HOST", "127.0.0.1")' in src
