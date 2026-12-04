"""Whole-server readings from the BMC (review item 5), and the collector's
warning about sending over plain http (item 2)."""
import aareka_sender
import imp_server_power_source as sps


def fake_bmc(docs):
    calls = []

    def get(path):
        calls.append(path)
        if path not in docs:
            raise OSError("404 " + path)
        return docs[path]
    return get, calls


def test_redfish_reads_the_first_chassis_with_power():
    get, calls = fake_bmc({
        "/redfish/v1/Chassis": {"Members": [{"@odata.id": "/redfish/v1/Chassis/Enclosure"},
                                            {"@odata.id": "/redfish/v1/Chassis/1"}]},
        "/redfish/v1/Chassis/Enclosure": {},
        "/redfish/v1/Chassis/1": {"Power": {"@odata.id": "/redfish/v1/Chassis/1/Power"}},
        "/redfish/v1/Chassis/1/Power": {"PowerControl": [{"PowerConsumedWatts": 612}]},
    })
    [r] = sps.RedfishRung("bmc.example", "reader", "pw", get=get).read()
    assert (r.scope, r.watts, r.method, r.tier) == ("node", 612.0, sps.Method.MEASURED, "redfish")


def test_redfish_environment_metrics_and_a_chosen_chassis():
    get, _ = fake_bmc({
        "/redfish/v1/Chassis/2": {"EnvironmentMetrics": {
            "@odata.id": "/redfish/v1/Chassis/2/EnvironmentMetrics"}},
        "/redfish/v1/Chassis/2/EnvironmentMetrics": {"PowerWatts": {"Reading": 433.5}},
    })
    [r] = sps.RedfishRung("bmc.example", "u", "p", chassis="2", get=get).read()
    assert r.watts == 433.5


def test_redfish_zero_watts_is_not_available():
    get, _ = fake_bmc({
        "/redfish/v1/Chassis/3": {"Power": {"@odata.id": "/redfish/v1/Chassis/3/Power"}},
        "/redfish/v1/Chassis/3/Power": {"PowerControl": [{"PowerConsumedWatts": 0}]},
    })
    assert sps.RedfishRung("bmc.example", "u", "p", chassis="3", get=get).read() == []


def test_a_whole_server_reading_is_the_total():
    sp = sps.ServerPower(
        [sps.PowerReading("gpu0", "gpu(detail)", 300, sps.Method.MEASURED, 5, "nvml"),
         sps.PowerReading("node", "node", 650, sps.Method.MEASURED, 3, "redfish")],
        "nvml", "none", "", "redfish")
    assert sp.total_w == 650 and sp.has_node_total and not sp.low_confidence


class FakeRun:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw.get("env")))

        class Out:
            stdout = "    Instantaneous power reading:                   540 Watts\n"
        return Out()


def test_ipmi_password_is_passed_in_the_environment_not_the_command():
    run = FakeRun()
    [r] = sps.IpmiRung("10.0.0.9", "reader", "s3cret", run=run).read()
    cmd, env = run.calls[0]
    assert r.watts == 540.0
    assert "s3cret" not in " ".join(cmd) and "-E" in cmd
    assert env["IPMI_PASSWORD"] == "s3cret"


def test_ipmi_local_needs_no_credentials():
    run = FakeRun()
    sps.IpmiRung("local", run=run).read()
    assert run.calls[0][0] == ["ipmitool", "dcmi", "power", "reading"]


def test_plain_http_to_another_machine_warns():
    assert aareka_sender.cleartext_warning("http://10.0.0.5:8080")
    assert aareka_sender.cleartext_warning("http://aareka.example.internal")
    for url in ("http://localhost:8080", "http://127.0.0.1:8080", "http://[::1]:8080",
                "https://aareka.example.internal"):
        assert aareka_sender.cleartext_warning(url) is None
