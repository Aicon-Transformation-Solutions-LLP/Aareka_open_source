"""Energy per token: how joules are shared out, and which GPUs an endpoint is
charged for (review items 4 and 7)."""
import os

import pytest

import imp_token_efficiency as tok
import imp_token_meter as meter


def test_joules_follow_tokens_on_shared_gpus():
    rows = tok.allocate_window({
        "window_s": 60,
        "gpu_energy_j": {"gpu0": 100.0, "gpu1": 300.0},
        "endpoints": [
            {"url": "a", "gpu_ids": ["gpu0"], "models": [{"model": "small", "output_tokens": 50}]},
            {"url": "b", "gpu_ids": ["gpu0", "gpu1"],
             "models": [{"model": "big", "output_tokens": 50}]},
        ],
    })
    by_model = {r["model"]: r for r in rows}
    # gpu0 is shared 50/50 by tokens; gpu1 belongs to b alone
    assert by_model["small"]["gpu_energy_j"] == pytest.approx(50.0)
    assert by_model["big"]["gpu_energy_j"] == pytest.approx(350.0)
    assert None not in by_model                      # nothing left unallocated


def test_energy_with_no_tokens_is_reported_as_unallocated():
    rows = tok.allocate_window({
        "window_s": 60, "gpu_energy_j": {"gpu0": 100.0, "gpu1": 40.0},
        "endpoints": [{"url": "a", "gpu_ids": ["gpu0"],
                       "models": [{"model": "m", "output_tokens": 10}]}],
    })
    idle = [r for r in rows if r["model"] is None]
    assert len(idle) == 1 and idle[0]["gpu_energy_j"] == pytest.approx(40.0)


def test_joules_per_token():
    rows = tok.allocate_window({
        "window_s": 60, "gpu_energy_j": {"gpu0": 200.0},
        "endpoints": [{"url": "a", "gpu_ids": ["gpu0"],
                       "models": [{"model": "m", "output_tokens": 400}]}],
    })
    s = tok.summarise(rows)
    assert s["by_model"][0]["j_per_output_token"] == pytest.approx(0.5)


def eps(spec):
    return meter.parse_endpoints(spec)


def test_gpus_set_explicitly_are_used():
    e = eps("http://127.0.0.1:8000/metrics|gpus=1")
    meter.resolve_endpoint_gpus(e, [0, 1])
    assert e[0]["gpus"] == [1]


def test_a_gpu_the_machine_does_not_have_is_refused():
    with pytest.raises(RuntimeError, match="no GPU 5"):
        meter.resolve_endpoint_gpus(eps("http://127.0.0.1:8000/metrics|gpus=5"), [0, 1])


def test_the_only_gpu_is_used_when_gpus_is_not_set():
    e = eps("http://127.0.0.1:8000/metrics")
    meter.resolve_endpoint_gpus(e, [0], finder=lambda url: pytest.fail("not needed"))
    assert e[0]["gpus"] == [0]


def test_several_gpus_use_the_serving_process():
    e = eps("http://127.0.0.1:8000/metrics")
    notes = meter.resolve_endpoint_gpus(e, [0, 1, 2, 3], finder=lambda url: ([2, 3], "process 42"))
    assert e[0]["gpus"] == [2, 3] and "process 42" in notes[0]


def test_several_gpus_and_no_process_found_fails_clearly():
    with pytest.raises(RuntimeError, match=r"gpus=<i,j>"):
        meter.resolve_endpoint_gpus(eps("http://127.0.0.1:8000/metrics"), [0, 1],
                                    finder=lambda url: ([], "nothing listening"))


def test_a_server_on_another_machine_is_refused_without_gpus():
    with pytest.raises(RuntimeError, match="not on this machine"):
        meter.resolve_endpoint_gpus(eps("http://10.1.2.3:8000/metrics"), [0])


def test_child_processes_are_found(tmp_path):
    # a fake /proc: 10 -> 11 -> 12, and 20 unrelated
    for pid, ppid in ((10, 1), (11, 10), (12, 11), (20, 1)):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "stat").write_text("%d (python3) S %d 0 0" % (pid, ppid))
    assert meter._with_descendants({10}, proc=str(tmp_path)) == {10, 11, 12}


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason="needs POSIX symlinks")
def test_the_listening_process_is_found(tmp_path):
    (tmp_path / "net").mkdir()
    header = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
    listen = "   0: 0100007F:1F40 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 55501 1\n"
    other = "   1: 0100007F:1F41 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 55502 1\n"
    (tmp_path / "net" / "tcp").write_text(header + listen + other)
    for pid, inode in ((300, 55501), (301, 55502)):
        fd = tmp_path / str(pid) / "fd"
        fd.mkdir(parents=True)
        os.symlink("socket:[%d]" % inode, fd / "3")
    assert meter._listening_pids(8000, proc=str(tmp_path)) == {300}
