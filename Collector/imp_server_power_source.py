#!/usr/bin/env python3
"""
IMP  .  SERVER POWER SOURCE

Reads a server's power from whatever telemetry the site exposes. Three
FALLBACK LADDERS (try most-granular first, stop at the first answer, report
the tier):

  GPU power
    1 dcgm_exporter  Prometheus scrape of dcgm-exporter    per-GPU  MEASURED
    2 dcgm_api       dcgmi / nv-hostengine                 per-GPU  MEASURED
    3 nvml           nvidia-smi / NVML on the node         per-GPU  MEASURED

  CPU power (the non-GPU part of a GPU box, and CPU-only servers)
    1 node_exporter  Prometheus scrape of node-exporter RAPL MEASURED
    2 rapl           /sys/class/powercap on the node (Linux) MEASURED
    3 model          psutil CPU-util estimate                MODELED (last resort,
                     skipped when the whole server is measured)

  Whole server, from its management controller (BMC), when one is configured
    1 redfish        GET /redfish/v1/Chassis/{id}/Power      MEASURED
                     (or .../EnvironmentMetrics), user and password from
                     AAREKA_BMC_USER / AAREKA_BMC_PASSWORD
    2 ipmi           ipmitool dcmi power reading             MEASURED
                     ("local" for this machine's own BMC, or a BMC address
                     with AAREKA_IPMI_USER / AAREKA_IPMI_PASSWORD)

A whole-server reading covers everything in the box, so when there is one it
is the total and the GPU and CPU readings are kept as detail.
read_server_power() runs the ladders and resolves double-counting.

Rack power from a PDU or DCIM system is planned and not implemented: a
--pdu / AAREKA_PDU setting is accepted and ignored with a note.

READ-ONLY throughout: Redfish is read with GET only, IPMI with a reading
command only. Nothing on the server or its BMC is changed.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from enum import Enum
from typing import Optional


# ========================================================== shared types
class Method(str, Enum):
    MEASURED = "measured"
    MODELED = "modeled"


@dataclass
class PowerReading:
    entity_id: str            # gpu0 / cpu-pkg0 / node / rack
    scope: str                # "gpu" | "cpu" | "dram" | "node" | "rack" | "gpu(detail)"
    watts: float
    method: Method
    error_pct: float
    tier: str                 # which rung answered
    limit_watts: Optional[float] = None   # cap, where the source exposes one

    @property
    def coverage(self) -> str:
        """
        What this reading COVERS, for dedup. Keyed on scope, not ladder name:
          gpu_component / cpu_component  -> a SUBSET of the box (summable together)
          node_total                     -> whole box, includes everything
          rack_total                     -> whole RACK, NOT a per-server meter
          detail                         -> informational only, never summed
        """
        s = self.scope
        if s.startswith("gpu(detail"):
            return "detail"
        if s == "gpu":
            return "gpu_component"
        if s in ("cpu", "dram"):
            return "cpu_component"
        if s == "node":
            return "node_total"
        if s == "rack":
            return "rack_total"
        return "detail"


class Rung:
    tier = "base"

    def available(self) -> bool:
        raise NotImplementedError

    def read(self) -> list[PowerReading]:
        raise NotImplementedError


def _num(x: str) -> Optional[float]:
    try:
        return float(x)
    except ValueError:
        return None            # "[N/A]", "[Not Supported]"


def _prom_query(prom_url: str, promql: str, timeout: float = 4.0):
    """Instant Prometheus query. Returns the result list, or None on any
    failure. READ-ONLY HTTP GET (stdlib only)."""
    import json as _json
    import urllib.parse
    import urllib.request
    url = prom_url.rstrip("/") + "/api/v1/query?" + \
        urllib.parse.urlencode({"query": promql})
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            d = _json.load(resp)
    except Exception:
        return None
    if not isinstance(d, dict) or d.get("status") != "success":
        return None
    return d.get("data", {}).get("result", [])


# ========================================================== GPU ladder
class GpuDcgmExporterRung(Rung):
    """Prometheus scrape of dcgm-exporter. Metric DCGM_FI_DEV_POWER_USAGE."""
    tier = "dcgm_exporter"

    def __init__(self, prom_url: Optional[str] = None):
        self.prom_url = prom_url

    def available(self) -> bool:
        return self.prom_url is not None

    def read(self) -> list[PowerReading]:
        res = _prom_query(self.prom_url, "DCGM_FI_DEV_POWER_USAGE")
        if not res:
            return []
        readings = []
        for series in res:
            m = series.get("metric", {})
            gpu = m.get("gpu", m.get("device", m.get("UUID", "?")))
            val = series.get("value", [None, None])[1]
            w = _num(val) if val is not None else None
            if w is not None:
                readings.append(PowerReading(f"gpu{gpu}", "gpu", w,
                                Method.MEASURED, 5.0, self.tier))
        return readings


class GpuDcgmApiRung(Rung):
    """dcgmi directly (DCGM engine present, no Prometheus shim)."""
    tier = "dcgm_api"

    def available(self) -> bool:
        return shutil.which("dcgmi") is not None

    def read(self) -> list[PowerReading]:
        try:
            out = subprocess.run(["dcgmi", "dmon", "-e", "155", "-c", "1"],
                                 capture_output=True, text=True, timeout=5)
        except (subprocess.SubprocessError, OSError):
            return []
        readings = []
        for line in out.stdout.splitlines():
            p = line.split()
            if len(p) >= 3 and p[0].upper() == "GPU":
                w = _num(p[2])
                if w is not None:
                    readings.append(PowerReading(f"gpu{p[1]}", "gpu", w,
                                    Method.MEASURED, 5.0, self.tier))
        return readings


class GpuNvmlRung(Rung):
    """nvidia-smi / NVML on the node. Universal floor for any NVIDIA box.
    Handles boards that hide power.draw by modeling from utilization x cap."""
    tier = "nvml"

    def available(self) -> bool:
        return shutil.which("nvidia-smi") is not None

    def read(self) -> list[PowerReading]:
        try:
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,power.draw,power.limit,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
        except (subprocess.SubprocessError, OSError):
            return []
        if out.returncode != 0:
            return []
        readings = []
        for line in out.stdout.strip().splitlines():
            f = [c.strip() for c in line.split(",")]
            if len(f) < 4:
                continue
            idx, draw, lim, util = f
            w, limit, u = _num(draw), _num(lim), _num(util)
            if w is not None:
                readings.append(PowerReading(f"gpu{idx}", "gpu", w,
                                Method.MEASURED, 5.0, self.tier,
                                limit_watts=limit))
            elif limit is not None and u is not None:      # board hides draw
                readings.append(PowerReading(f"gpu{idx}", "gpu",
                                limit * (u / 100.0), Method.MODELED, 25.0,
                                self.tier, limit_watts=limit))
        return readings


def _try_rung(rung):
    """Run one rung defensively: any exception -> treat as no answer, fall through."""
    try:
        if not rung.available():
            return None
        rs = rung.read()
        return rs if rs else None
    except Exception:
        return None


def read_gpu_power(prom_url=None, bmc=None, pdu=None
                   ) -> tuple[list[PowerReading], str]:
    """Per-GPU power. bmc and pdu are accepted for older callers and unused:
    the BMC is read by read_node_total(), and PDUs are planned."""
    for rung in (GpuDcgmExporterRung(prom_url), GpuDcgmApiRung(), GpuNvmlRung()):
        rs = _try_rung(rung)
        if rs:
            return rs, rung.tier
    return [], "none"


# ========================================================== CPU/node ladder
class CpuNodeExporterRung(Rung):
    """Prometheus scrape of node-exporter RAPL."""
    tier = "node_exporter"

    def __init__(self, prom_url: Optional[str] = None):
        self.prom_url = prom_url

    def available(self) -> bool:
        return self.prom_url is not None

    def read(self) -> list[PowerReading]:
        # RAPL energy is a counter -> rate() gives watts over the last minute.
        res = _prom_query(self.prom_url,
                          "rate(node_rapl_package_joules_total[1m])")
        if not res:
            return []
        readings = []
        for series in res:
            m = series.get("metric", {})
            pkg = m.get("index", m.get("path", m.get("instance", "pkg")))
            scope = "dram" if "dram" in str(m).lower() else "cpu"
            val = series.get("value", [None, None])[1]
            w = _num(val) if val is not None else None
            if w is not None:
                readings.append(PowerReading(f"rapl-{pkg}", scope, w,
                                Method.MEASURED, 5.0, self.tier))
        return readings


class CpuRaplRung(Rung):
    """Read RAPL energy counters directly on a Linux node."""
    tier = "rapl"
    BASE = "/sys/class/powercap"

    def _domains(self):
        out = []
        for p in glob.glob(f"{self.BASE}/intel-rapl:*"):
            try:
                nm = open(os.path.join(p, "name")).read().strip()
            except OSError:
                continue
            out.append((p, "dram" if "dram" in nm else "cpu", nm))
        return out

    def available(self) -> bool:
        if platform.system() != "Linux":
            return False
        return any(os.access(f"{p}/energy_uj", os.R_OK)
                   for p, _, _ in self._domains())

    def read(self, interval: float = 0.4) -> list[PowerReading]:
        doms = self._domains()

        def e(p):
            # returns energy in uJ, or None if unreadable/malformed
            try:
                return int(open(f"{p}/energy_uj").read())
            except (OSError, ValueError):
                return None

        def wrap_max(p):
            try:
                return int(open(f"{p}/max_energy_range_uj").read())
            except (OSError, ValueError):
                return None

        first = {p: e(p) for p, _, _ in doms}
        time.sleep(interval)
        out = []
        for p, scope, nm in doms:
            a, b = first.get(p), e(p)
            if a is None or b is None:
                continue
            delta = b - a
            if delta < 0:
                # counter wrapped or was reset. If we know the range, correct it;
                # otherwise we can't trust this interval -> skip (don't report 0).
                mx = wrap_max(p)
                if mx and mx > 0:
                    delta += mx
                else:
                    continue
            watts = (delta / 1e6) / interval
            out.append(PowerReading(nm, scope, watts, Method.MEASURED, 5.0,
                                    self.tier))
        return out


def _truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


def _positive(v) -> Optional[float]:
    """A usable watts figure, or None. Zero counts as not available: a server
    that is running draws power, and some BMCs report 0 for "not supported"."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if v > 0 and v == v and v != float("inf") else None


class RedfishRung(Rung):
    """Whole-server power from the BMC over Redfish. GET requests only.

    Looks through /redfish/v1/Chassis (or only AAREKA_BMC_CHASSIS) for the
    first chassis that reports power, from its Power resource
    (PowerControl[].PowerConsumedWatts) or its EnvironmentMetrics resource
    (PowerWatts.Reading). TLS is verified; AAREKA_BMC_CA names a CA file for a
    BMC with an internal certificate, and AAREKA_BMC_INSECURE=1 turns the check
    off (the password is then exposed to anyone who can intercept the link).
    On a multi-node chassis the chassis reading covers every node in it."""
    tier = "redfish"

    def __init__(self, bmc: Optional[str] = None, user: Optional[str] = None,
                 password: Optional[str] = None, chassis: Optional[str] = None,
                 get=None):
        self.bmc = (bmc or "").strip() or None
        self.user = user if user is not None else os.environ.get("AAREKA_BMC_USER")
        self.password = (password if password is not None
                         else os.environ.get("AAREKA_BMC_PASSWORD"))
        self.chassis = chassis or os.environ.get("AAREKA_BMC_CHASSIS")
        self._get = get or self._http_get

    def available(self) -> bool:
        return self.bmc is not None

    def _base(self) -> str:
        b = self.bmc.rstrip("/")
        return b if "://" in b else "https://" + b

    def _http_get(self, path: str) -> dict:
        headers = {"Accept": "application/json"}
        if self.user:
            import base64
            cred = base64.b64encode(f"{self.user}:{self.password or ''}".encode()).decode()
            headers["Authorization"] = "Basic " + cred
        if _truthy("AAREKA_BMC_INSECURE"):
            ctx = ssl._create_unverified_context()
        else:
            ctx = ssl.create_default_context(cafile=os.environ.get("AAREKA_BMC_CA") or None)
        req = urllib.request.Request(self._base() + path, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=8, context=ctx) as resp:
            return json.load(resp)

    @staticmethod
    def watts_from(doc: dict) -> Optional[float]:
        """Watts from a Redfish Power or EnvironmentMetrics document."""
        for pc in doc.get("PowerControl") or []:
            w = _positive((pc or {}).get("PowerConsumedWatts"))
            if w is not None:
                return w
        pw = doc.get("PowerWatts")
        return _positive(pw.get("Reading")) if isinstance(pw, dict) else None

    def _chassis_paths(self) -> list[str]:
        if self.chassis:
            return ["/redfish/v1/Chassis/" + self.chassis.strip("/")]
        doc = self._get("/redfish/v1/Chassis")
        return [m["@odata.id"] for m in doc.get("Members") or []
                if isinstance(m, dict) and m.get("@odata.id")]

    def read(self) -> list[PowerReading]:
        for path in self._chassis_paths():
            try:
                chassis = self._get(path)
            except Exception:
                continue
            refs = [(chassis.get(k) or {}).get("@odata.id")
                    for k in ("Power", "EnvironmentMetrics")]
            refs = [r for r in refs if r] or [path.rstrip("/") + "/Power"]
            for ref in refs:
                try:
                    w = self.watts_from(self._get(ref))
                except Exception:
                    w = None
                if w is not None:
                    return [PowerReading("node", "node", w, Method.MEASURED, 3.0, self.tier)]
        return []


class IpmiRung(Rung):
    """Whole-server power with `ipmitool dcmi power reading`. host "local"
    reads this machine's own BMC (needs root, /dev/ipmi0). Any other host is
    read over the network with AAREKA_IPMI_USER, and the password is handed
    over in the IPMI_PASSWORD environment variable (ipmitool -E), so it never
    appears in the process list."""
    tier = "ipmi"

    def __init__(self, host: Optional[str] = None, user: Optional[str] = None,
                 password: Optional[str] = None, run=subprocess.run):
        self.host = (host or "").strip() or None
        self.user = user if user is not None else os.environ.get("AAREKA_IPMI_USER")
        self.password = (password if password is not None
                         else os.environ.get("AAREKA_IPMI_PASSWORD")
                         or os.environ.get("IPMI_PASSWORD"))
        self.run = run

    def _local(self) -> bool:
        return self.host is not None and self.host.lower() in ("local", "localhost")

    def available(self) -> bool:
        if self.host is None or shutil.which("ipmitool") is None:
            return False
        return self._local() or bool(self.user)

    def command(self) -> tuple[list[str], Optional[dict]]:
        if self._local():
            return ["ipmitool", "dcmi", "power", "reading"], None
        env = dict(os.environ, IPMI_PASSWORD=self.password or "")
        return (["ipmitool", "-I", "lanplus", "-H", self.host, "-U", self.user, "-E",
                 "dcmi", "power", "reading"], env)

    def read(self) -> list[PowerReading]:
        cmd, env = self.command()
        try:
            out = self.run(cmd, capture_output=True, text=True, timeout=8, env=env)
        except (subprocess.SubprocessError, OSError):
            return []
        m = re.search(r"Instantaneous power reading:\s*([\d.]+)", out.stdout or "")
        w = _positive(float(m.group(1))) if m else None
        return [PowerReading("node", "node", w, Method.MEASURED, 3.0, self.tier)] if w else []


class CpuModelRung(Rung):
    """Last resort: psutil CPU-util model. MODELED, wide error band."""
    tier = "model"

    # Per-SKU idle + TDP feeds the linear model: idle + (tdp-idle)*util.
    # Defaults are LAPTOP-scale and must NOT be presented as server telemetry -
    # a caller should pass sku_idle_w / sku_tdp_w from inventory for a server.
    def __init__(self, idle_w: float = 8.0, envelope_w: float = 25.0,
                 sku_idle_w: Optional[float] = None, sku_tdp_w: Optional[float] = None):
        if sku_idle_w is not None and sku_tdp_w is not None:
            self.idle_w = sku_idle_w
            self.envelope_w = max(sku_tdp_w - sku_idle_w, 0.0)
            self.from_sku = True
        else:
            self.idle_w, self.envelope_w = idle_w, envelope_w
            self.from_sku = False

    def available(self) -> bool:
        try:
            import psutil  # noqa
            return True
        except ImportError:
            return False

    def read(self) -> list[PowerReading]:
        import psutil
        util = psutil.cpu_percent(interval=0.4) / 100.0
        watts = self.idle_w + self.envelope_w * util
        # wider error band when we're guessing with laptop defaults on a server
        err = 30.0 if self.from_sku else 50.0
        eid = "cpu-model" if self.from_sku else "cpu-model(default!)"
        return [PowerReading(eid, "cpu", watts, Method.MODELED, err, self.tier)]


def read_cpu_node_power(prom_url=None, bmc=None, ipmi=None, pdu=None,
                        allow_model: bool = True) -> tuple[list[PowerReading], str]:
    """CPU power. bmc, ipmi and pdu are accepted for older callers and unused:
    the whole server is read by read_node_total(). allow_model=False skips the
    modeled last resort, for when the whole server is already measured."""
    rungs = [CpuNodeExporterRung(prom_url), CpuRaplRung()]
    if allow_model:
        rungs.append(CpuModelRung())
    for rung in rungs:
        rs = _try_rung(rung)
        if rs:
            return rs, rung.tier
    return [], "none"


def read_node_total(bmc=None, ipmi=None) -> tuple[list[PowerReading], str]:
    """The whole server from its BMC: Redfish first, then IPMI."""
    for rung in (RedfishRung(bmc), IpmiRung(ipmi)):
        rs = _try_rung(rung)
        if rs:
            return rs, rung.tier
    return [], "none"


_PDU_NOTED = False


def _note_pdu(pdu) -> None:
    global _PDU_NOTED
    if pdu and not _PDU_NOTED:
        _PDU_NOTED = True
        print("  note: PDU / DCIM rack power is planned and not implemented yet; "
              "the PDU setting is ignored", file=sys.stderr)


# ========================================================== unified reader
@dataclass
class ServerPower:
    readings: list[PowerReading]
    gpu_tier: str
    cpu_tier: str
    note: str = ""
    node_tier: str = "none"        # redfish | ipmi | none: where the whole-server reading came from

    @property
    def _by_coverage(self):
        buckets = {"gpu_component": [], "cpu_component": [],
                   "node_total": [], "rack_total": [], "detail": []}
        for r in self.readings:
            buckets[r.coverage].append(r)
        return buckets

    @property
    def rack_readings(self):
        """Rack-level PDU readings. NEVER summed into a server total - a rack
        meter covers many servers. Held separately for rack-level allocation."""
        return self._by_coverage["rack_total"]

    @property
    def _summable(self):
        """
        Choose exactly ONE basis for the server total, by coverage:
          1. a node_total (BMC/IPMI) is the whole box -> use it alone,
             components become non-summable detail. If several node_totals
             exist (e.g. Redfish and IPMI both answer for the same box), keep ONE.
          2. else sum the components (gpu_component + cpu_component).
        rack_total and detail are never summed.
        """
        b = self._by_coverage
        if b["node_total"]:
            # one whole-box reading wins; prefer the lowest error_pct
            best = min(b["node_total"], key=lambda r: r.error_pct)
            return [best]
        return b["gpu_component"] + b["cpu_component"]

    @property
    def measured_w(self):
        return sum(r.watts for r in self._summable if r.method == Method.MEASURED)

    @property
    def modeled_w(self):
        return sum(r.watts for r in self._summable if r.method == Method.MODELED)

    @property
    def total_w(self):
        return self.measured_w + self.modeled_w

    @property
    def measured_fraction(self):
        t = self.total_w
        return (self.measured_w / t) if t else 0.0

    # --- unmeasured-tail estimation -------------------------------------
    # When there is NO whole-box (node) meter, component sensors miss the tail:
    # fans, SSD, NIC, VRM, PSU loss. Typical air-cooled overhead is 15-25%
    # beyond CPU+GPU+RAM. We state a RANGE, never a fake fan number.
    # NOTE: a RACK PDU is NOT a whole-server meter and does NOT clear this.
    TAIL_LOW = 0.15          # liquid-cooled / efficient boxes
    TAIL_HIGH = 0.25         # air-cooled / fans ramping under load
    CONFIDENCE_GATE = 0.85

    @property
    def has_node_total(self):
        """True only for a per-SERVER whole-box meter (BMC/IPMI). Rack excluded."""
        return bool(self._by_coverage["node_total"])

    @property
    def has_rack_total(self):
        return bool(self._by_coverage["rack_total"])

    @property
    def est_total_range(self):
        base = self.total_w
        if self.has_node_total or base == 0:
            return (base, base)
        low = base / (1 - self.TAIL_LOW)
        high = base / (1 - self.TAIL_HIGH)
        return (low, high)

    @property
    def low_confidence(self):
        # Tail is unmeasured whenever there is no per-server whole-box meter.
        # Completeness gap, independent of measured-fraction. Rack does NOT clear it.
        return (not self.has_node_total) and self.total_w > 0

    @property
    def modeled_values(self):
        """Separate flag: some captured values are estimates (quality gap)."""
        return self.measured_fraction < self.CONFIDENCE_GATE

    @property
    def warning(self):
        if not self.low_confidence:
            return ""
        lo, hi = self.est_total_range
        add_lo = lo - self.total_w
        add_hi = hi - self.total_w
        return (f"no whole-box (BMC/IPMI) meter - tail is ESTIMATED, not read. "
                f"true total likely {lo:.0f}-{hi:.0f} W "
                f"(+{add_lo:.0f} to +{add_hi:.0f} W unmeasured: fans/SSD/NIC/PSU loss). "
                f"grant BMC/Redfish access to make this exact.")


def read_server_power(prom_url=None, bmc=None, ipmi=None, pdu=None
                      ) -> ServerPower:
    """
    Run both ladders; ServerPower resolves double-counting by COVERAGE class,
    not by ladder name. Rules (in ServerPower._summable):
      * a node_total (BMC/IPMI) is the whole box -> it alone is summed;
        gpu/cpu components are kept as detail.
      * else the components (gpu + cpu) are summed.
      * a rack_total (PDU) is NEVER summed into a server total.
    """
    _note_pdu(pdu)
    node, ntier = read_node_total(bmc, ipmi)
    gpu, gtier = read_gpu_power(prom_url)
    # with the whole server measured, a modeled CPU guess adds nothing
    cpu, ctier = read_cpu_node_power(prom_url, allow_model=not node)

    readings = list(gpu) + list(cpu) + list(node)

    # If a per-server node_total is present, relabel gpu_component readings as
    # detail so the display makes the subset-relationship obvious. (Summation
    # already ignores them via coverage; this is purely for readability.)
    has_node = any(r.coverage == "node_total" for r in readings)
    note = ""
    if has_node:
        relabelled = []
        for r in readings:
            if r.coverage == "gpu_component":
                relabelled.append(PowerReading(r.entity_id, "gpu(detail)", r.watts,
                                               r.method, r.error_pct, r.tier,
                                               r.limit_watts))
            else:
                relabelled.append(r)
        readings = relabelled
        note = "node-total is the truth; component lines shown as detail, not summed"

    return ServerPower(readings, gtier, ctier, note, ntier)


# ========================================================== cli
if __name__ == "__main__":
    import argparse
    import json as _json
    ap = argparse.ArgumentParser()
    ap.add_argument("--prom", help="Prometheus URL (dcgm-exporter / node-exporter)")
    ap.add_argument("--bmc", help="BMC address for Redfish (user and password from "
                                  "AAREKA_BMC_USER / AAREKA_BMC_PASSWORD)")
    ap.add_argument("--ipmi", help='"local", or a BMC address for IPMI (user and password '
                                   "from AAREKA_IPMI_USER / AAREKA_IPMI_PASSWORD)")
    ap.add_argument("--pdu", help="planned, not implemented yet (ignored)")
    ap.add_argument("--json", action="store_true",
                    help="emit one JSON line (consumed by the fleet SSH transport)")
    a = ap.parse_args()

    sp = read_server_power(a.prom, a.bmc, a.ipmi, a.pdu)

    if a.json:
        # single machine-readable line; the fleet reader parses the last line
        print(_json.dumps({
            "measured_w": round(sp.measured_w, 2),
            "modeled_w": round(sp.modeled_w, 2),
            "total_w": round(sp.total_w, 2),
            "measured_fraction": round(sp.measured_fraction, 4),
            "gpu_tier": sp.gpu_tier,
            "cpu_tier": sp.cpu_tier,
            "node_tier": sp.node_tier,
            "has_node_total": sp.has_node_total,
            "low_confidence": sp.low_confidence,
        }))
        raise SystemExit(0)

    print(f"\n  SERVER POWER   gpu tier: {sp.gpu_tier}   cpu tier: {sp.cpu_tier}   "
          f"whole server: {sp.node_tier}\n")
    if not sp.readings:
        print("  no telemetry on any rung.\n")
    else:
        print(f"  {'ENTITY':<20}{'SCOPE':<12}{'WATTS':>8}{'METHOD':>10}{'ERR':>6}{'TIER':>14}")
        print("  " + "-" * 72)
        for r in sorted(sp.readings, key=lambda x: x.watts, reverse=True):
            print(f"  {r.entity_id:<20}{r.scope:<12}{r.watts:>8.1f}"
                  f"{r.method.value:>10}{r.error_pct:>5.0f}%{r.tier:>14}")
        print("  " + "-" * 72)
        print(f"  server total : {sp.total_w:.1f} W  "
              f"(measured {sp.measured_w:.1f} + modeled {sp.modeled_w:.1f})")
        print(f"  confidence   : {sp.measured_fraction*100:.0f}% measured")
        if sp.has_rack_total:
            rack_w = sum(r.watts for r in sp.rack_readings)
            print(f"  rack meter   : {rack_w:.0f} W (rack-level, NOT summed into server)")
        if sp.low_confidence:
            lo, hi = sp.est_total_range
            print(f"  est. true    : {lo:.0f} - {hi:.0f} W  "
                  f"(measured is a FLOOR; tail estimated)")
            print(f"  !! WARNING   : {sp.warning}")
        if sp.note:
            print(f"  note         : {sp.note}")
    print()
