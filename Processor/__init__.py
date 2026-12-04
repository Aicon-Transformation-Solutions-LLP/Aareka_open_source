"""
Aareka processor.

Receives readings from Aareka collectors (POST /v1/ingest), works out power
attribution, energy per token and GPU waste, keeps them in a local SQLite
file and serves the dashboard. Start it with `python ingest_api.py`.

The two hard rules of this package:
  1. No simulated data is ever presented as real. A value that cannot be
     measured is shown as an estimate (with a range) or left out.
  2. The processor makes no outbound network calls. It only answers requests
     from collectors and browsers, and the dashboard loads nothing from
     outside the processor. The one program it starts is nvidia-smi on its
     own machine (gpu_workloads.py), and only when that code is used.
"""

__version__ = "0.4.0"
