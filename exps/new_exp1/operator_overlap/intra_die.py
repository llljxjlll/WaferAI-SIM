"""Compatibility entrypoint for the shared resource replay; exp1 defaults preserved."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Mesh-Overlap-Scheduler/python'))
import intra_die_model as _shared
from intra_die_model import Replay, NOC_BPS, DTE_BPS, SRAM_BPS_PER_CORE, FLOPS_PER_SRAM_BYTE, INTRA_DIE_BARRIER_S


def replay(**kwargs):
    # Keep exp1 --noc-gbps and its historical defaults without changing exp2.
    kwargs.setdefault('noc_bps', NOC_BPS)
    kwargs.setdefault('dte_bps', DTE_BPS)
    kwargs.setdefault('sram_bps', SRAM_BPS_PER_CORE)
    kwargs.setdefault('intensity', FLOPS_PER_SRAM_BYTE)
    return _shared.replay(**kwargs)
