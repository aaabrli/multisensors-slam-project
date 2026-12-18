"""E4、E5 的公共输出位置。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
RESULTS = ROOT / "results"
CACHE = ROOT / "_runs"
REPORT = PROJECT / "report" / "figures"
