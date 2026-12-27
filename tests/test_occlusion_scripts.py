"""Keep study tools usable when the optional MaViS wheel is absent."""

import runpy
import sys
from pathlib import Path

import pytest


def test_offline_tools_without_mavis(monkeypatch, capsys, tmp_path):
    pytest.importorskip("mujoco")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.setitem(sys.modules, "handtrack", None)
    benchmark = scripts / "benchmark_myohand_occlusions.py"
    for script in (benchmark, scripts / "score_myohand_occlusions.py"):
        monkeypatch.setattr(sys, "argv", [str(script), "--help"])
        with pytest.raises(SystemExit) as result:
            runpy.run_path(str(script), run_name="__main__")
        assert result.value.code == 0
        assert "usage:" in capsys.readouterr().out

    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [str(benchmark), "manifest", "baseline", str(output)])
    with pytest.raises(SystemExit, match="MaViS study wheel"):
        runpy.run_path(str(benchmark), run_name="__main__")
    assert not output.exists()
