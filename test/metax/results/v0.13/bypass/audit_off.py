"""Recheck V13 with both optimizations disabled against V12 on CUDA."""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    if not __debug__:
        raise RuntimeError("Assertions required")
    for fp in ("SINGLE", "DOUBLE"):
        d = json.loads((root / f"cuda-off-{fp.lower()}.json").read_text())
        assert d["variants"] == ["V12", "V13"] and d["passed"] and d["precision"] == fp
        assert d["backend"] == "CUDA" and "5070 Ti" in d["device"]["name"]
        assert d["fft_tune"] == "off" and d["fuse_llg"] == "0"
        assert len(d["rounds"]) == 2
        for i, pair in enumerate(d["rounds"]):
            assert list(pair) == ["V12", "V13"][::1 if i == 0 else -1]
            a, b = pair["V12"], pair["V13"]
            assert b["fft_tuning"] == [] and b["fft_tune_env"] == "off"
            assert b["fuse_llg_env"] == "0" and a["device"] == b["device"] == d["device"]
            assert a["energy_J"] == b["energy_J"]
            assert a["kernel_shape_zyx"] == b["kernel_shape_zyx"]
            assert a["accepted_s"] == b["accepted_s"]
            for run in (a, b):
                assert len(run["ms"]) == 15 and all(len(s) == 5 for s in run["ms"].values())
        for key in ("max_abs_m", "max_abs_field_T", "max_relative_energy"):
            assert d[key] and set(d[key].values()) == {0.0}
        print(fp, "identical recorded outputs with both features disabled")


if __name__ == "__main__":
    main()
