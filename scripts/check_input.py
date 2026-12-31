"""CLI contract for real CSV/JSON, missing values and malformed input."""

import csv
import json
import subprocess
from pathlib import Path

with Path("data/us_nk_dsge.csv").open() as f:
    rows = list(csv.DictReader(f))
path = Path("target/panel.json")


def history(source=path, mode="pkf", success=True):
    proc = subprocess.run(
        ["target/release/occbin", "history", "--input", source, "--mode", mode],
        text=True,
        capture_output=True,
        check=False,
    )
    if success:
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)
    assert (
        proc.returncode == 1 and "error" in proc.stderr and "panic" not in proc.stderr
    )


for row in rows:
    for key in ("x", "pi", "FEDFUNDS"):
        row[key] = float(row[key])
path.write_text(json.dumps(rows))
assert history() == history("data/us_nk_dsge.csv")
rows[0].update(x=None, pi="NA", FEDFUNDS=".")
rows[1]["pi"] = "NaN"
path.write_text(json.dumps(rows))
out = history()["rows"]
assert out[0]["rank"] == 0 and out[0]["loglik"] == 0 and out[1]["rank"] == 2
history(mode="inversion", success=False)
for invalid in [[], rows[1:3] + rows[4:], rows[:1] * 2, [dict(rows[0], x="inf")], [{}]]:
    path.write_text(json.dumps(invalid))
    history(success=False)

for command in ["filter", "decomp"]:
    res = subprocess.check_output(
        ["target/release/occbin", command, "--input", "data/us_nk_dsge.csv"], text=True
    )
    assert json.loads(res) == history("data/us_nk_dsge.csv")
for args in [
    ["sim", "--periods", "-3"],
    ["irf", "--shock", "6"],
    ["filter", "--input"],
    ["filter", "--mode", "misspelled"],
]:
    proc = subprocess.run(
        ["target/release/occbin", *args], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 1 and "panic" not in proc.stderr
