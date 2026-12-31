"""Check or refresh the README's generated tables and benchmark receipt."""

import json
import statistics
import sys
from pathlib import Path

receipt = Path("benchmarks/results.json")
readme = Path("README.md")
fresh = Path("target/results.json")
record = sys.argv[1:] == ["--record"]
data = json.loads((fresh if record else receipt).read_text())
actual = json.loads(fresh.read_text())
assert data["data"] == actual["data"]
assert data["runs"] == 7 and data["horizon"] == 32
work = data["workloads"]
labels = {
    "nk": "NK stress",
    "credit": "Collateral",
    "wage": "Wage floor",
    "stress": "600 histories",
    "inversion": "Inversion",
    "pkf_pks": "PKF + PKS",
}
assert set(work) == set(labels)
refs = ["clang", "python"] + (["R"] if data["host"]["R"] else [])
for key, w in work.items():
    engines = w["engines"]
    rust = engines["rust"]
    assert set(engines) == set(refs + ["rust"])
    assert (
        abs(rust["checksum"] - actual["workloads"][key]["engines"]["rust"]["checksum"])
        <= 1e-10
    )
    if "regime_counts" in w:
        assert w["regime_counts"] == actual["workloads"][key]["regime_counts"]
    for e in engines.values():
        assert len(e["samples_ms"]) == 7
        assert statistics.median(e["samples_ms"]) == e["median_ms"]
        assert e["speedup"] == e["median_ms"] / rust["median_ms"]
        assert abs(e["checksum"] - rust["checksum"]) == e["checksum_error"] <= 1e-10
        assert e["max_abs_error"] <= 1e-10
f = data["findings"]
p = data["policy"]["fit"]
h = data["host"]
lines = [
    f"The federal funds rate averaged 0.25% or less in **{f['at_or_below_025']} of {f['rows']} quarters**. The PKF selected {len(f['pkf_spells'])} realized spells at the exact zero floor. A low observed rate and a binding model constraint are distinct events.",
    "",
    "| Quarter | Supplied gap (%) | Centered inflation (pp) | Funds rate (% annual) | Smoothed gap (%) | Demand contribution (pp) |",
    "|---|---:|---:|---:|---:|---:|",
]
for date, *values in f["quarters"]:
    lines.append("| " + date + " | " + " | ".join(f"{x:.4f}" for x in values) + " |")
lines.extend(
    [
        "",
        f"Contributions can exceed the total when other components offset them. Maximum additive reconstruction error was {f['decomposition_error']:.2e}. The inversion and PKF log likelihoods were {work['inversion']['engines']['rust']['checksum']:.6f} and {work['pkf_pks']['engines']['rust']['checksum']:.6f} under their different priors and measurement assumptions.",
        "",
        f"The descriptive policy regression uses {p['n']} complete quarters and {p['clusters']} calendar years. The dependent variable is the quarterly rate deviation in percentage points. Standard errors below apply to this regression only.",
        "",
        "| Term | OLS | HC3 | CRV3 | HAC (4) | Wild cluster |",
        "|---|---:|---:|---:|---:|---:|",
    ]
)
for i, name in enumerate(p["names"]):
    row = [p["coefficients"][i]] + [
        p["se"][k][i] for k in ["HC3", "CRV3", "HAC", "wild_cluster"]
    ]
    lines.append("| " + name + " | " + " | ".join(f"{x:.5f}" for x in row) + " |")
lines.extend(
    [
        "",
        f"### Seven-run medians on {h['hardware']}",
        "",
        f"{h['os']}, {h['rustc'].split(' (')[0]}, {h['clang'].split(' (')[0]}, Python {h['python']}, NumPy {h['numpy']}, SciPy {h['scipy']}"
        + (f", {h['R']}" if h["R"] else "")
        + ".",
        "",
        "| Workload | Binding quarters | Rust ms | "
        + " | ".join(f"{name} ms (speedup)" for name in refs)
        + " |",
        "|---|---:|---:|" + "---:|" * len(refs),
    ]
)
for key, label in labels.items():
    w = work[key]
    e = w["engines"]
    cells = [f"{e[k]['median_ms']:.4f} ({e[k]['speedup']:.2f}×)" for k in refs]
    lines.append(
        f"| {label} | {w.get('binding', '—')} | {e['rust']['median_ms']:.4f} | "
        + " | ".join(cells)
        + " |"
    )
lines.extend(
    [
        "",
        "Absolute differences against Rust are shown as checksum error / largest element or likelihood error.",
        "",
        "| Workload | Rust checksum | " + " | ".join(refs) + " |",
        "|---|---:|" + "---:|" * len(refs),
    ]
)
for key, label in labels.items():
    e = work[key]["engines"]
    cells = [
        f"{e[k]['checksum_error']:.2e} / {e[k]['max_abs_error']:.2e}" for k in refs
    ]
    lines.append(
        f"| {label} | {e['rust']['checksum']:.10f} | " + " | ".join(cells) + " |"
    )
lines.extend(
    [
        "",
        f"The four-worker Rust batch took **{work['stress']['four_worker_median_ms']:.3f} ms** including thread setup. Its states and masks matched the serial run exactly. All engines produced identical simulation masks.",
        "",
    ]
)
before, rest = readme.read_text().split("<!-- measured -->")
_, after = rest.split("<!-- end measured -->")
content = (
    before + "<!-- measured -->\n" + "\n".join(lines) + "<!-- end measured -->" + after
)
if record:
    receipt.write_bytes(fresh.read_bytes())
    readme.write_text(content)
else:
    assert readme.read_text() == content, "README and receipt differ"
print("Validated all six workloads and README tables")
