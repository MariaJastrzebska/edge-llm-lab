"""Run actual llama.cpp training, held-out perplexity and Q4_0 inference.

Requires a built llama.cpp checkout and the small Stories260K F32 test model.
No network access, patient records or external model API calls during this run.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "604cc430239c76ff636c443e3400bf552b750421"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_dataset():
    ids, families = set(), set()
    counts = {}
    for split in ["train", "validation", "test"]:
        cases = [json.loads(line) for line in (HERE / "data" / f"{split}.jsonl").read_text().splitlines()]
        for case in cases:
            assert case["synthetic"] is True
            assert case["id"] not in ids and case["family_id"] not in families
            ids.add(case["id"]); families.add(case["family_id"])
            for message in case["messages"]:
                if message["role"] != "assistant":
                    continue
                value = json.loads(message["content"])
                assert set(value) == {"current_info", "missing_info", "status", "response"}
                fields = {"age_years", "height_cm", "weight_kg"}
                assert set(value["current_info"]) <= fields
                assert set(value["missing_info"]) == fields - set(value["current_info"])
                assert value["status"] in {"COMPLETE", "INCOMPLETE", "SKIPPED"}
                if value["status"] == "COMPLETE":
                    assert not value["missing_info"]
        counts[split] = len(cases)
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    src, model, out = args.source.resolve(), args.model.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    assert revision == REVISION, f"Expected tested revision {REVISION}, got {revision}"
    assert sha(model) == "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
    bins = src / "build" / "bin"
    report = {"revision": revision, "dataset_counts": validate_dataset(), "commands": [],
              "model": "Stories260K, approximately 260,000 parameters, Llama architecture",
              "purpose": "Training mechanics only; not a reproduction of the historical medical-agent experiment.",
              "training": "Full-weight FP32 next-token training of a serialized dialogue stream; no assistant-only loss mask.",
              "perplexity": {}}

    def run(label, cmd):
        cmd = [str(v) for v in cmd]
        start = time.monotonic()
        print(f"Running {label}", flush=True)
        with (out / f"{label}.log").open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=out, timeout=600)
        report["commands"].append({"label": label, "argv": cmd, "exit_code": result.returncode,
                                   "seconds": round(time.monotonic()-start, 3)})
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError(f"{label} exited {result.returncode}; see {out / (label+'.log')}")
        return (out / f"{label}.log").read_text(errors="replace")

    def perplexity(label, path, split):
        log = run(label, [bins/"llama-perplexity", "-m", path, "-f", HERE/"data"/f"{split}.txt",
                         "-c", 128, "-b", 128, "-ub", 128, "-t", 2, "-ngl", 0, "--chunks", 8])
        match = re.search(r"Final estimate: PPL = ([0-9.eE+-]+)", log)
        if not match:
            raise RuntimeError(f"No final perplexity in {label}")
        report["perplexity"][label] = float(match.group(1))

    trained, quantized = out/"intake-f32.gguf", out/"intake-q4_0.gguf"
    perplexity("baseline_validation", model, "validation")
    run("train", [bins/"llama-finetune", "-m", model, "-f", HERE/"data/train.txt",
                  "-o", trained, "-c", 128, "-b", 128, "-ub", 128, "-t", 2,
                  "-ngl", 0, "--flash-attn", "off", "--epochs", 2,
                  "--learning-rate", "0.0001", "--val-split", 0])
    assert trained.is_file() and sha(trained) != sha(model), "Training did not produce a changed artifact"
    # A changed file hash alone could reflect metadata. Inspect tensor values.
    sys.path.insert(0, str(src / "gguf-py"))
    import gguf
    import numpy as np
    before = {t.name: t.data for t in gguf.GGUFReader(str(model)).tensors}
    after = {t.name: t.data for t in gguf.GGUFReader(str(trained)).tensors}
    assert before.keys() == after.keys()
    changed = 0
    for name in before:
        assert before[name].shape == after[name].shape
        assert np.isfinite(after[name]).all(), name
        changed += int(not np.array_equal(before[name], after[name]))
    assert changed > 0, "No tensor values changed"
    report["tensor_audit"] = {"total": len(before), "changed": changed, "all_finite": True}
    perplexity("finetuned_validation", trained, "validation")
    run("quantize", [bins/"llama-quantize", trained, quantized, "Q4_0"])
    assert quantized.stat().st_size < trained.stat().st_size
    perplexity("quantized_validation", quantized, "validation")
    # The test set is read only after the fixed training configuration has run.
    for label, path in [("baseline", model), ("finetuned", trained), ("quantized", quantized)]:
        perplexity(label+"_test", path, "test")
    run("quantized_inference", [bins/"llama-completion", "-m", quantized,
                                "-p", "USER: I am 40 years old.\nASSISTANT:",
                                "-n", 64, "-c", 256, "-t", 2, "-ngl", 0,
                                "--temp", 0, "--seed", 42, "--no-display-prompt"])
    report["artifacts"] = {name: {"sha256": sha(path), "bytes": path.stat().st_size}
                           for name, path in [("baseline_f32", model), ("trained_f32", trained), ("trained_q4_0", quantized)]}
    report["validation_ppl_improved"] = report["perplexity"]["finetuned_validation"] < report["perplexity"]["baseline_validation"]
    report["measurement_scope"] = "Perplexity on at most eight 128-token chunks of each held-out text stream, not whole-dialogue task accuracy."
    (out/"results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["perplexity"], indent=2), flush=True)


if __name__ == "__main__":
    main()
