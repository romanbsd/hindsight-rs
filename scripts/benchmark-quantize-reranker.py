#!/usr/bin/env python3
"""Create a signed-int8 MatMul candidate from the reference ONNX model."""

import argparse
from pathlib import Path
import shutil
import time

from onnxruntime.quantization import QuantType, quantize_dynamic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.model / "onnx/model.onnx"
    destination = args.output / "onnx/model.onnx"
    if args.model.resolve() == args.output.resolve():
        raise ValueError("Choose a separate candidate directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for filename in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        shutil.copyfile(args.model / filename, args.output / filename)
    start = time.perf_counter()
    quantize_dynamic(source, destination, per_channel=True, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    print(f"quantize_seconds,{time.perf_counter()-start:.3f},base_bytes,{source.stat().st_size},int8_bytes,{destination.stat().st_size}")


if __name__ == "__main__":
    main()
