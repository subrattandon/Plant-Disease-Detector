#!/usr/bin/env python3
"""Convert the Keras .keras model to ONNX without TensorFlow.

TensorFlow is not required: the graph structure comes from config.json and
the weights from model.weights.h5 inside the .keras zip archive. This avoids
the pyarrow/TensorFlow native-library conflict present in some environments.

Usage:
    python scripts/convert_keras_to_onnx.py [path/to/model.keras] [output.onnx]
"""
import json
import os
import sys
import tempfile
import zipfile

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_KERAS = os.path.join(BASE_DIR, "plant_disease_model.keras")
DEFAULT_OUT = os.path.join(BASE_DIR, "backend", "plant_disease_model.onnx")

INPUT_NAME = "input"
OUTPUT_NAME = "output"


def load_keras_archive(keras_path):
    """Return (config_dict, h5_file_path) from a .keras zip archive."""
    with zipfile.ZipFile(keras_path) as zf:
        cfg = json.loads(zf.read("config.json"))
        tmp = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
        tmp.write(zf.read("model.weights.h5"))
        tmp.close()
    return cfg, tmp.name


def weight_groups_in_order(h5):
    """Weight-carrying groups from the H5 file, in network order.

    The archive contains a group for every layer (including weightless ones
    like Dropout), so only groups that actually carry vars are returned.
    Sorted numerically by their creation suffix (conv2d, conv2d_1, ...).
    """
    names = [
        name
        for name in h5["layers"].keys()
        if "vars" in h5["layers"][name] and len(h5["layers"][name]["vars"]) > 0
    ]

    def sort_key(name):
        parts = name.rsplit("_", 1)
        return (parts[0], int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else -1)

    return [h5["layers"][name] for name in sorted(names, key=sort_key)]


def conv_pads(padding):
    # Keras 'same' padding with stride 1 and a 3x3 kernel -> 1 pixel each side.
    if padding == "same":
        return [1, 1, 1, 1]
    if padding == "valid":
        return [0, 0, 0, 0]
    raise ValueError(f"Unsupported padding: {padding}")


def convert(keras_path, out_path):
    cfg, h5_path = load_keras_archive(keras_path)
    h5 = h5py.File(h5_path, "r")

    layers = cfg["config"]["layers"]
    groups = weight_groups_in_order(h5)
    n_weight_layers = sum(1 for l in layers if l["class_name"] in ("Conv2D", "Dense"))
    if n_weight_layers != len(groups):
        raise RuntimeError(
            f"Layer count mismatch: {n_weight_layers} config layers vs "
            f"{len(groups)} H5 weight groups"
        )

    initializers = []
    nodes = []
    # The app feeds NHWC images; ONNX Conv works in NCHW, so transpose first.
    current = "nchw"
    nodes.append(
        helper.make_node(
            "Transpose", [INPUT_NAME], [current], name="Transpose_input", perm=[0, 3, 1, 2]
        )
    )
    group_iter = iter(groups)
    step = 0

    for layer in layers:
        cls = layer["class_name"]
        c = layer["config"]

        if cls == "InputLayer":
            continue

        if cls == "Dropout":
            continue  # Identity at inference time.

        if cls == "MaxPooling2D":
            out = f"pool_{step}"
            nodes.append(
                helper.make_node(
                    "MaxPool",
                    [current],
                    [out],
                    name=f"MaxPool_{step}",
                    kernel_shape=list(c["pool_size"]),
                    strides=list(c["strides"]),
                )
            )
            current = out
            step += 1
            continue

        if cls == "Flatten":
            # Keras flattened NHWC ([h][w][c] order); transpose back so the
            # dense weights receive elements in the same order as training.
            nhwc = f"nhwc_{step}"
            nodes.append(
                helper.make_node(
                    "Transpose", [current], [nhwc], name=f"Transpose_hwc_{step}", perm=[0, 2, 3, 1]
                )
            )
            out = f"flatten_{step}"
            nodes.append(
                helper.make_node("Flatten", [nhwc], [out], name=f"Flatten_{step}", axis=1)
            )
            current = out
            step += 1
            continue

        group = next(group_iter)
        var_names = sorted(group["vars"].keys(), key=int)
        kernel = np.asarray(group["vars"][var_names[0]], dtype=np.float32)
        bias = (
            np.asarray(group["vars"][var_names[1]], dtype=np.float32)
            if len(var_names) > 1
            else None
        )

        if cls == "Conv2D":
            expected = (c["kernel_size"][0], c["kernel_size"][1], kernel.shape[2], c["filters"])
            if kernel.shape != expected:
                raise RuntimeError(
                    f"Conv weight mismatch for {c['name']}: {kernel.shape} != {expected}"
                )
            w_name = f"W_conv_{step}"
            b_name = f"B_conv_{step}"
            # Keras stores (h, w, in, out); ONNX Conv wants (out, in, h, w).
            initializers.append(
                numpy_helper.from_array(np.transpose(kernel, (3, 2, 0, 1)), w_name)
            )
            if bias is not None:
                initializers.append(numpy_helper.from_array(bias, b_name))
            conv_out = f"conv_{step}"
            nodes.append(
                helper.make_node(
                    "Conv",
                    [current, w_name] + ([b_name] if bias is not None else []),
                    [conv_out],
                    name=f"Conv_{step}",
                    kernel_shape=list(c["kernel_size"]),
                    pads=conv_pads(c["padding"]),
                    strides=list(c["strides"]),
                )
            )
            relu_out = f"relu_{step}"
            nodes.append(helper.make_node("Relu", [conv_out], [relu_out], name=f"Relu_{step}"))
            current = relu_out
            step += 1
            continue

        if cls == "Dense":
            if kernel.shape[1] != c["units"]:
                raise RuntimeError(
                    f"Dense weight mismatch for {c['name']}: {kernel.shape} != (?, {c['units']})"
                )
            w_name = f"W_dense_{step}"
            b_name = f"B_dense_{step}"
            initializers.append(numpy_helper.from_array(kernel, w_name))
            if bias is not None:
                initializers.append(numpy_helper.from_array(bias, b_name))
            gemm_out = f"dense_{step}"
            nodes.append(
                helper.make_node(
                    "Gemm",
                    [current, w_name] + ([b_name] if bias is not None else []),
                    [gemm_out],
                    name=f"Gemm_{step}",
                    alpha=1.0,
                    beta=1.0,
                    transA=0,
                    transB=0,
                )
            )
            if c["activation"] == "relu":
                relu_out = f"dense_relu_{step}"
                nodes.append(
                    helper.make_node("Relu", [gemm_out], [relu_out], name=f"Relu_{step}")
                )
                current = relu_out
            elif c["activation"] == "softmax":
                nodes.append(
                    helper.make_node("Softmax", [gemm_out], [OUTPUT_NAME], name="Softmax", axis=1)
                )
                current = OUTPUT_NAME
            else:
                raise RuntimeError(f"Unsupported activation: {c['activation']}")
            step += 1
            continue

        raise RuntimeError(f"Unsupported layer type: {cls}")

    # Sanity: every node input must be produced earlier, be the graph input,
    # or be an initializer (weight tensor).
    produced = {INPUT_NAME} | {init.name for init in initializers}
    for node in nodes:
        for inp in node.input:
            if inp not in produced:
                raise RuntimeError(f"Node {node.name} uses unknown input {inp}")
        produced.update(node.output)
    if OUTPUT_NAME not in produced:
        raise RuntimeError("Output tensor was never produced")

    graph = helper.make_graph(
        nodes,
        "plant_disease_detector",
        [helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, [None, 128, 128, 3])],
        [helper.make_tensor_value_info(OUTPUT_NAME, TensorProto.FLOAT, [None, 38])],
        initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="convert_keras_to_onnx",
    )
    model.ir_version = 8  # Keep IR version compatible with older runtimes.
    onnx.checker.check_model(model)
    onnx.save(model, out_path)

    n_params = sum(int(np.prod(init.dims)) for init in initializers)
    print(f"Saved {out_path} ({os.path.getsize(out_path) / (1024 * 1024):.1f} MB)")
    print(f"Parameters: {n_params:,}")


def main():
    keras_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_KERAS
    out_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    if not os.path.exists(keras_path):
        sys.exit(f"Keras model not found: {keras_path}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    convert(keras_path, out_path)


if __name__ == "__main__":
    main()
