import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from to_browser import four_bits, key  # noqa: E402


@pytest.mark.parametrize("shape", [(64, 5), (70, 3), (32, 2)])
def test_the_four_bit_code_is_the_one_onnxruntime_reads(shape):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = np.random.default_rng(0).normal(0, 0.02, shape).astype(np.float32)
    w[:, 0] = 0  # a block of nothing has no scale
    codes, scale = four_bits(w)
    node = helper.make_node(
        "MatMulNBits", ["x", "q", "s"], ["y"], domain="com.microsoft", K=shape[0], N=shape[1], bits=4, block_size=32
    )
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, shape[0]])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, shape[1]])],
        [numpy_helper.from_array(codes, "q"), numpy_helper.from_array(scale, "s")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)], ir_version=10
    )
    onnx.checker.check_model(model)
    back = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"x": np.eye(shape[0], dtype=np.float32)}
    )[0]
    step = np.abs(scale).repeat(32, 1)[:, : shape[0]].T
    assert np.all(
        np.abs(back - w) <= step * 1.01 + 1e-7
    )  # the end of the range that has 7 steps is off by one step at most
    assert np.abs(back - w).mean() < np.abs(w).mean() / 5


def test_the_key_tells_a_weight_from_its_transpose():
    x = np.arange(9, dtype=np.float32).reshape(3, 3)
    assert key(x) == key(x.T.copy().T) and key(x) != key(x.T)
