"""DMA address expressions must emit valid C++ statements."""

import re

import tilelang
from tilelang.ascend import language as T


def runtime_divisor_copy():
    @T.prim_func
    def kernel(
        src: T.Tensor((16, 8), "float32"),
        dst: T.Tensor((16, 8), "float32"),
        num_cols: T.int32,
    ):
        with T.Kernel(1):
            buf = T.alloc_shared((4, 8), "float32")
            for i in T.serial(4):
                row = i // num_cols
                T.copy(src[row * 4, 0], buf)
                T.copy(buf, dst[row * 4, 0])

    return kernel


def test_mte_copy_hoists_let_bindings_before_calls():
    source = tilelang.lower(runtime_divisor_copy(), target="ascend").kernel_source

    for call_name in ("asc_copy_gm2ub_align", "asc_copy_ub2gm_align"):
        call_start = source.index(call_name)
        call_end = source.index(");", call_start)
        call = source[call_start:call_end]
        assert not re.search(r"\bint(?:32|64)_t\s+\w+\s*=", call), source


def _call_arguments(source, call_name):
    start = source.index(call_name) + len(call_name)
    assert source[start] == "("
    depth = 0
    begin = start + 1
    args = []
    for index in range(begin, len(source)):
        char = source[index]
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                args.append(source[begin:index].strip())
                return args
            depth -= 1
        elif char == "," and depth == 0:
            args.append(source[begin:index].strip())
            begin = index + 1
    raise AssertionError(f"unterminated call: {call_name}")


def test_mte2_mte3_codegen_contract_preserves_a6_argument_order():
    source = tilelang.lower(runtime_divisor_copy(), target="ascend").kernel_source
    mte2 = _call_arguments(source, "asc_copy_gm2ub_align")
    mte3 = _call_arguments(source, "asc_copy_ub2gm_align")

    assert len(mte2) == 10
    assert len(mte3) == 7
    assert "asc_load_l2_cache_mode" in mte2[7]
    assert "asc_store_l2_cache_mode" in mte3[4]
