###############################################################################
# Copyright (c) 2021-2025 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

"""
Pass to decompose as_strided ops into reshape/permute/slice when the stride
pattern allows it. These decomposed ops are better handled by the HPU compiler
and avoid the graph fragmentation caused by as_strided eager fallback.
"""

import functools
import math

from habana_frameworks.torch.dynamo.debug_utils.logger import get_compile_backend_logger

import torch

from .._helpers import fill_propagated_tensor_metadata_to_node, is_view_node
from .utils import OptimizerContext

logger = get_compile_backend_logger()


def _is_contiguous_stride(shape, stride):
    """Check if the given strides represent a contiguous layout for the shape."""
    if not shape or not stride:
        return False
    expected = 1
    for s, st in zip(reversed(shape), reversed(stride)):
        if st != expected:
            return False
        expected *= s
    return True


def _is_simple_reshape(input_shape, output_shape, output_stride):
    """
    Check if the as_strided is equivalent to a simple reshape (contiguous
    strides and same number of elements).
    """
    input_numel = functools.reduce(lambda a, b: a * b, input_shape, 1)
    output_numel = functools.reduce(lambda a, b: a * b, output_shape, 1)
    if input_numel != output_numel:
        return False
    return _is_contiguous_stride(output_shape, output_stride)


def _is_transpose_pattern(input_shape, output_shape, output_stride):
    """
    Check if the as_strided is equivalent to a transpose.
    Returns (True, dim0, dim1) if it matches a transpose pattern, else (False, -1, -1).
    """
    if len(input_shape) != len(output_shape):
        return False, -1, -1

    # Compute contiguous strides for input_shape
    ndim = len(input_shape)
    input_strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        input_strides[i] = input_strides[i + 1] * input_shape[i + 1]

    # Find which permutation of input strides gives output strides
    # A simple transpose swaps exactly two dims
    swapped = []
    for i in range(ndim):
        if input_shape[i] != output_shape[i]:
            swapped.append(i)

    if len(swapped) != 2:
        return False, -1, -1

    d0, d1 = swapped
    # After transposing d0 and d1, check if shapes and strides match
    if input_shape[d0] != output_shape[d1] or input_shape[d1] != output_shape[d0]:
        return False, -1, -1

    # Check strides match transposed input strides
    expected_strides = list(input_strides)
    expected_strides[d0], expected_strides[d1] = expected_strides[d1], expected_strides[d0]
    if list(output_stride) == expected_strides:
        return True, d0, d1

    return False, -1, -1


def _is_slice_pattern(input_shape, output_shape, output_stride, offset):
    """
    Check if the as_strided is equivalent to a slice along a single dimension.
    Returns (True, dim, start, end) if it matches, else (False, -1, -1, -1).
    """
    if len(input_shape) != len(output_shape):
        return False, -1, -1, -1

    # Strides must be contiguous
    if not _is_contiguous_stride(output_shape, output_stride):
        # Check if strides match input's strides (which means a contiguous slice)
        ndim = len(input_shape)
        in_strides = [1] * ndim
        for i in range(ndim - 2, -1, -1):
            in_strides[i] = in_strides[i + 1] * input_shape[i + 1]
        if list(output_stride) != in_strides:
            return False, -1, -1, -1

    # Find the single dimension that differs
    diff_dims = []
    for i in range(len(input_shape)):
        if input_shape[i] != output_shape[i]:
            diff_dims.append(i)

    if len(diff_dims) != 1:
        return False, -1, -1, -1

    dim = diff_dims[0]
    if output_shape[dim] > input_shape[dim]:
        return False, -1, -1, -1

    # Compute strides for the input
    ndim = len(input_shape)
    in_strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        in_strides[i] = in_strides[i + 1] * input_shape[i + 1]

    # The start index along `dim` can be computed from the offset
    if in_strides[dim] == 0:
        return False, -1, -1, -1
    start = offset // in_strides[dim]
    end = start + output_shape[dim]

    if start * in_strides[dim] != offset:
        return False, -1, -1, -1
    if end > input_shape[dim]:
        return False, -1, -1, -1

    return True, dim, start, end


def pass_decompose_as_strided(ctx: OptimizerContext) -> bool:
    """
    Decompose as_strided nodes into simpler ops (reshape, transpose, slice)
    when the stride pattern allows, so they can be kept inside HPU clusters
    instead of being eagerized.
    """
    if ctx.graph_module is None:
        raise AssertionError("Missing graph module")

    graph_changed = False

    for node in list(ctx.graph_module.graph.nodes):
        if node.op != "call_function":
            continue
        if node.target != torch.ops.aten.as_strided.default:
            continue

        input_node = node.args[0]
        output_shape = list(node.args[1])
        output_stride = list(node.args[2])
        offset = node.args[3] if len(node.args) > 3 else 0

        # Get input shape from meta
        input_meta = input_node.meta.get("val")
        if input_meta is None:
            continue
        input_shape = list(input_meta.shape)

        # Skip if any dimension is symbolic (dynamic)
        try:
            input_shape = [int(s) for s in input_shape]
            output_shape = [int(s) for s in output_shape]
            output_stride = [int(s) for s in output_stride]
            offset = int(offset)
        except (TypeError, ValueError):
            logger.debug(f"Skipping as_strided decomposition for {node}: symbolic dimensions")
            continue

        replaced = False

        # Case 1: Simple reshape (contiguous strides, same numel, zero offset)
        if offset == 0 and _is_simple_reshape(input_shape, output_shape, output_stride):
            with ctx.graph_module.graph.inserting_before(node):
                new_node = ctx.graph_module.graph.call_function(
                    torch.ops.aten.reshape.default, (input_node, output_shape)
                )
                result = new_node.target(input_meta, output_shape)
                fill_propagated_tensor_metadata_to_node(result, new_node)
            node.replace_all_uses_with(new_node)
            ctx.graph_module.graph.erase_node(node)
            replaced = True
            logger.debug(f"Decomposed as_strided -> reshape: {output_shape}")

        # Case 2: Transpose pattern
        if not replaced and offset == 0:
            is_transpose, d0, d1 = _is_transpose_pattern(input_shape, output_shape, output_stride)
            if is_transpose:
                with ctx.graph_module.graph.inserting_before(node):
                    new_node = ctx.graph_module.graph.call_function(
                        torch.ops.aten.transpose.int, (input_node, d0, d1)
                    )
                    result = new_node.target(input_meta, d0, d1)
                    fill_propagated_tensor_metadata_to_node(result, new_node)
                node.replace_all_uses_with(new_node)
                ctx.graph_module.graph.erase_node(node)
                replaced = True
                logger.debug(f"Decomposed as_strided -> transpose({d0}, {d1})")

        # Case 3: Slice pattern
        if not replaced:
            is_slice, dim, start, end = _is_slice_pattern(
                input_shape, output_shape, output_stride, offset
            )
            if is_slice:
                with ctx.graph_module.graph.inserting_before(node):
                    new_node = ctx.graph_module.graph.call_function(
                        torch.ops.aten.slice.Tensor, (input_node, dim, start, end)
                    )
                    result = new_node.target(input_meta, dim, start, end)
                    fill_propagated_tensor_metadata_to_node(result, new_node)
                node.replace_all_uses_with(new_node)
                ctx.graph_module.graph.erase_node(node)
                replaced = True
                logger.debug(f"Decomposed as_strided -> slice(dim={dim}, start={start}, end={end})")

        if replaced:
            graph_changed = True

    if graph_changed:
        ctx.graph_module.graph.lint()
        ctx.graph_module.recompile()

    return graph_changed
