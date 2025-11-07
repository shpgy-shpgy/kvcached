# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import math
from typing import List, Optional, Tuple

import torch

from kvcached.kv_cache_manager import KVCacheManager,KVCacheManagerForTRTLLM
from kvcached.tp_ipc_util import start_worker_listener_thread
from kvcached.utils import CONTIGUOUS_LAYOUT, PAGE_SIZE, get_kvcached_logger
from kvcached.vmm_ops import (
    create_kv_tensors,
    init_kvcached as _init_kvcached_impl,
    shutdown_kvcached as _shutdown_kvcached_impl,
)

logger = get_kvcached_logger()

_kvcached_initialized: bool = False
_kvcached_device = None
_async_sched = False
_tp_size: int = 1
_contiguous_layout: bool = CONTIGUOUS_LAYOUT


def init_kvcached(
    tp_rank: int = 0,
    tp_size: int = 1,
    is_worker: bool = False,
    device: Optional[str] = None,
    async_sched: bool = False,
) -> None:
    global _kvcached_initialized, _kvcached_device, _tp_size, _async_sched
    if _kvcached_initialized:
        return

    if device is None:
        device = f"cuda:{torch.cuda.current_device()}"

    _init_kvcached_impl(device, PAGE_SIZE, _contiguous_layout)
    _kvcached_initialized = True
    _kvcached_device = device
    _tp_size = tp_size
    _async_sched = async_sched

    if tp_size > 1 and is_worker:
        # start the listener thread for tensor parallel kv cache management
        start_worker_listener_thread(tp_rank)


def shutdown_kvcached() -> None:
    global _kvcached_initialized, _kvcached_device, _async_sched
    if not _kvcached_initialized:
        return

    _shutdown_kvcached_impl()
    _kvcached_initialized = False
    _kvcached_device = None
    _async_sched = False


def alloc_kv_cache(
    kvcache_shape: Tuple[int, ...],  #(mNumPrimaryBlocks, pool.numLayers, 2, numKvHeads * sizePerHead * tokensPerBlock) 
    block_size: int,
    dtype: torch.dtype,
    device: str,
    num_layers: int,
    attention_type: str = "MHA",  # GQA is also supported. TODO: support MLA
    kv_layout: str = "NHD",  # NHD: (num_tokens, head_num, head_dim)
) -> List[torch.Tensor]:
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")

    # --- normalize dtype to torch.dtype and compute itemsize (bytes per element) ---
    if isinstance(dtype, torch.dtype):
        torch_dtype = dtype
    else:
        # handle tensorrt_llm DataType-like enums or strings
        name = getattr(dtype, "name", None) or str(dtype)
        name = name.upper()
        if "HALF" in name or "FP16" in name:
            torch_dtype = torch.float16
        elif "FP32" in name or "FLOAT" in name:
            torch_dtype = torch.float32
        elif "BF16" in name:
            torch_dtype = torch.bfloat16
        else:
            # default fallback
            torch_dtype = torch.float16

    itemsize = torch.tensor([], dtype=torch_dtype).element_size()
    # -------------------------------------------------------------------------

    if attention_type not in ["MHA", "GQA"]:
        raise ValueError(f"Attention type {attention_type} is not supported.")
    num_k_or_v = 2
    requested_num_blocks = kvcache_shape[0]

    if kv_layout != "NHD":
        raise ValueError(f"KV layout {kv_layout} is not supported.")

    if len(kvcache_shape) <= 3 or kvcache_shape[2] != num_k_or_v or kvcache_shape[3] != block_size:
        raise ValueError(f"Unsupported kv cache shape: {kvcache_shape}")

    assert torch.cuda.is_available(), "CUDA is not available."

    gpu_mem_bytes = torch.cuda.get_device_properties(device).total_memory
    gpu_mem_bytes_per_layer_k_or_v = gpu_mem_bytes // num_layers // num_k_or_v
    # round down to page size
    gpu_mem_bytes_per_layer_k_or_v = (gpu_mem_bytes_per_layer_k_or_v // PAGE_SIZE) * PAGE_SIZE

    block_mem_bytes = kvcache_shape[3] * itemsize
    num_blocks_per_layer = gpu_mem_bytes_per_layer_k_or_v // block_mem_bytes
    if requested_num_blocks > num_blocks_per_layer:
        logger.warning(
            f"Requested {requested_num_blocks} blocks, but only {num_blocks_per_layer} blocks are available."
        )

    raw_kv_tensors = create_kv_tensors(
        gpu_mem_bytes_per_layer_k_or_v * num_k_or_v, itemsize, device, num_layers
    )

    actual_kvcache_shape: List[int] = list(kvcache_shape)
    actual_kvcache_shape[0] = num_blocks_per_layer

    # We return a list of per-layer CUDA tensors with shape:
    #   (num_blocks_per_layer, num_k_or_v, block_size)
    # dtype is torch_dtype, device is the device passed in (create_kv_tensors returns CUDA tensors).
    if not _contiguous_layout:
        # raw_kv_tensors likely contains per-layer or per-chunk tensors; create per-layer views
        num_eles = math.prod(actual_kvcache_shape)
        kv_flat = raw_kv_tensors[0].view(dtype=torch_dtype)[:num_eles]
        kv_view = kv_flat.view(tuple(actual_kvcache_shape))  # shape: (num_blocks, num_layers, 2, block_size)
        # index per layer -> produce non-contiguous view of shape (num_blocks, 2, block_size)
        # IMPORTANT: do NOT call .contiguous() here to avoid expensive per-layer copies (OOM).
        kv_tensors = [kv_view[:, i, :, :] for i in range(num_layers)]
    else:
        # contiguous layout: raw_kv_tensors[0] contains the full contiguous buffer
        contiguous_shape = (num_blocks_per_layer, num_layers, num_k_or_v, actual_kvcache_shape[3])
        num_eles = math.prod(contiguous_shape)
        contiguous_tensor = raw_kv_tensors[0].view(dtype=torch_dtype)[:num_eles].view(contiguous_shape)
        # For each layer return a view with shape (num_blocks, 2, block_size) WITHOUT copying
        kv_tensors = [contiguous_tensor[:, i, :, :] for i in range(num_layers)]

    # Ensure returned tensors are CUDA and have expected dtype (they may be non-contiguous views)
    for t in kv_tensors:
        assert t.device.type == "cuda", "alloc_kv_cache must return CUDA tensors"
        assert t.dtype == torch_dtype

    return kv_tensors


def get_kv_cache_manager(
    num_blocks: int,
    block_size: int,
    cell_size: int,
    num_layers: int,
    cross_kv: bool,
) -> KVCacheManagerForTRTLLM:
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")

    return KVCacheManagerForTRTLLM(
        num_blocks,
        block_size,
        cell_size,
        num_layers,
        _tp_size,
        async_sched=_async_sched,
        cross_kv=cross_kv,
    )
