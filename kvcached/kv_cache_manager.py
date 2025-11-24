# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
kvcached Memory Manager

This module implements a hierarchical memory management system for KV cache:
- Pages: Large memory chunks (e.g., 2MB) that are mapped/unmapped to physical memory
- Blocks: Smaller units within pages that are allocated to store KV cache data
"""

import functools
import threading
import time
import torch
from collections import defaultdict
from typing import Dict, List, Optional

from kvcached.locks import NoOpLock
from kvcached.page_allocator import Page, PageAllocator
from kvcached.tp_ipc_util import broadcast_kv_tensors_created
from kvcached.utils import PAGE_SIZE, SANITY_CHECK, get_kvcached_logger
from kvcached.vmm_ops import kv_tensors_created

logger = get_kvcached_logger()

KV_TENSOR_WAIT_TIMEOUT: float = 10.0  # seconds


def synchronized(method):
    """
    A helper decorator to synchronize access to a method.
    """

    @functools.wraps(method)
    def synchronized_method(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return synchronized_method


class KVCacheManager:

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        cell_size: int,
        num_layers: int,
        tp_size: int = 1,
        async_sched: bool = False,
        reserve_null_block: bool = False,
    ):
        """
        Args:
            num_blocks: Number of blocks.
            block_size: Size of each block in bytes.
            cell_size: Size of each cell in bytes.
            num_layers: Number of layers.
            tp_size: Number of tensor parallel processes.
            async_sched: Whether asynchronous scheduling is enabled.
            reserve_null_block: Whether to reserve the first block as null block
                for padding tokens. This is required by SGLang which assumes the
                first block is always reserved as padded tokens.
        """
        self.num_blocks = num_blocks
        self.block_mem_size = block_size * cell_size
        self.num_layers = num_layers
        self.reserve_null_block = reserve_null_block

        # The physical page size used by kvcached page allocator.
        self.page_size = PAGE_SIZE
        # NOTE: this is the memory size of the K or V tensor in one layer
        self.mem_size = self.num_blocks * self.block_mem_size
        self.tp_size = tp_size
        self.page_allocator = PageAllocator(
            self.num_layers,
            self.mem_size,
            self.page_size,
            self.tp_size,
            async_sched=async_sched,
        )

        self.num_avail_blocks = 0  # Only count free blocks in avail_pages
        self.avail_pages: Dict[int, Page] = {}
        self.full_pages: Dict[int, Page] = {}

        self.reserved_blocks: List[int] = []
        self.null_block: Optional[list[int]] = None

        self.in_shrink: bool = False
        self.target_num_blocks: Optional[int] = None
        # NOTE: we use a no-op lock for sync scheduling to avoid overhead
        self._lock = threading.RLock() if async_sched else NoOpLock()

        # Event used to signal that _post_init() has finished.
        self._post_init_done = threading.Event()
        # Launch _post_init in the background; it will block until KV tensors
        # exist, then complete the remaining setup (reserve null block, start
        # pre-alloc thread) and finally set the event.
        threading.Thread(target=self._post_init, daemon=True).start()

    def _post_init(self):
        if self.null_block is not None:
            return

        def _check_kv_tensors_created():
            if self.tp_size > 1:
                return broadcast_kv_tensors_created(self.tp_size)
            else:
                return kv_tensors_created()

        try:
            total_wait = 0.0
            while not _check_kv_tensors_created():
                if total_wait >= KV_TENSOR_WAIT_TIMEOUT:
                    raise TimeoutError("KV tensors not created after "
                                       f"{KV_TENSOR_WAIT_TIMEOUT} seconds")

                time.sleep(0.001)  # 1ms
                total_wait += 0.001

            # Reserve the first block as null block for padding tokens
            if self.reserve_null_block:
                # Skip the wait to avoid dead-lock with the event.
                self.null_block = self._alloc(1, _skip_wait=True)
                if self.null_block != [0]:
                    logger.error(
                        f"Failed to reserve null block, got {self.null_block}")
                    raise RuntimeError(
                        "Failed to reserve null block at index 0")

            self.page_allocator.start_prealloc_thread()
        except Exception as e:
            logger.error(
                f"Error during KVCacheManager post-initialization: {e}")
            # Set the event even on error to unblock waiting threads
            raise
        finally:
            self._post_init_done.set()

    def _wait_post_init(self):
        if not self._post_init_done.is_set():
            self._post_init_done.wait()

    def alloc(self, need_size: int) -> Optional[List[int]]:
        return self._alloc(need_size)

    @synchronized
    def _alloc(self,
               need_size: int,
               _skip_wait: bool = False) -> Optional[List[int]]:
        if not _skip_wait:
            # Normal callers must wait until background initialisation is
            # finished and then perform the usual capacity check.
            self._wait_post_init()

        new_mem_size = self.page_allocator.mem_info_tracker.check_and_get_resize_target(
            self.mem_size, self.num_layers)
        if new_mem_size is not None:
            self.resize(new_mem_size)

        if self.available_size() < need_size:
            logger.warning(f"available_size()={self.available_size()} < "
                           f"need_size={need_size}")
            return None

        ret_index = []
        page: Optional[Page] = None

        remaining_need = need_size

        if self.reserved_blocks:  # Try to allocate from reserved blocks first
            num_from_reserved = min(len(self.reserved_blocks), remaining_need)
            # ret_index is empty before so we directly assign it
            ret_index = self.reserved_blocks[:num_from_reserved]
            self.reserved_blocks = self.reserved_blocks[num_from_reserved:]
            remaining_need -= num_from_reserved

        while remaining_need > 0:  # Allocate the remaining blocks from pages
            if not self.avail_pages:
                page = self.page_allocator.alloc_page()
                page.init(self.block_mem_size)
                self.num_avail_blocks += page.num_free_blocks()
            else:
                _, page = self.avail_pages.popitem()
            num_from_page = min(page.num_free_blocks(), remaining_need)
            alloced_index = page.alloc(num_from_page)
            ret_index.extend(alloced_index)
            if page.full():
                self.full_pages[page.page_id] = page
            else:
                self.avail_pages[page.page_id] = page

            self.num_avail_blocks -= num_from_page
            remaining_need -= num_from_page

        return ret_index

    @synchronized
    def free(self, indices: List[int]):
        self._wait_post_init()

        if len(indices) == 0:
            return  # Nothing to free

        if SANITY_CHECK:
            for idx in indices:
                if idx in self.reserved_blocks:
                    raise ValueError(f"Freed index {idx} is in "
                                     " reserved_blocks, which is not allowed.")

        # Group indices by page_id
        idx_dict = defaultdict(list)
        for idx in indices:
            page_id = self.page_allocator.get_page_id(idx, self.block_mem_size)
            idx_dict[page_id].append(idx)

        pages_to_free: List[int] = []
        for page_id, idxs in idx_dict.items():
            # Find the page - it must be in either full_pages or avail_pages
            page = None
            if page_id in self.full_pages:
                page = self.full_pages.pop(page_id)
            elif page_id in self.avail_pages:
                page = self.avail_pages.pop(page_id)
            else:
                if SANITY_CHECK:
                    # This is a serious error - the page should exist
                    raise ValueError(
                        f"Page {page_id} not found in avail_pages or full_pages. "
                        f"This indicates a serious state inconsistency.")
                else:
                    logger.error(
                        f"Page {page_id} not found in avail_pages or full_pages. "
                        f"Skipping to avoid crash, but this indicates a serious bug."
                    )
                    continue

            self.num_avail_blocks += len(idxs)
            page.free_batch(idxs)

            if page.empty():
                pages_to_free.append(page.page_id)
                self.num_avail_blocks -= page.num_free_blocks()
            else:
                self.avail_pages[page_id] = page

        if pages_to_free:
            self.page_allocator.free_pages(pages_to_free)

        if self.in_shrink:
            assert self.target_num_blocks is not None
            if self._get_num_alloced_blocks() <= self.target_num_blocks:
                self.page_allocator.resize(self.target_num_blocks *
                                           self.block_mem_size)
                self.in_shrink = False
                self.target_num_blocks = None

    @synchronized
    def try_to_reserve(self, need_size: int) -> bool:
        self._wait_post_init()
        if self.available_size() < need_size:
            return False
        reserved = self.alloc(need_size)
        if reserved is None:
            logger.warning("Failed to reserve blocks.")
            return False
        self.reserved_blocks.extend(reserved)
        return True

    @synchronized
    def free_reserved(self):
        if self.reserved_blocks:
            self.free(self.reserved_blocks)
            self.reserved_blocks = []

    @synchronized
    def resize(self, new_mem_size: int):
        """
        Reset the limit of the K or V tensor in one layer.
        new_mem_size: the memory size of the K or V tensor in one layer
        """
        self._wait_post_init()
        assert new_mem_size > 0, "new_mem_size must be positive"
        if self.page_allocator.resize(new_mem_size):
            if self.in_shrink:
                self.in_shrink = False
                self.target_num_blocks = None
            return True  # Successfully resized.
        # Failed to resize due to too many in-use blocks.
        assert (len(self.reserved_blocks) == 0
                ), "Reserved blocks must be freed before resizing."
        # NOTE: we can support resizing with reserved blocks, but we want to
        # enforce this check for now to ensure correctness.
        self.in_shrink = True
        self.target_num_blocks = new_mem_size // self.block_mem_size
        self.free_reserved()
        return False

    @synchronized
    def trim(self):
        self._wait_post_init()
        self.page_allocator.trim()

    @synchronized
    def available_size(self) -> int:
        avail_blocks = self.num_avail_blocks + len(self.reserved_blocks)
        if self.in_shrink:
            blocks_from_free_pages = 0
        else:
            virtual_free_pages = self.page_allocator.get_num_free_pages()
            physical_free_pages = self.page_allocator.get_avail_physical_pages(
            ) + self.page_allocator.get_num_reserved_pages()
            free_pages = min(virtual_free_pages, physical_free_pages)
            blocks_from_free_pages = free_pages * Page.get_num_blocks(
                self.page_size, self.block_mem_size)
        return avail_blocks + blocks_from_free_pages

    @synchronized
    def get_mapped_memory_size(self, unit='bytes') -> float:
        """Get memory usage in specified unit (bytes, kb, mb, gb)."""
        memory_bytes = (self.page_allocator.get_num_inuse_pages() *
                        self.num_layers * self.page_size * 2)

        if unit == 'bytes':
            return memory_bytes
        elif unit == 'kb':
            return memory_bytes / 1024
        elif unit == 'mb':
            return memory_bytes / (1024**2)
        elif unit == 'gb':
            return memory_bytes / (1024**3)
        else:
            raise ValueError(f"Unknown unit: {unit}")

    def clear(self):
        raise NotImplementedError("kvcached does not support clear() for now")

    # Private methods
    @synchronized
    def _get_num_alloced_blocks(self) -> int:
        # Blocks from fully allocated pages
        blocks_from_full_pages = len(self.full_pages) * Page.get_num_blocks(
            self.page_size, self.block_mem_size)
        # Blocks from partially allocated pages. num_avail_blocks is the number
        # of free blocks in the partially allocated pages so the number of
        # allocated blocks is the total number of blocks in the partially
        # allocated pages minus the number of free blocks.
        blocks_from_avail_pages = len(self.avail_pages) * Page.get_num_blocks(
            self.page_size, self.block_mem_size) - self.num_avail_blocks
        # Blocks from reserved blocks
        blocks_from_reserved_blocks = len(self.reserved_blocks)
        return (blocks_from_full_pages + blocks_from_avail_pages +
                blocks_from_reserved_blocks)

class KvCacheStats:
    def __init__(self):
        self.max_num_blocks: int = 0
        self.free_num_blocks: int = 0
        self.used_num_blocks: int = 0
        self.toks_per_block: int = 0
        self.alloc_total_blocks: int = 0
        self.alloc_new_blocks: int = 0
        self.reused_blocks: int = 0
        self.missed_blocks: int = 0
        self.cache_hit_rate: float = 0.0
        self.num_free_blocks_per_window_size: Dict[int, int] = {}
        self.allocated_bytes: int = 0
        
class KVCacheManagerForTRTLLM(KVCacheManager):
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        cell_size: int,
        num_layers: int,
        tp_size: int = 1,
        async_sched: bool = False,
        reserve_null_block: bool = False,
        cross_kv: bool = False
    ):
        super().__init__(num_blocks, block_size, cell_size, num_layers,
                         tp_size=tp_size, async_sched=async_sched,
                         reserve_null_block=reserve_null_block)
        
        print(f"KVCacheManager init: block_size={block_size}, cell_size={cell_size}, "
          f"num_blocks={num_blocks}, num_layers={num_layers}")
        
        # tokens per block and cell size already encoded in base constructor arguments
        self.tokens_per_block = block_size
        self.cell_size = cell_size
        # block_mem_size = tokens_per_block * cell_size (bytes per block per layer)
        self.block_mem_size = self.tokens_per_block * self.cell_size
        self.kv_factor = 2  # assume KV by default; set to 1 for K-only models if needed
        
        print(f"Calculated: tokens_per_block={self.tokens_per_block}, "
          f"block_mem_size={self.block_mem_size}")

        # single pool PoC metadata
        self.pools: list[dict] = []
        self._backing_tensors: list[torch.Tensor] = []
        self.request_to_block_ids: dict[int, list[int]] = {}
        self.layer_to_pool_tensor: Optional[torch.Tensor] = None
        self.num_pools = 0
        self.max_num_blocks = getattr(self, "num_blocks", 0)

        # Properties expected by tensorrt_llm ResourceManager / KVCacheCreator
        # - max_blocks_per_seq: maximum number of KV blocks a single sequence may use
        # - max_blocks_per_window: conservative default per-window blocks (used by some heuristics)
        # Provide conservative defaults based on configured num_blocks.
        self.max_blocks_per_seq = int(getattr(self, "num_blocks", 0))
        self.max_blocks_per_window = int(getattr(self, "num_blocks", 0))
        # toks_per_block alias (some callers read this name)
        self.toks_per_block = int(getattr(self, "tokens_per_block", 0))
        self.cross_kv = cross_kv

    def allocate_pools(self, useUvm: bool):
        if getattr(self, "_registered_kv", False):
            return
        
        # 检查设备共享内存限制
        device_props = torch.cuda.get_device_properties(torch.cuda.current_device())
        max_shared_mem = device_props.max_shared_memory_per_block
        logger.info(f"Device max shared memory per block: {max_shared_mem} bytes")
        
        num_blocks = self.num_blocks
        num_layers = self.num_layers
        
        if max_shared_mem < 100000:  # 小于100KB的设备限制
            logger.warning(f"Device has limited shared memory ({max_shared_mem} bytes). "
                          "Consider reducing attention head size or sequence length.")

        # 详细的计算日志
        print(f"Pool allocation: num_blocks={num_blocks}, num_layers={num_layers}")
        print(f"tokens_per_block={self.tokens_per_block}, cell_size={self.cell_size}")
        
        total_bytes = int(num_blocks * self.block_mem_size * num_layers)
        print(f"Total pool size: {total_bytes} bytes "
            f"({total_bytes / (1024*1024):.2f} MB)")
        
        # 检查是否会导致内存不足
        if total_bytes > 2 * 1024 * 1024 * 1024:  # 2GB
            print(f"WARNING: Large pool allocation: {total_bytes / (1024*1024*1024):.2f} GB")
        
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        primary = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        
        # 检查实际分配的内存
        print(f"Allocated tensor: shape={primary.shape}, device={primary.device}, "
            f"dtype={primary.dtype}")
        print(f"Tensor data pointer: {primary.data_ptr()}")
        
        self._backing_tensors = [primary]

        pool = {
            "primary_tensor": primary,
            "secondary_tensor": None,
            "num_layers": num_layers,
            "num_blocks": num_blocks,
            "layer_indices": list(range(num_layers)),
            "alloc_map": {},  # request_id -> list of allocated global block indices
        }
        self.pools = [pool]
        self.num_pools = 1

        # build layer->pool mapping (cpu int32 (pool_idx, layer_idx_in_pool))
        mapping = torch.zeros((num_layers, 2), dtype=torch.int32, device="cpu")
        for li in range(num_layers):
            mapping[li, 0] = 0  # pool 0
            mapping[li, 1] = li  # layer index within pool
        self.layer_to_pool_tensor = mapping
        # not registered via alloc_kv_cache
        self._registered_kv = False

    def release_pools(self):
        # release references so memory can be freed
        self._backing_tensors.clear()
        self.pools = []
        self.num_pools = 0
        self.layer_to_pool_tensor = torch.empty((0, 2), dtype=torch.int32, device="cpu")

    def get_block_pool_pointers(self) -> torch.Tensor:
        """
        Return cpu int64 tensor shape (num_pools, 2) with primary/secondary addresses.
        Primary is device pointer (data_ptr) of CUDA tensor; secondary set to 0 in PoC.
        """
        out = torch.zeros((self.num_pools, 2), dtype=torch.int64, device="cpu")
        print(f"get_block_pool_pointers: num_pools={len(self.pools)}")
        for i, p in enumerate(self.pools):
            prim = p.get("primary_tensor", None)
            sec = p.get("secondary_tensor", None)
            # Prefer a stored base pointer (from storage) to avoid per-layer view issues.
            base_ptr = p.get("primary_base_ptr", None)
            # print("**********primary_base_ptr:", base_ptr," prim:", prim)
            if base_ptr is not None:
                print(f"  pool {i}: primary_base_ptr={base_ptr}")
                out[i, 0] = int(base_ptr)
            else:
                if prim is not None:
                    print(f"  pool {i}: primary_tensor storage data_ptr={prim.storage().data_ptr()}")
                else:
                    print(f"  pool {i}: primary_tensor is None")
                out[i, 0] = int(prim.storage().data_ptr()) if prim is not None else 0
            out[i, 1] = int(sec.storage().data_ptr()) if (sec is not None and hasattr(sec, "storage")) else 0
        return out

    def get_block_scale_pool_pointers(self) -> torch.Tensor:
        # PoC: no scale pools
        return torch.empty((0,), dtype=torch.int64, device="cpu")

    def get_layer_to_pool_mapping(self) -> torch.Tensor:
        return self.layer_to_pool_tensor if self.layer_to_pool_tensor is not None else torch.empty((0,2), dtype=torch.int32, device="cpu")

    def add_sequence(self, request_id: int, input_length: int, beamWidth: int, request_obj=None):
        # 计算实际需要的块数
        need_blocks = (input_length + self.tokens_per_block - 1) // self.tokens_per_block
        
        print(f"add_sequence: request_id={request_id}, input_length={input_length}, "
            f"tokens_per_block={self.tokens_per_block}, need_blocks={need_blocks}")
        
        # 检查是否有足够的块
        available_blocks = self.available_size()
        if need_blocks > available_blocks:
            print(f"ERROR: Not enough blocks. Need {need_blocks}, available {available_blocks}")
            raise RuntimeError("KV allocation failed: no blocks available")
        
        alloced = self.alloc(need_blocks)
        if alloced is None:
            print(f"ERROR: alloc() returned None for {need_blocks} blocks")
            raise RuntimeError("KV allocation failed: no blocks available")
        
        print(f"Allocated blocks for request {request_id}: {alloced}")
        
        # 存储beam宽度信息
        if not hasattr(self, 'request_beam_widths'):
            self.request_beam_widths = {}
        self.request_beam_widths[request_id] = beamWidth
        
        self.request_to_block_ids[request_id] = alloced
        self.pools[0]["alloc_map"][request_id] = alloced

    def add_token(self, request_id: int):
        """
        Allocate one more block for request when it grows.
        """
        alloced = self.alloc(1)
        if alloced is None:
            raise RuntimeError("KV allocation failed for add_token")
        prev = self.request_to_block_ids.get(request_id, [])
        prev.extend(alloced)
        self.request_to_block_ids[request_id] = prev
        self.pools[0]["alloc_map"][request_id] = prev

    @synchronized
    def remove_sequence(self, request_id: int, request: object = None, pin_on_release: bool = False):
        """
        Remove sequence bookkeeping and free its allocated blocks.
        Safe to call even if request_id is unknown.
        """
        # Pop from request mapping
        blocks = self.request_to_block_ids.pop(request_id, None)
        # Remove from pool alloc maps
        for pool in self.pools:
            if request_id in pool.get("alloc_map", {}):
                pool["alloc_map"].pop(request_id, None)
        # Free the blocks back to allocator
        if blocks:
            try:
                self.free(blocks)
            except Exception as e:
                logger.error(f"Error freeing blocks for request {request_id}: {e}")
        # nothing to return

    def get_cache_block_ids(self, request_id: int, window_size: int):
        bk = self.request_to_block_ids.get(request_id, [])
        # return nested list [[block_ids_per_window]] for compatibility
        return [bk]

    def get_batch_cache_block_ids(self, request_ids: list[int], window_size: int):
        return [[self.request_to_block_ids.get(rid, [])] for rid in request_ids]

    def copy_block_offsets(self, output: torch.Tensor, outputSlotOffset: int, request_id: int) -> int:
        assigned = self.request_to_block_ids.get(request_id, [])
        
        num_pools, total_slots, kvf, max_blocks = output.shape
        pool = self.pools[0]
        pool_num_layers = pool["num_layers"]
        num_blocks = pool["num_blocks"]
        block_bytes = self.tokens_per_block  # 每个块的字节数
        
        # 添加边界检查
        max_possible_index = num_blocks * pool_num_layers * self.kv_factor
        print(f"Debug: max_possible_index={max_possible_index}, num_blocks={num_blocks}, pool_num_layers={pool_num_layers}")
        
        for beam_idx in range(1): 
            for x_idx in range(kvf):
                for blk_pos, global_idx in enumerate(assigned):
                    if blk_pos >= max_blocks:
                        break
                    
                    pool_block_idx = int(global_idx % num_blocks)
                    layer_idx_in_pool = int(global_idx // num_blocks)
                    
                    # 添加边界检查
                    if pool_block_idx >= num_blocks:
                        print(f"ERROR: pool_block_idx {pool_block_idx} >= num_blocks {num_blocks}")
                        continue
                    if layer_idx_in_pool >= pool_num_layers:
                        print(f"ERROR: layer_idx_in_pool {layer_idx_in_pool} >= pool_num_layers {pool_num_layers}")
                        continue
                    
                    underlying = int(pool_block_idx * (pool_num_layers * self.kv_factor) + 
                                layer_idx_in_pool * self.kv_factor + x_idx)*block_bytes
                    
                    # 最终边界检查
                    if underlying >= max_possible_index:
                        print(f"ERROR: underlying index {underlying} >= max_possible_index {max_possible_index}")
                        continue
                    
                    slot_idx = outputSlotOffset + beam_idx
                    if slot_idx < total_slots:
                        output[0, slot_idx, x_idx, blk_pos] = underlying
        
        return min(len(assigned), max_blocks)        
    
    def copy_batch_block_offsets(self, output: torch.Tensor, requestIds: list[int], beamWidth: int, offset: int):
        for b_idx, rid in enumerate(requestIds):
            slot_base = b_idx * beamWidth + offset
            self.copy_block_offsets(output, slot_base, rid)

            
    @synchronized
    def get_kv_cache_stats(self) -> 'KvCacheStats':
        """
        Return a KvCacheStats snapshot describing current allocation/usage.
        This provides minimal but useful metrics for integration with TRT-LLM.
        """
        stats = KvCacheStats()
        # total configured blocks
        stats.max_num_blocks = getattr(self, "num_blocks", 0)
        # currently free blocks (approx)
        try:
            stats.free_num_blocks = int(self.available_size())
        except Exception:
            stats.free_num_blocks = 0
        # currently used/allocated blocks
        try:
            stats.used_num_blocks = int(self._get_num_alloced_blocks())
        except Exception:
            stats.used_num_blocks = 0
        # tokens per block if present
        stats.toks_per_block = int(getattr(self, "tokens_per_block", 0))
        # allocation counters (best-effort, detailed counters not tracked here)
        stats.alloc_total_blocks = stats.used_num_blocks
        stats.alloc_new_blocks = 0
        stats.reused_blocks = 0
        stats.missed_blocks = 0
        # hit rate not tracked at this layer
        stats.cache_hit_rate = 0.0
        # per-window free blocks not tracked here; leave empty
        stats.num_free_blocks_per_window_size = {}
        # approximate allocated bytes
        try:
            stats.allocated_bytes = int(stats.used_num_blocks * getattr(self, "block_mem_size", 0))
        except Exception:
            stats.allocated_bytes = 0
        return stats

    def register_kv_tensors(self, kv_tensors: List[torch.Tensor]):
        """
        Register per-layer kv_tensors returned by alloc_kv_cache.
        kv_tensors: list of length num_layers, each tensor shape (num_blocks, 2, block_size) on CUDA.
        We keep references and build a single pool that uses the underlying storage base pointer.
        """
        if not kv_tensors:
            raise ValueError("register_kv_tensors requires non-empty kv_tensors list")
        # keep references to avoid GC
        self._backing_tensors = list(kv_tensors)
        # determine base pointer from first tensor's storage (works for views into contiguous buffer)
        # print("**********self._backing_tensors[0]:",self._backing_tensors[0])
        try:
            primary_base_ptr = int(self._backing_tensors[0].storage().data_ptr())
        except Exception:
            # fallback to data_ptr of tensor (less preferred)
            primary_base_ptr = int(self._backing_tensors[0].data_ptr())

        pool = {
            "primary_tensor": self._backing_tensors[0],
            "primary_base_ptr": primary_base_ptr,
            "secondary_tensor": None,
            "num_layers": self.num_layers,
            "num_blocks": self.num_blocks,
            "layer_indices": list(range(self.num_layers)),
            "alloc_map": {},
        }
        self.pools = [pool]
        self.num_pools = 1
        # build layer mapping (cpu int32)
        mapping = torch.zeros((self.num_layers, 2), dtype=torch.int32, device="cpu")
        for li in range(self.num_layers):
            mapping[li, 0] = 0
            mapping[li, 1] = li
        self.layer_to_pool_tensor = mapping
        self._registered_kv = True
        
    def validate_memory_layout(self):
        if not self.pools:
            print("ERROR: No pools allocated")
            return False
        
        pool = self.pools[0]
        num_blocks = pool["num_blocks"]
        num_layers = pool["num_layers"]
        
        # 检查全局索引范围
        max_global_index = num_blocks * num_layers - 1
        for request_id, blocks in self.request_to_block_ids.items():
            for block in blocks:
                if block > max_global_index:
                    print(f"ERROR: Request {request_id} has invalid block {block}, max is {max_global_index}")
                    return False
        
        print(f"Memory layout validation passed: {num_blocks} blocks × {num_layers} layers")
        return True
    
    def check_gpu_memory(self):
        """检查GPU内存状态"""
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            print(f"GPU memory: free={free / (1024**3):.2f}GB, "
                f"total={total / (1024**3):.2f}GB, "
                f"used={(total - free) / (1024**3):.2f}GB")
            
            # 检查我们的分配是否会超出限制
            required_memory = self.num_blocks * self.block_mem_size * self.num_layers
            if required_memory > free:
                print(f"ERROR: Required {required_memory / (1024**3):.2f}GB "
                    f"but only {free / (1024**3):.2f}GB available")
                return False
        return True

class _BlockManagerShim:
    """
    Lightweight Python-side BlockManager shim for exposing pool / layer mapping
    information to callers (e.g. the C++ adapter). This is intentionally small:
    - num_pools: int
    - num_layers: int
    - num_blocks_in_pool(pool_idx) -> int
    - pool_num_layers(pool_idx) -> int
    - get_layer_to_pool_mapping() -> torch.Tensor (cpu int32 (pool_idx, layer_idx_in_pool))
    - get_pool_primary_base_ptrs() -> list[int] (primary base ptr per pool; 0 if unknown)
    """
    def __init__(self, kv: "KVCacheManagerForTRTLLM"):
        self._kv = kv

    @property
    def num_pools(self) -> int:
        return getattr(self._kv, "num_pools", 0)

    @property
    def num_layers(self) -> int:
        return getattr(self._kv, "num_layers", 0)

    def num_blocks_in_pool(self, pool_idx: int) -> int:
        try:
            return int(self._kv.pools[pool_idx].get("num_blocks", 0))
        except Exception:
            return 0

    def pool_num_layers(self, pool_idx: int) -> int:
        try:
            return int(self._kv.pools[pool_idx].get("num_layers", 0))
        except Exception:
            return 0

    def get_layer_to_pool_mapping(self) -> torch.Tensor:
        # return cpu int32 tensor of shape (num_layers, 2) or empty tensor
        if getattr(self._kv, "layer_to_pool_tensor", None) is None:
            return torch.empty((0, 2), dtype=torch.int32, device="cpu")
        return self._kv.layer_to_pool_tensor

    def get_pool_primary_base_ptrs(self) -> list[int]:
        out = []
        for p in getattr(self._kv, "pools", []):
            base_ptr = p.get("primary_base_ptr", None)
            if base_ptr is not None:
                out.append(int(base_ptr))
            else:
                prim = p.get("primary_tensor", None)
                try:
                    if prim is not None and hasattr(prim, "storage"):
                        out.append(int(prim.storage().data_ptr()))
                    elif prim is not None and hasattr(prim, "data_ptr"):
                        out.append(int(prim.data_ptr()))
                    else:
                        out.append(0)
                except Exception:
                    out.append(0)
        return out

    def get_pool_secondary_base_ptrs(self) -> list[int]:
        out = []
        for p in getattr(self._kv, "pools", []):
            sec = p.get("secondary_tensor", None)
            try:
                if sec is not None and hasattr(sec, "storage"):
                    out.append(int(sec.storage().data_ptr()))
                elif sec is not None and hasattr(sec, "data_ptr"):
                    out.append(int(sec.data_ptr()))
                else:
                    out.append(0)
            except Exception:
                out.append(0)
        return out

# Attach a Python-accessible BlockManager to KVCacheManagerForTRTLLM
def _kvcachemanager_get_block_manager(self) -> _BlockManagerShim:
    """
    Return a lightweight BlockManager shim exposing pool/layer mapping and base
    pointers. Intended for use by the pybind adapter (PyKVCacheAdapter) which
    can accept a Python object and extract needed info if direct C++ casting
    is not possible.
    """
    return _BlockManagerShim(self)

import importlib

def _kvcachemanager_get_block_manager(self):
    """
    Return a pybind-wrapped std::shared_ptr<BlockManager> by calling the C++ factory.
    Falls back to returning the shim if factory is unavailable.
    """
    try:
        py_module = importlib.import_module("tensorrt_llm.batch_manager.kv_cache_manager")
        make_bm = getattr(py_module, "make_block_manager_from_shim", None)
        if make_bm is None:
            # factory not exposed — return shim for adapters that can handle it
            return _BlockManagerShim(self)
        shim = _BlockManagerShim(self)
        # pass tokens_per_block from this manager
        tokens_per_block = int(self.tokens_per_block) if hasattr(self, "tokens_per_block") else int(1)
        # call factory; returns pybind-wrapped shared_ptr<BlockManager>
        return make_bm(shim, tokens_per_block)
    except Exception:
        # On any failure, fall back to shim so existing code can still introspect
        return _BlockManagerShim(self)

# bind method to the class
KVCacheManagerForTRTLLM.get_block_manager = _kvcachemanager_get_block_manager

