"""
SparseCoordinator 性能分析测试脚本

适配 CUDA Graph 优化后的 SparseCoordinator:
- Step 1 使用 CUDA Graph replay 执行 sparse_kv_selection + aggregate_topk_to_kv_heads_gpu
- 通过控制 block_repr_pool 和 query 来控制选择结果
- 通过设置 l2_to_l1 映射表来控制 miss_rate

控制逻辑:
1. 为每个 L2 block 设置独特的 repr vector (基于 block ID)
2. 设置 query 使其选择特定的 blocks (基于与 repr 的相似度)
3. 预计算选择结果，然后设置 l2_to_l1 映射表实现目标 miss_rate

测试场景:
1. 纯 Decode 场景
2. 纯 Prefill 场景

"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity, tensorboard_trace_handler

from vllm.config import CachePolicy, CopyMethod
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.worker.sparse_coordinator import L1CacheManager, SparseCoordinator

# ============================================================
# 配置常量
# ============================================================

NUM_QUERY_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
BLOCK_SIZE = 128
NUM_LAYERS = 1
DTYPE = torch.bfloat16

K = 1024

# Decode 场景配置
DECODE_BATCH_SIZES = [1, 4]
DECODE_SEQ_LENS = [128 * K]  # 32k, 128k
SPARSE_TOPK_TOKENS = 8 * K  # 每个 query head 选择 8k tokens
SPARSE_TOPK_BLOCKS_PER_KV_HEAD = SPARSE_TOPK_TOKENS // BLOCK_SIZE  # 64 blocks
MISS_RATES = [0, 0.05, 0.10]

# Prefill 场景配置
PREFILL_BATCH_SIZE = 1
PREFILL_SEQ_LENS = [8 * K, 32 * K, 128 * K]  # 8k, 32k, 128k

# Warmup 和 重复次数
WARMUP_ITERS = 0
BENCHMARK_ITERS = 3


# ============================================================
# Mock SparseCoordinator for Precise Control (CUDA Graph Compatible)
# ============================================================


class MockSparseCoordinator(SparseCoordinator):
    """
    继承 SparseCoordinator，适配 CUDA Graph 模式。

    核心机制:
    1. 通过控制 block_repr_pool 和 query 来控制 sparse_kv_selection 的选择结果
       - 为每个 L2 block 分配独特的 repr vector
       - 设置 query 使其选择特定的 blocks
    2. 通过设置 l2_to_l1 映射表来控制 miss_rate
    3. 确保 miss 时 free_slots 不足，触发 LRU 驱逐

    注意: 不再改写 select_topk_naive，因为 CUDA Graph replay 不调用它
    """

    def __init__(
        self,
        num_decode_seqs: int,
        decode_num_existing_full_blocks: np.ndarray,
        decode_l2_block_table: torch.Tensor,
        sparse_topk_per_kv_head: int,  # 每个kv_head选择的blocks数量
        miss_rate: float,
        ensure_eviction: bool = True,  # 确保miss时触发驱逐
        **kwargs,
    ):
        # 保存参数，在父类初始化后使用
        self._num_decode_seqs = num_decode_seqs
        self._decode_num_existing_full_blocks = decode_num_existing_full_blocks
        self._decode_l2_block_table = decode_l2_block_table
        self._sparse_topk_per_kv_head = sparse_topk_per_kv_head
        self._miss_rate = miss_rate
        self._ensure_eviction = ensure_eviction

        # 先调用父类初始化
        super().__init__(**kwargs)

        # 设置 block_repr_pool 和 l2_to_l1 映射表以控制选择和 miss_rate
        self._setup_block_repr_and_miss_control()

    def _setup_block_repr_and_miss_control(self):
        """
        设置 block_repr_pool 和 l2_to_l1 映射表以控制:
        1. sparse_kv_selection 的选择结果
        2. miss_rate

        核心机制:
        - 利用 kernel 中头尾块强制选择 (+inf) 的特性
        - 为 middle blocks 设置 repr 使 logical index 小的有更高分数
        - 通过设置 l2_to_l1 映射表来控制哪些 blocks 会 miss

        Kernel 选择逻辑 (compute_block_scores_gqa_kernel):
        - Block 0 和 Block (num_history-1) 的分数被设为 +inf，必定被选择
        - Middle blocks (index 1, ..., num_history-2) 的分数 = query · repr (点积)
        - torch.topk 选择分数最高的 topk 个
        """
        num_decode = self._num_decode_seqs
        num_kv_heads = self.num_kv_heads
        topk = self._sparse_topk_per_kv_head
        miss_rate = self._miss_rate

        l1_mgr = self.l1_cache_manager
        l1_mgr._time_counter += 1
        current_time = l1_mgr._time_counter

        # ================================================================
        # Step 1: 设置 block_repr_pool
        # 对于每个 seq 的每个 logical block:
        # - 头尾块 (index 0, num_history-1): 分数已经是 +inf，repr 值不重要
        # - Middle blocks: 设置 repr 使 logical index 小的有更高分数
        # ================================================================
        num_l2_pages = self.num_l2_pages

        # 先初始化所有 repr 为 0
        for layer_idx in range(self.num_layers):
            layer_repr_offset = self.layer_repr_offsets[layer_idx]
            self.block_repr_pool_unified[
                layer_repr_offset : layer_repr_offset + num_l2_pages
            ].zero_()

        # 为每个 seq 的 L2 blocks 设置 repr
        for s in range(num_decode):
            num_history = int(self._decode_num_existing_full_blocks[s])
            if num_history == 0:
                continue

            for lb in range(num_history):
                l2_bid = int(self._decode_l2_block_table[s, lb].item())

                if lb == 0 or lb == num_history - 1:
                    # 头尾块分数已经是 +inf，repr 值不重要，设为 1
                    repr_value = 1.0
                else:
                    # Middle block: 让 logical index 小的有更高分数
                    # lb=1 分数最高，lb=num_history-2 分数最低
                    # 这样 topk 会优先选择 index 1, 2, ..., topk-2
                    repr_value = float(num_history - 1 - lb) / num_history

                # 设置所有 layers 和所有 kv_heads 的 repr
                for layer_idx in range(self.num_layers):
                    layer_repr_offset = self.layer_repr_offsets[layer_idx]
                    repr_vec = torch.full(
                        (self.num_kv_heads, self.head_dim),
                        repr_value,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                    )
                    self.block_repr_pool_unified[layer_repr_offset + l2_bid].copy_(
                        repr_vec
                    )

        # ================================================================
        # Step 2: 预计算选择结果
        # 每个 query head 的选择:
        # - 如果 num_history <= topk: 选择所有 blocks (index 0, 1, ..., num_history-1)
        # - 如果 num_history > topk: 选择 index 0, 1, 2, ..., topk-2, num_history-1
        #   (头块 + 中间 topk-2 个 + 尾块)
        # ================================================================
        all_selections = {}  # {(s, k, t): l2_bid}

        for s in range(num_decode):
            num_history = int(self._decode_num_existing_full_blocks[s])
            if num_history == 0:
                continue

            if num_history <= topk:
                # 选择所有 logical blocks
                selected_lbs = list(range(num_history))
            else:
                # 选择: 0 (头) + 1, 2, ..., topk-2 (中间) + num_history-1 (尾)
                # = 总共 topk 个
                selected_lbs = list(range(topk - 1)) + [num_history - 1]

            for t, lb in enumerate(selected_lbs):
                l2_bid = int(self._decode_l2_block_table[s, lb].item())

                # 每个 kv_head 都选择相同的 blocks（所有 q_heads 选择相同）
                for k in range(num_kv_heads):
                    all_selections[(s, k, t)] = l2_bid

        # ================================================================
        # Step 3: 设置 l2_to_l1 映射表控制 miss_rate
        # 对于应该 hit 的 blocks，预填充到 L1
        # ================================================================
        total_selections = len(all_selections)
        num_miss = int(total_selections * miss_rate)

        # 记录哪些选择应该 miss
        self._miss_set = set()
        if num_miss > 0:
            np.random.seed(123)
            miss_indices = set(
                np.random.choice(total_selections, num_miss, replace=False)
            )
            for idx, key in enumerate(all_selections.keys()):
                if idx in miss_indices:
                    self._miss_set.add(key)

        # 对于不在 miss_set 中的选择，预填充到 L1
        for (s, k, t), l2_bid in all_selections.items():
            if (s, k, t) not in self._miss_set:
                # 分配 L1 slot
                if len(l1_mgr.free_list) > 0:
                    slot = l1_mgr.free_list.pop()
                    # 设置映射: layer 0 (因为 pre_process 从 layer 0 开始)
                    l1_mgr.l2_to_l1[0, k, l2_bid] = slot
                    l1_mgr.l1_to_l2[slot] = [0, k, l2_bid]
                    l1_mgr.l1_state[slot] = L1CacheManager.CACHED
                    l1_mgr.lru_time[slot] = current_time

        # ================================================================
        # Step 4: 确保 free_slots 不足以触发驱逐（如果 miss_rate > 0）
        # ================================================================
        if self._ensure_eviction and num_miss > 0:
            filling_slots_needed = num_decode * num_kv_heads
            extra_blocks_to_fill = len(l1_mgr.free_list) - filling_slots_needed

            if extra_blocks_to_fill > 0:
                fake_l2_bid = -1
                for _ in range(extra_blocks_to_fill):
                    if len(l1_mgr.free_list) <= filling_slots_needed:
                        break
                    slot = l1_mgr.free_list.pop()
                    l1_mgr.l1_to_l2[slot] = [-1, -1, fake_l2_bid]
                    l1_mgr.l1_state[slot] = L1CacheManager.CACHED
                    l1_mgr.lru_time[slot] = current_time - 10000

        # 记录统计信息
        self._total_selections = total_selections
        self._expected_miss = num_miss
        self._free_slots_after_setup = len(l1_mgr.free_list)

    def get_setup_info(self) -> dict:
        """返回 setup 后的统计信息"""
        return {
            "total_selections": self._total_selections,
            "expected_miss": self._expected_miss,
            "free_slots": self._free_slots_after_setup,
            "topk_per_kv_head": self._sparse_topk_per_kv_head,
        }

    def generate_controlled_query(self, num_tokens: int) -> torch.Tensor:
        """
        生成控制的 query tensor，使其选择预期的 blocks。

        由于 block_repr 按 block_id 编码（block_id 越小点积越大），
        我们设置 query 为全 1 向量，这样点积 = sum(repr) ∝ block_id。

        结果: block_id 小的 blocks 会被优先选择。
        """
        query = torch.ones(
            num_tokens,
            self.num_query_heads,
            self.head_dim,
            dtype=self.kv_cache_dtype,
            device=self.device,
        )
        return query


# ============================================================
# 配置数据类
# ============================================================
@dataclass
class SparseCoordinatorConfig:
    use_cuda_graph: bool
    copy_method: CopyMethod
    cache_policy: CachePolicy


@dataclass
class DecodeConfig:
    batch_size: int
    seq_len: int
    miss_rate: float
    sparse_topk_per_kv_head: int


@dataclass
class PrefillConfig:
    batch_size: int
    seq_len: int


@dataclass
class BenchmarkResult:
    pre_process_ms: float
    post_process_ms: float
    total_ms: float
    swap_in_blocks: int
    swap_out_blocks: int
    num_miss: int
    num_selected: int


# ============================================================
# Metadata 构造函数
# ============================================================


def build_decode_metadata(
    device: torch.device,
    block_size: int,
    decode_seq_lens: List[int],
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_seq_len: Optional[
        int
    ] = None,  # 可选: 指定最大 seq_len，用于预分配 block_table 列数
) -> Tuple[FlashAttentionMetadata, dict]:
    """构建 decode 场景的 FlashAttentionMetadata。

    Args:
        max_seq_len: 如果指定，block_table 列数将基于此值计算（用于匹配 SparseCoordinator.buffer）
    """
    num_decode = len(decode_seq_lens)
    seq_lens_np = np.array(decode_seq_lens, dtype=np.int32)

    # query_start_loc
    qsl = [0]
    for _ in range(num_decode):
        qsl.append(qsl[-1] + 1)
    qsl_np = np.array(qsl, dtype=np.int32)
    num_actual_tokens = num_decode

    # num_existing_full_blocks
    nefb = [(sl - 1) // block_size for sl in decode_seq_lens]
    nefb_np = np.array(nefb, dtype=np.int32)

    # num_blocks per seq
    nb_np = np.ceil(np.array(decode_seq_lens) / block_size).astype(np.int32)

    # block_table 列数:
    # - 如果指定了 max_seq_len，使用 ceil(max_seq_len / block_size)
    # - 否则使用当前 batch 的实际最大值
    if max_seq_len is not None:
        max_blocks = (max_seq_len + block_size - 1) // block_size
    else:
        max_blocks = int(nb_np.max()) if num_decode > 0 else 1

    # block_table
    bt_np = np.full((num_decode, max_blocks), -1, dtype=np.int32)
    next_l2_block = 0
    for s in range(num_decode):
        n = int(nb_np[s])
        bt_np[s, :n] = np.arange(next_l2_block, next_l2_block + n, dtype=np.int32)
        next_l2_block += n
    num_l2_pages = next_l2_block

    # slot_mapping
    sm_np = np.zeros(num_actual_tokens, dtype=np.int64)
    for s in range(num_decode):
        pos = decode_seq_lens[s] - 1
        bidx = pos // block_size
        off = pos % block_size
        sm_np[s] = int(bt_np[s, bidx]) * block_size + off

    in_block_offset_np = sm_np % block_size

    metadata = FlashAttentionMetadata(
        num_actual_tokens=num_actual_tokens,
        max_query_len=1,
        num_seqs=num_decode,
        query_start_loc=torch.from_numpy(qsl_np).to(device, non_blocking=True),
        query_start_loc_cpu=torch.from_numpy(qsl_np.copy()),
        query_start_loc_np=qsl_np,
        max_seq_len=max(decode_seq_lens) if decode_seq_lens else 0,
        seq_lens=torch.from_numpy(seq_lens_np).to(device, non_blocking=True),
        seq_lens_cpu=torch.from_numpy(seq_lens_np.copy()),
        seq_lens_np=seq_lens_np,
        block_table=torch.from_numpy(bt_np).to(device, non_blocking=True),
        block_table_cpu=torch.from_numpy(bt_np.copy()),
        block_table_np=bt_np,
        slot_mapping=torch.from_numpy(sm_np).to(device, non_blocking=True),
        slot_mapping_cpu=torch.from_numpy(sm_np.copy()),
        slot_mapping_np=sm_np,
        in_block_offset_np=in_block_offset_np,
        num_decode_seqs=num_decode,
        max_num_existing_full_blocks=int(nefb_np.max()) if num_decode > 0 else 0,
        num_existing_full_blocks=torch.from_numpy(nefb_np).to(
            device, non_blocking=True
        ),
        num_existing_full_blocks_cpu=torch.from_numpy(nefb_np.copy()),
        num_existing_full_blocks_np=nefb_np,
        num_blocks=torch.from_numpy(nb_np).to(device, non_blocking=True),
        num_blocks_cpu=torch.from_numpy(nb_np.copy()),
        num_blocks_np=nb_np,
    )

    info = {
        "num_decode": num_decode,
        "num_l2_pages": num_l2_pages,
        "block_table_np": bt_np,
        "seq_lens_np": seq_lens_np,
        "nefb_np": nefb_np,
        "nb_np": nb_np,
        "max_blocks": max_blocks,
    }

    return metadata, info


def build_prefill_metadata(
    device: torch.device,
    block_size: int,
    prefill_seq_lens: List[int],
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> Tuple[FlashAttentionMetadata, dict]:
    """构建 prefill 场景的 FlashAttentionMetadata。"""
    num_prefill = len(prefill_seq_lens)
    seq_lens_np = np.array(prefill_seq_lens, dtype=np.int32)

    qsl = [0]
    for sl in prefill_seq_lens:
        qsl.append(qsl[-1] + sl)
    qsl_np = np.array(qsl, dtype=np.int32)
    num_actual_tokens = int(qsl_np[-1])

    nefb_np = np.zeros(num_prefill, dtype=np.int32)
    nb_np = np.ceil(np.array(prefill_seq_lens) / block_size).astype(np.int32)
    max_blocks = int(nb_np.max()) if num_prefill > 0 else 1

    bt_np = np.full((num_prefill, max_blocks), -1, dtype=np.int32)
    next_l2_block = 0
    for s in range(num_prefill):
        n = int(nb_np[s])
        bt_np[s, :n] = np.arange(next_l2_block, next_l2_block + n, dtype=np.int32)
        next_l2_block += n
    num_l2_pages = next_l2_block

    sm_np = np.zeros(num_actual_tokens, dtype=np.int64)
    token_idx = 0
    for s, sl in enumerate(prefill_seq_lens):
        for pos in range(sl):
            bidx = pos // block_size
            off = pos % block_size
            sm_np[token_idx] = int(bt_np[s, bidx]) * block_size + off
            token_idx += 1

    in_block_offset_np = sm_np % block_size

    metadata = FlashAttentionMetadata(
        num_actual_tokens=num_actual_tokens,
        max_query_len=max(prefill_seq_lens) if prefill_seq_lens else 0,
        num_seqs=num_prefill,
        query_start_loc=torch.from_numpy(qsl_np).to(device, non_blocking=True),
        query_start_loc_cpu=torch.from_numpy(qsl_np.copy()),
        query_start_loc_np=qsl_np,
        max_seq_len=max(prefill_seq_lens) if prefill_seq_lens else 0,
        seq_lens=torch.from_numpy(seq_lens_np).to(device, non_blocking=True),
        seq_lens_cpu=torch.from_numpy(seq_lens_np.copy()),
        seq_lens_np=seq_lens_np,
        block_table=torch.from_numpy(bt_np).to(device, non_blocking=True),
        block_table_cpu=torch.from_numpy(bt_np.copy()),
        block_table_np=bt_np,
        slot_mapping=torch.from_numpy(sm_np).to(device, non_blocking=True),
        slot_mapping_cpu=torch.from_numpy(sm_np.copy()),
        slot_mapping_np=sm_np,
        in_block_offset_np=in_block_offset_np,
        num_decode_seqs=0,
        max_num_existing_full_blocks=0,
        num_existing_full_blocks=torch.from_numpy(nefb_np).to(
            device, non_blocking=True
        ),
        num_existing_full_blocks_cpu=torch.from_numpy(nefb_np.copy()),
        num_existing_full_blocks_np=nefb_np,
        num_blocks=torch.from_numpy(nb_np).to(device, non_blocking=True),
        num_blocks_cpu=torch.from_numpy(nb_np.copy()),
        num_blocks_np=nb_np,
    )

    info = {
        "num_prefill": num_prefill,
        "num_l2_pages": num_l2_pages,
        "block_table_np": bt_np,
        "seq_lens_np": seq_lens_np,
        "nefb_np": nefb_np,
        "nb_np": nb_np,
        "max_blocks": max_blocks,
    }

    return metadata, info


# ============================================================
# Mock Coordinator 创建函数
# ============================================================


def create_mock_coordinator(
    device: torch.device,
    num_l1_slots: int,
    num_l2_pages: int,
    num_decode_seqs: int,
    decode_num_existing_full_blocks: np.ndarray,
    decode_l2_block_table: torch.Tensor,
    sparse_topk_per_kv_head: int,
    miss_rate: float,
    ensure_eviction: bool = True,
    debug_verbose: bool = False,
    use_cuda_graph: bool = True,
    copy_method: CopyMethod = CopyMethod.GATHER_SCATTER,
    cache_policy: CachePolicy = CachePolicy.LRU,
) -> MockSparseCoordinator:
    """创建 MockSparseCoordinator 实例。"""
    l1_k_cache = torch.zeros(
        num_l1_slots, BLOCK_SIZE, 1, HEAD_DIM, dtype=DTYPE, device=device
    )
    l1_v_cache = torch.zeros_like(l1_k_cache)

    l2_k_cache = torch.zeros(
        NUM_KV_HEADS,
        num_l2_pages,
        BLOCK_SIZE,
        1,
        HEAD_DIM,
        dtype=DTYPE,
        device="cpu",
        pin_memory=True,
    )
    l2_v_cache = torch.zeros_like(l2_k_cache, device="cpu", pin_memory=True)

    coordinator = MockSparseCoordinator(
        # MockSparseCoordinator 特有参数
        num_decode_seqs=num_decode_seqs,
        decode_num_existing_full_blocks=decode_num_existing_full_blocks,
        decode_l2_block_table=decode_l2_block_table,
        sparse_topk_per_kv_head=sparse_topk_per_kv_head,
        miss_rate=miss_rate,
        ensure_eviction=ensure_eviction,
        # SparseCoordinator 基类参数
        device=device,
        kv_cache_dtype=DTYPE,
        l1_k_cache=l1_k_cache,
        l1_v_cache=l1_v_cache,
        l2_k_cache_list=[l2_k_cache] * NUM_LAYERS,
        l2_v_cache_list=[l2_v_cache] * NUM_LAYERS,
        num_l1_slots=num_l1_slots,
        num_l2_pages=num_l2_pages,
        num_layers=NUM_LAYERS,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        block_size=BLOCK_SIZE,
        max_batch_size=max(num_decode_seqs, 8),
        max_num_batch_tokens=128 * 1024,
        max_seq_len=128 * 1024,
        sparse_topk=SPARSE_TOPK_TOKENS,
        copy_method=copy_method,
        cache_policy=cache_policy,
        debug_verbose=debug_verbose,
        use_cuda_graph=use_cuda_graph,
    )

    return coordinator


# ============================================================
# 性能测试函数
# ============================================================


def benchmark_decode(
    device: torch.device,
    config: DecodeConfig,
    coordinator_config: SparseCoordinatorConfig,
    warmup_iters: int = WARMUP_ITERS,
    benchmark_iters: int = BENCHMARK_ITERS,
    verbose: bool = True,
    profiler_path: Optional[str] = None,
) -> BenchmarkResult:
    """对 decode 场景进行性能测试。

    Args:
        coordinator_config: SparseCoordinator 配置
        profiler_path: 如果提供，将使用 PyTorch Profiler 捕获 trace 并保存到该路径
    """
    batch_size = config.batch_size
    seq_len = config.seq_len
    miss_rate = config.miss_rate
    sparse_topk_per_kv_head = config.sparse_topk_per_kv_head

    use_cuda_graph = coordinator_config.use_cuda_graph
    copy_method = coordinator_config.copy_method
    cache_policy = coordinator_config.cache_policy

    decode_seq_lens = [seq_len] * batch_size

    # 传入 max_seq_len 以确保 block_table 列数与 SparseCoordinator.buffer 匹配
    metadata, info = build_decode_metadata(
        device=device,
        block_size=BLOCK_SIZE,
        decode_seq_lens=decode_seq_lens,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        max_seq_len=128 * 1024,  # 与 create_mock_coordinator 中的 max_seq_len 一致
    )

    num_l2_pages = info["num_l2_pages"]

    # 计算 L1 slots 数量
    # 需要容纳: 选中的blocks + filling blocks
    total_selected = batch_size * NUM_KV_HEADS * sparse_topk_per_kv_head
    filling_slots = batch_size * NUM_KV_HEADS

    # 为了触发驱逐，故意减少 L1 容量
    if miss_rate > 0:
        # L1 容量 = 选中的blocks(非miss) + filling + 少量余量
        non_miss_slots = int(total_selected * (1 - miss_rate))
        num_l1_slots = non_miss_slots + filling_slots + 100
    else:
        num_l1_slots = total_selected + filling_slots + 1024

    num_l1_slots = max(num_l1_slots, 1024)

    decode_l2_block_table = metadata.block_table

    coordinator = create_mock_coordinator(
        device=device,
        num_l1_slots=num_l1_slots,
        num_l2_pages=num_l2_pages,
        num_decode_seqs=batch_size,
        decode_num_existing_full_blocks=info["nefb_np"],
        decode_l2_block_table=decode_l2_block_table,
        sparse_topk_per_kv_head=sparse_topk_per_kv_head,
        miss_rate=miss_rate,
        ensure_eviction=True,
        use_cuda_graph=use_cuda_graph,
        copy_method=copy_method,
        cache_policy=cache_policy,
        debug_verbose=verbose,
    )

    if verbose:
        setup_info = coordinator.get_setup_info()
        print(f"Mock coordinator setup:")
        print(f"  sparse_topk_per_kv_head: {setup_info['topk_per_kv_head']}")
        print(f"  total_selections: {setup_info['total_selections']}")
        print(f"  expected_miss: {setup_info['expected_miss']}")
        print(f"  free_slots: {setup_info['free_slots']}")
        print(f"  L1 slots total: {num_l1_slots}")

    num_tokens = metadata.num_actual_tokens
    # 使用控制的 query，使其选择预期的 blocks
    query = coordinator.generate_controlled_query(num_tokens)
    key = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE, device=device)
    value = torch.randn_like(key)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    pre_process_event = torch.cuda.Event(enable_timing=True)

    # Warmup
    for _ in range(warmup_iters):
        coordinator = create_mock_coordinator(
            device=device,
            num_l1_slots=num_l1_slots,
            num_l2_pages=num_l2_pages,
            num_decode_seqs=batch_size,
            decode_num_existing_full_blocks=info["nefb_np"],
            decode_l2_block_table=decode_l2_block_table,
            sparse_topk_per_kv_head=sparse_topk_per_kv_head,
            miss_rate=miss_rate,
            ensure_eviction=True,
            use_cuda_graph=use_cuda_graph,
            copy_method=copy_method,
            cache_policy=cache_policy,
            debug_verbose=verbose,
        )

        prefill_meta, decode_meta, swap_in_event, stream = coordinator.pre_process(
            layer_idx=0,
            query=query,
            key=key,
            value=value,
            attn_metadata=metadata,
        )
        swap_in_event.wait(stream)
        swap_out_event = coordinator.post_process()

    torch.cuda.synchronize()

    # Benchmark (with optional profiler)
    pre_process_times = []
    post_process_times = []
    total_times = []
    swap_in_blocks_list = []
    swap_out_blocks_list = []

    for i in range(benchmark_iters):
        # 创建 coordinator (不在 profiler 范围内)
        coordinator = create_mock_coordinator(
            device=device,
            num_l1_slots=num_l1_slots,
            num_l2_pages=num_l2_pages,
            num_decode_seqs=batch_size,
            decode_num_existing_full_blocks=info["nefb_np"],
            decode_l2_block_table=decode_l2_block_table,
            sparse_topk_per_kv_head=sparse_topk_per_kv_head,
            miss_rate=miss_rate,
            ensure_eviction=True,
            use_cuda_graph=use_cuda_graph,
            copy_method=copy_method,
            cache_policy=cache_policy,
            debug_verbose=verbose,
        )

        torch.cuda.synchronize()

        # 只对 pre_process 和 post_process 启用 profiler
        # 注意: profiler 会引入显著开销，因此:
        # 1. 只在第一次迭代启用 profiler
        # 2. 不将 profiler 启用迭代的时间计入 benchmark 结果
        if profiler_path and i == 0:
            # PyTorch Profiler 配置选项:
            # - activities: 捕获 CPU 和 CUDA 活动
            # - record_shapes: 记录张量形状，有助于理解内存使用
            # - profile_memory: 记录内存分配/释放事件
            # - with_stack: 记录 Python 调用栈
            # - with_flops: 估算 FLOPS (对 matmul 等操作有效)
            # - experimental_config: 实验性选项
            #   - verbose: 详细输出
            #   - enable_cuda_sync_events: 记录 CUDA 同步事件
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
                with_flops=True,
                experimental_config=torch._C._profiler._ExperimentalConfig(
                    verbose=True,
                    enable_cuda_sync_events=True,
                ),
                on_trace_ready=tensorboard_trace_handler(profiler_path),
            ) as prof:
                prefill_meta, decode_meta, swap_in_event, stream = (
                    coordinator.pre_process(
                        layer_idx=0,
                        query=query,
                        key=key,
                        value=value,
                        attn_metadata=metadata,
                    )
                )
                swap_in_event.wait(stream)
                coordinator.record_flash_attn_done()
                swap_out_event = coordinator.post_process()
                # post_process() 在 kv_swap_out_stream 上执行 swap-out 和 kv_repr_gen
                # 需要等待 swap_out_event 完成后再记录 end_event
                swap_out_event.wait(stream)
                torch.cuda.synchronize()

            # 注意: profiler 启用迭代不计入 benchmark 结果
            # 因为 profiler 会引入显著开销（约 3-10x）
            continue

        # 正常 benchmark 迭代（无 profiler 开销）
        start_event.record()

        prefill_meta, decode_meta, swap_in_event, stream = coordinator.pre_process(
            layer_idx=0,
            query=query,
            key=key,
            value=value,
            attn_metadata=metadata,
        )
        # 等待两个 stream 都完成
        swap_in_event.wait(stream)
        coordinator.record_flash_attn_done()
        pre_process_event.record()
        swap_out_event = coordinator.post_process()
        swap_out_event.wait(stream)
        end_event.record()
        torch.cuda.synchronize()  # 必须同步后才能计算 elapsed_time

        pre_process_times.append(start_event.elapsed_time(pre_process_event))
        post_process_times.append(pre_process_event.elapsed_time(end_event))
        total_times.append(start_event.elapsed_time(end_event))

        num_swap_in = getattr(coordinator, "num_swap_in_mapping", 0)
        num_swap_out = getattr(coordinator, "num_swap_out_mapping", 0)
        swap_in_blocks_list.append(num_swap_in)
        swap_out_blocks_list.append(num_swap_out)

    avg_pre_process = np.mean(pre_process_times)
    avg_post_process = np.mean(post_process_times)
    avg_total = np.mean(total_times)

    return BenchmarkResult(
        pre_process_ms=avg_pre_process,
        post_process_ms=avg_post_process,
        total_ms=avg_total,
        swap_in_blocks=int(np.mean(swap_in_blocks_list)),
        swap_out_blocks=int(np.mean(swap_out_blocks_list)),
        num_miss=int(np.mean(swap_in_blocks_list)),
        num_selected=total_selected,
    )


def benchmark_prefill(
    device: torch.device,
    config: PrefillConfig,
    coordinator_config: SparseCoordinatorConfig,
    warmup_iters: int = WARMUP_ITERS,
    benchmark_iters: int = BENCHMARK_ITERS,
    profiler_path: Optional[str] = None,
    verbose: bool = True,
) -> BenchmarkResult:
    """对 prefill 场景进行性能测试。

    Args:
        coordinator_config: SparseCoordinator 配置
        profiler_path: 如果提供，将使用 PyTorch Profiler 捕获 trace 并保存到该路径
    """
    batch_size = config.batch_size
    seq_len = config.seq_len

    use_cuda_graph = coordinator_config.use_cuda_graph
    copy_method = coordinator_config.copy_method
    cache_policy = coordinator_config.cache_policy

    prefill_seq_lens = [seq_len] * batch_size

    metadata, info = build_prefill_metadata(
        device=device,
        block_size=BLOCK_SIZE,
        prefill_seq_lens=prefill_seq_lens,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
    )

    num_l2_pages = info["num_l2_pages"]
    num_prefill_blocks = sum(
        (sl + BLOCK_SIZE - 1) // BLOCK_SIZE for sl in prefill_seq_lens
    )
    num_l1_slots = max(num_prefill_blocks * NUM_KV_HEADS + 1024, 4096)

    def create_coordinator():
        l1_k = torch.zeros(
            num_l1_slots, BLOCK_SIZE, 1, HEAD_DIM, dtype=DTYPE, device=device
        )
        l1_v = torch.zeros_like(l1_k)
        l2_k = torch.zeros(
            NUM_KV_HEADS,
            num_l2_pages,
            BLOCK_SIZE,
            1,
            HEAD_DIM,
            dtype=DTYPE,
            device="cpu",
        )
        l2_v = torch.zeros_like(l2_k)

        return SparseCoordinator(
            device=device,
            kv_cache_dtype=DTYPE,
            l1_k_cache=l1_k,
            l1_v_cache=l1_v,
            l2_k_cache_list=[l2_k] * NUM_LAYERS,
            l2_v_cache_list=[l2_v] * NUM_LAYERS,
            num_l1_slots=num_l1_slots,
            num_l2_pages=num_l2_pages,
            num_layers=NUM_LAYERS,
            num_query_heads=NUM_QUERY_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            block_size=BLOCK_SIZE,
            max_batch_size=max(batch_size, 8),
            max_num_batch_tokens=128 * 1024,
            max_seq_len=128 * 1024,
            sparse_topk=None,
            copy_method=copy_method,
            cache_policy=cache_policy,
            debug_verbose=verbose,
            use_cuda_graph=use_cuda_graph,
        )

    coordinator = create_coordinator()

    num_tokens = metadata.num_actual_tokens
    query = torch.randn(
        num_tokens, NUM_QUERY_HEADS, HEAD_DIM, dtype=DTYPE, device=device
    )
    key = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE, device=device)
    value = torch.randn_like(key)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    pre_process_event = torch.cuda.Event(enable_timing=True)

    # Warmup
    for _ in range(warmup_iters):
        coordinator = create_coordinator()
        prefill_meta, decode_meta, swap_in_event, stream = coordinator.pre_process(
            layer_idx=0,
            query=query,
            key=key,
            value=value,
            attn_metadata=metadata,
        )
        swap_in_event.wait(stream)
        swap_out_event = coordinator.post_process()

    torch.cuda.synchronize()

    # Benchmark (with optional profiler)
    pre_process_times = []
    post_process_times = []
    total_times = []
    swap_out_blocks_list = []

    for i in range(benchmark_iters):
        coordinator = create_coordinator()

        torch.cuda.synchronize()

        # 只对 pre_process 和 post_process 启用 profiler
        # 注意: profiler 会引入显著开销，因此:
        # 1. 只在第一次迭代启用 profiler
        # 2. 不将 profiler 启用迭代的时间计入 benchmark 结果
        if profiler_path and i == 0:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
                with_flops=True,
                experimental_config=torch._C._profiler._ExperimentalConfig(
                    verbose=True,
                    enable_cuda_sync_events=True,
                ),
                on_trace_ready=tensorboard_trace_handler(profiler_path),
            ) as prof:
                prefill_meta, decode_meta, swap_in_event, stream = (
                    coordinator.pre_process(
                        layer_idx=0,
                        query=query,
                        key=key,
                        value=value,
                        attn_metadata=metadata,
                    )
                )
                swap_in_event.wait(stream)
                coordinator.record_flash_attn_done()
                swap_out_event = coordinator.post_process()
                swap_out_event.wait(stream)
                torch.cuda.synchronize()

            continue

        # 正常 benchmark 迭代（无 profiler 开销）
        start_event.record()

        prefill_meta, decode_meta, swap_in_event, stream = coordinator.pre_process(
            layer_idx=0,
            query=query,
            key=key,
            value=value,
            attn_metadata=metadata,
        )
        swap_in_event.wait(stream)
        coordinator.record_flash_attn_done()
        pre_process_event.record()
        swap_out_event = coordinator.post_process()
        swap_out_event.wait(stream)
        end_event.record()
        torch.cuda.synchronize()  # 必须同步后才能计算 elapsed_time

        pre_process_times.append(start_event.elapsed_time(pre_process_event))
        post_process_times.append(pre_process_event.elapsed_time(end_event))
        total_times.append(start_event.elapsed_time(end_event))

        num_swap_out = getattr(coordinator, "num_swap_out_mapping", 0)
        swap_out_blocks_list.append(num_swap_out)

    avg_pre_process = np.mean(pre_process_times)
    avg_post_process = np.mean(post_process_times)
    avg_total = np.mean(total_times)

    return BenchmarkResult(
        pre_process_ms=avg_pre_process,
        post_process_ms=avg_post_process,
        total_ms=avg_total,
        swap_in_blocks=0,
        swap_out_blocks=int(np.mean(swap_out_blocks_list)),
        num_miss=0,
        num_selected=0,
    )


# ============================================================
# Main 函数
# ============================================================


def main():
    parser = argparse.ArgumentParser(description="SparseCoordinator 性能分析 (Mock)")
    parser.add_argument("--decode", action="store_true", help="运行 decode 场景测试")
    parser.add_argument("--prefill", action="store_true", help="运行 prefill 场景测试")
    parser.add_argument("--all", action="store_true", help="运行所有场景测试")
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERS, help="预热迭代次数")
    parser.add_argument(
        "--iters", type=int, default=BENCHMARK_ITERS, help="基准测试迭代次数"
    )
    parser.add_argument("--verbose", action="store_true", help="详细输出")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="使用 PyTorch Profiler 捕获 trace, 保存到指定目录 (例如: ./profiler_traces)",
    )
    parser.add_argument(
        "--use-cuda-graph",
        action="store_true",
        default=True,
        help="启用 CUDA Graph (默认: True)",
    )
    parser.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="禁用 CUDA Graph",
    )
    parser.add_argument(
        "--copy-method",
        type=str,
        choices=[m.value for m in CopyMethod],
        default=CopyMethod.GATHER_SCATTER.value,
        help=f"KV Cache 拷贝方法 (默认: {CopyMethod.GATHER_SCATTER.value})",
    )
    parser.add_argument(
        "--cache-policy",
        type=str,
        choices=[p.value for p in CachePolicy],
        default=CachePolicy.LRU.value,
        help=f"L1 Cache 替换策略 (默认: {CachePolicy.LRU.value})",
    )
    args = parser.parse_args()

    # 处理 CUDA Graph 参数
    use_cuda_graph = args.use_cuda_graph and not args.no_cuda_graph

    # 解析枚举参数
    copy_method = CopyMethod(args.copy_method)
    cache_policy = CachePolicy(args.cache_policy)

    # 创建 SparseCoordinator 配置
    coordinator_config = SparseCoordinatorConfig(
        use_cuda_graph=use_cuda_graph,
        copy_method=copy_method,
        cache_policy=cache_policy,
    )

    if not args.decode and not args.prefill and not args.all:
        args.all = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("Error: 需要 CUDA 设备")
        return

    print("=" * 80)
    print("SparseCoordinator 性能分析 (Mock Coordinator)")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"NUM_QUERY_HEADS: {NUM_QUERY_HEADS}")
    print(f"NUM_KV_HEADS: {NUM_KV_HEADS}")
    print(f"HEAD_DIM: {HEAD_DIM}")
    print(f"BLOCK_SIZE: {BLOCK_SIZE}")
    print(f"SPARSE_TOPK_BLOCKS_PER_KV_HEAD: {SPARSE_TOPK_BLOCKS_PER_KV_HEAD}")
    print(f"Warmup iters: {args.warmup}")
    print(f"Benchmark iters: {args.iters}")
    print(f"Use CUDA Graph: {coordinator_config.use_cuda_graph}")
    print(f"Copy Method: {coordinator_config.copy_method.value}")
    print(f"Cache Policy: {coordinator_config.cache_policy.value}")
    print()

    # ==================== Decode 场景 ====================
    if args.decode or args.all:
        print("=" * 80)
        print("Decode 场景 (Mock Coordinator)")
        print("=" * 80)
        print(f"batch_size: {DECODE_BATCH_SIZES}")
        print(f"seq_len: {[f'{s//1024}k' for s in DECODE_SEQ_LENS]}")
        print(f"sparse_topk_per_kv_head: {SPARSE_TOPK_BLOCKS_PER_KV_HEAD}")
        print(f"miss_rate: {[f'{int(r*100)}%' for r in MISS_RATES]}")
        print()

        # 创建 profiler 输出目录
        if args.profile:
            profile_dir = Path(args.profile)
            profile_dir.mkdir(parents=True, exist_ok=True)
            print(f"Profiler traces will be saved to: {profile_dir}")
            print()

        for batch_size in DECODE_BATCH_SIZES:
            for seq_len in DECODE_SEQ_LENS:
                for miss_rate in MISS_RATES:
                    config = DecodeConfig(
                        batch_size=batch_size,
                        seq_len=seq_len,
                        miss_rate=miss_rate,
                        sparse_topk_per_kv_head=SPARSE_TOPK_BLOCKS_PER_KV_HEAD,
                    )

                    print(
                        f"batch_size={batch_size}, seq_len={seq_len//1024}k, miss_rate={int(miss_rate*100)}%"
                    )

                    # 生成 profiler 输出路径
                    profiler_path = None
                    if args.profile:
                        profiler_path = str(
                            profile_dir
                            / f"decode_bs{batch_size}_seq{seq_len//1024}k_miss{int(miss_rate*100)}"
                        )

                    result = benchmark_decode(
                        device=device,
                        config=config,
                        coordinator_config=coordinator_config,
                        warmup_iters=args.warmup,
                        benchmark_iters=args.iters,
                        verbose=args.verbose,
                        profiler_path=profiler_path,
                    )

                    print(f"  pre_process:  {result.pre_process_ms:8.3f} ms")
                    print(f"  post_process: {result.post_process_ms:8.3f} ms")
                    print(f"  total:        {result.total_ms:8.3f} ms")
                    print(f"  swap_in:      {result.swap_in_blocks} blocks")
                    print(f"  swap_out:     {result.swap_out_blocks} blocks")
                    print(f"  selected:     {result.num_selected} blocks")
                    print()

    # ==================== Prefill 场景 ====================
    if args.prefill or args.all:
        print("=" * 80)
        print("Prefill 场景")
        print("=" * 80)
        print(f"batch_size: {PREFILL_BATCH_SIZE}")
        print(f"seq_len: {[f'{s//1024}k' for s in PREFILL_SEQ_LENS]}")
        print()

        # 创建 profiler 输出目录 (如果 decode 场景还没创建)
        if args.profile and not (args.decode or args.all):
            profile_dir = Path(args.profile)
            profile_dir.mkdir(parents=True, exist_ok=True)
            print(f"Profiler traces will be saved to: {profile_dir}")
            print()

        for seq_len in PREFILL_SEQ_LENS:
            config = PrefillConfig(
                batch_size=PREFILL_BATCH_SIZE,
                seq_len=seq_len,
            )

            print(f"batch_size={PREFILL_BATCH_SIZE}, seq_len={seq_len//1024}k")

            # 生成 profiler 输出路径
            profiler_path = None
            if args.profile:
                profiler_path = str(
                    profile_dir / f"prefill_bs{PREFILL_BATCH_SIZE}_seq{seq_len//1024}k"
                )

            result = benchmark_prefill(
                device=device,
                config=config,
                coordinator_config=coordinator_config,
                warmup_iters=args.warmup,
                benchmark_iters=args.iters,
                verbose=args.verbose,
                profiler_path=profiler_path,
            )

            print(f"  pre_process:  {result.pre_process_ms:8.3f} ms")
            print(f"  post_process: {result.post_process_ms:8.3f} ms")
            print(f"  total:        {result.total_ms:8.3f} ms")
            print(f"  swap_out:     {result.swap_out_blocks} blocks")
            print()

    print("=" * 80)
    print("性能分析完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
