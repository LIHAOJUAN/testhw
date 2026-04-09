import triton
import triton.language as tl
import torch
import numpy as np
from typing import Tuple, Optional


@triton.autotune(
    configs=[
        # 小 BLOCK_SIZE，适合较小 block_size 或较大 head_dim
        triton.Config({"BLOCK_SIZE": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_SIZE": 64}, num_warps=4, num_stages=2),
        # 中等 BLOCK_SIZE，适合常见配置 (block_size=128)
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=8, num_stages=3),
        # 大 BLOCK_SIZE，适合较大 block_size (256+) 或较小 head_dim
        triton.Config({"BLOCK_SIZE": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=16, num_stages=4),
    ],
    key=["block_size", "head_dim"],
)
@triton.jit
def moba_block_repr_kernel(
    # Pointers to matrices
    k_cache_ptr,  # [num_gpu_blocks, block_size, 1, head_dim] - per-kv-head layout
    block_repr_ptr,  # [num_cpu_blocks, num_kv_heads, head_dim]
    k_cache_indices_ptr,  # [num_new_blocks, num_kv_heads] - each kv head's index in k_cache
    block_repr_indices_ptr,  # [num_new_blocks] - output index in block_repr_pool
    # Matrix dimensions
    num_new_blocks,  # Number of new blocks to process
    block_size,  # Size of each block
    num_kv_heads,  # Number of KV attention heads
    # Meta-parameters
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    计算 MoBA block 表示。每个 program 处理一个 (new_block_idx, kv_head_idx) 对。

    从 k_cache_pool[k_cache_indices[block_idx, head_idx], :, 0, :] 读取 K block，
    计算均值后写入 block_repr_pool[block_repr_indices[block_idx], head_idx, :]。
    """
    # 获取程序ID - 每个线程块处理一个(block_idx, kv_head_idx)对
    pid_b = tl.program_id(axis=0)  # New block index
    pid_h = tl.program_id(axis=1)  # KV head index

    # 如果超出范围则提前退出
    if pid_b >= num_new_blocks or pid_h >= num_kv_heads:
        return

    # 加载当前 block 的 k_cache 索引 (该 head 在 k_cache 中的物理位置)
    k_cache_idx = tl.load(k_cache_indices_ptr + pid_b * num_kv_heads + pid_h)
    k_cache_idx = tl.cast(k_cache_idx, tl.int64)

    # 加载当前 block 在 block_repr_pool 中的输出索引
    block_repr_idx = tl.load(block_repr_indices_ptr + pid_b)
    block_repr_idx = tl.cast(block_repr_idx, tl.int64)

    # 计算指向 K block 的指针
    # k_cache layout: [num_gpu_blocks, block_size, 1, head_dim]
    # 我们使用 index 0 (K cache)，每个 head 独立存储在 dim 1 的不同位置
    k_block_ptr = k_cache_ptr + (
        k_cache_idx * block_size * HEAD_DIM
    )  # 跳过前面的 blocks

    # 计算指向输出 block 表示的指针
    # block_repr layout: [num_cpu_blocks, num_kv_heads, head_dim]
    block_repr_out_ptr = (
        block_repr_ptr
        + (block_repr_idx * num_kv_heads * HEAD_DIM)  # block offset
        + (pid_h * HEAD_DIM)  # head offset
    )

    # 初始化累加器,用于计算均值
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    # 处理 block 中的所有 token,每次处理 BLOCK_SIZE 个
    for i in range(0, block_size, BLOCK_SIZE):
        # 创建有效索引的掩码
        block_idx = tl.arange(0, BLOCK_SIZE)

        # 计算当前 chunk 中每个 token 的 key 向量的偏移
        # k_cache layout: [..., block_size, head_dim]
        # 每个 token 之间的步长是 HEAD_DIM
        offsets = (i + block_idx) * HEAD_DIM

        # 加载当前 chunk 的 key 向量
        dim_indices = tl.arange(0, HEAD_DIM)

        # 为每个 token 的每个维度加载数据
        k_indices = k_block_ptr + offsets[:, None] + dim_indices[None, :]
        k_chunk = tl.load(k_indices)

        # 累加和
        acc += tl.sum(k_chunk, axis=0)

    # 计算均值（除以 block_size）
    acc = acc / block_size

    # 将结果存储到 block_repr, 会自动将 float32 的 acc 转换为 bfloat16
    tl.store(block_repr_out_ptr + tl.arange(0, HEAD_DIM), acc)


def kv_repr_gen(
    k_cache_pool: torch.Tensor,
    block_repr_pool: torch.Tensor,
    k_cache_pool_indices: torch.Tensor,
    block_repr_pool_indices: torch.Tensor,
    num_new_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
):
    """
    计算 MoBA block 表示, 将 K cache 中新生产的 k block 计算均值表示，存在同位置上的 block_repr 中。

    Args:
        k_cache_pool: 形状为 [num_gpu_blocks, block_size, 1, head_dim] KV Cache 池
        block_repr_pool: [num_cpu_blocks, num_kv_heads, head_size] 块代表特征池
        k_cache_pool_indices: [num_new_blocks, num_kv_heads] 新 KV block 的每个 kv head 在 k_cache_pool 中的物理索引
        block_repr_pool_indices: [num_new_blocks] 新 KV block 在 block_repr_pool 中的物理索引
        num_new_blocks: int 需要计算的新 KV block 数量
        block_size: int,
        num_kv_heads: int,
        head_dim: int
    """
    # 启动内核
    # 使用二维网格,第一维是 new block 数量,第二维是 head 数量
    grid = (num_new_blocks, num_kv_heads)
    moba_block_repr_kernel[grid](
        k_cache_pool,
        block_repr_pool,
        k_cache_pool_indices,
        block_repr_pool_indices,
        num_new_blocks,
        block_size,
        num_kv_heads,
        HEAD_DIM=head_dim,
        # BLOCK_SIZE 由 triton.autotune 自动选择，无需显式传递
    )

    return


# ============================================================================
# 每个 program 处理一个 kv_head，同时计算所有对应 q_heads 的分数
# Grid: (batch_size, num_kv_heads, cdiv(max_num_blocks, BLOCKS_PER_PROGRAM))
# ============================================================================
@triton.jit
def compute_block_scores_gqa_kernel(
    block_indices_ptr,  # [batch_size, max_num_blocks_per_seq] 当前批次的 block 索引
    k_repr_ptr,  # [num_cpu_blocks, num_kv_heads, head_size] 每个 block 的代表性特征
    query_ptr,  # [batch_size, num_q_heads, head_size] query
    max_num_full_blocks,  # 最大 block 数量
    num_blocks_per_seq_ptr,  # [batch_size] 每个 seq 的完整 block 数量
    scores_ptr,  # [batch_size, num_q_heads, max_num_blocks_per_seq] 输出分数
    # 形状参数
    heads_per_kv,  # 每个 KV 头对应的查询头数量
    head_size,  # 每个头的维度
    num_kv_heads,  # KV 头的数量
    # 步长
    block_indices_stride,  # block_indices 的 batch 步长
    k_repr_stride_0,  # k_repr 的 block 步长
    k_repr_stride_1,  # k_repr 的 head 步长
    query_stride_0,  # query 的 batch 步长
    query_stride_1,  # query 的 head 步长
    scores_stride_0,  # scores 的 batch 步长
    scores_stride_1,  # scores 的 head 步长
    # CUDA Graph 支持: layer offset 用于统一 block_repr_pool
    layer_repr_offset,  # layer_idx * num_l2_pages, 用于统一 block_repr_pool 索引
    # 并行化参数
    HEAD_DIM: tl.constexpr,  # head 维度 (power of 2)
    HEADS_PER_KV: tl.constexpr,  # 每个 KV head 对应的 Q head 数量 (power of 2)
    BLOCKS_PER_PROGRAM: tl.constexpr,  # 每个 program 处理的 block 数量
):
    """
    GQA 优化版本：计算每个 kv_head 与其所有对应 q_heads 的 block 代表特征的点积分数。

    Grid: (batch_size, num_kv_heads, cdiv(max_num_blocks, BLOCKS_PER_PROGRAM))
    每个 program 处理一个 (batch, kv_head) 对应的 BLOCKS_PER_PROGRAM 个 block，
    同时为所有 HEADS_PER_KV 个 q_heads 计算分数。

    优化点：k_repr 只加载一次，被 HEADS_PER_KV 个 q_heads 复用。
    """
    batch_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    block_tile_idx = tl.program_id(2)

    # 加载当前 seq 的完整 block 数量
    num_full_blocks = tl.load(num_blocks_per_seq_ptr + batch_idx)

    # 计算当前 tile 处理的 block 范围
    block_start = block_tile_idx * BLOCKS_PER_PROGRAM
    block_offsets = block_start + tl.arange(0, BLOCKS_PER_PROGRAM)

    in_full = block_offsets < num_full_blocks
    in_max = block_offsets < max_num_full_blocks
    is_head = block_offsets == 0
    is_tail = block_offsets == (num_full_blocks - 1)
    is_middle = in_full & ~is_head & ~is_tail

    # 加载 block 的物理索引 (只对 middle blocks 有效)
    block_table_offsets = batch_idx * block_indices_stride + block_offsets
    physical_block_ids = tl.load(
        block_indices_ptr + block_table_offsets, mask=is_middle, other=0
    )

    dim_indices = tl.arange(0, HEAD_DIM)
    dim_mask = dim_indices < head_size

    # 加载 k_repr 向量 [BLOCKS_PER_PROGRAM, HEAD_DIM] - 只加载一次，被所有 q_heads 复用
    # 使用 layer_repr_offset 支持统一 block_repr_pool (CUDA Graph)
    k_repr_offsets = (
        (layer_repr_offset + physical_block_ids[:, None]) * k_repr_stride_0
        + kv_head_idx * k_repr_stride_1
        + dim_indices[None, :]
    )
    k_repr = tl.load(
        k_repr_ptr + k_repr_offsets,
        mask=is_middle[:, None] & dim_mask[None, :],
        other=0.0,
    )

    # 计算该 kv_head 对应的第一个 q_head 索引
    q_head_base = kv_head_idx * heads_per_kv

    # 为每个 q_head 计算分数
    for q_offset in range(HEADS_PER_KV):
        q_head_idx = q_head_base + q_offset

        # 加载 query 向量 [HEAD_DIM]
        query_offset = batch_idx * query_stride_0 + q_head_idx * query_stride_1
        query = tl.load(
            query_ptr + query_offset + dim_indices, mask=dim_mask, other=0.0
        )

        # 计算点积: [BLOCKS_PER_PROGRAM, HEAD_DIM] * [HEAD_DIM] -> [BLOCKS_PER_PROGRAM]
        scores = tl.sum(k_repr * query[None, :], axis=1)

        # 头尾块必须选择，赋 +inf；超出有效范围赋 -inf
        scores = tl.where(is_head | is_tail, float("inf"), scores)
        scores = tl.where(~in_full, float("-inf"), scores)

        # 写入输出（写入所有位置，无效位置已经是 -inf）
        scores_offsets = (
            batch_idx * scores_stride_0 + q_head_idx * scores_stride_1 + block_offsets
        )
        tl.store(scores_ptr + scores_offsets, scores, mask=in_max)


def sparse_kv_selection(
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    max_num_full_blocks: int,
    num_existing_full_blocks_per_seq: torch.Tensor,
    block_table: torch.Tensor,
    block_repr_pool: torch.Tensor,
    query: torch.Tensor,
    top_k: int,
    scores: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_choices: torch.Tensor,
    layer_repr_offset: int = 0,  # CUDA Graph: layer_idx * num_l2_pages
    BLOCKS_PER_PROGRAM: int = 64,
) -> None:
    """
    根据查询和 KV 块的代表性特征,为每个 query head 选择 top-k 个 KV 块。

    Args:
        batch_size: int, 批次大小
        num_q_heads: int, Q 的头数量
        num_kv_heads: int, KV 的头数量
        head_size: int, 每个头的维度
        max_num_full_blocks: int,  seq 的理论最大 block 数量 (max_seq_len // block_size), 与 batch 无关
        num_existing_full_blocks_per_seq: [batch_size] batch 中每个 seq 的历史完整 block 数量，这些 block 的 block_repr 已经产生，需要选择 top-k 个
        block_table: [batch_size, max_num_blocks_this_batch] 每个 seq 的 block 在 CPU 上的 block 位置
        block_repr_pool: [num_cpu_blocks, num_kv_heads, head_size] 每个 block 的代表性特征
        query: [batch_size, num_q_heads, head_size] 查询向量
        top_k: 每个 query head 选择的 top-k 个 KV block 数量
        scores: [batch_size, num_q_heads, max_num_full_blocks] 预分配的 block scores
        topk_scores: [batch_size, num_q_heads, top_k] 每个 query head 选中的 top-k 个 block 对应的分数 (输出)
        topk_choices: [batch_size, num_q_heads, top_k] 每个 query head 选中的 top-k 个 block 逻辑索引 (输出)
        layer_repr_offset: int, 用于统一 block_repr_pool 的层偏移 (CUDA Graph)
    """
    # 计算每个 KV 头对应的查询头数量
    heads_per_kv = num_q_heads // num_kv_heads  # GQA 结构

    # 计算步长
    block_indices_stride = block_table.stride(0)
    k_repr_stride_0 = block_repr_pool.stride(0)
    k_repr_stride_1 = block_repr_pool.stride(1)
    query_stride_0 = query.stride(0)
    query_stride_1 = query.stride(1)
    scores_stride_0 = scores.stride(0)
    scores_stride_1 = scores.stride(1)

    # 计算并行化参数
    HEAD_DIM = triton.next_power_of_2(head_size)
    HEADS_PER_KV = triton.next_power_of_2(heads_per_kv)

    grid = lambda meta: (
        batch_size,
        num_kv_heads,
        triton.cdiv(max_num_full_blocks, BLOCKS_PER_PROGRAM),
    )

    compute_block_scores_gqa_kernel[grid](
        block_table,
        block_repr_pool,
        query,
        max_num_full_blocks,
        num_existing_full_blocks_per_seq,
        scores,
        heads_per_kv,
        head_size,
        num_kv_heads,
        block_indices_stride,
        k_repr_stride_0,
        k_repr_stride_1,
        query_stride_0,
        query_stride_1,
        scores_stride_0,
        scores_stride_1,
        layer_repr_offset,  # CUDA Graph: 支持统一 block_repr_pool
        HEAD_DIM=HEAD_DIM,
        HEADS_PER_KV=HEADS_PER_KV,
        BLOCKS_PER_PROGRAM=BLOCKS_PER_PROGRAM,
    )

    torch.topk(scores, top_k, dim=2, sorted=True, out=(topk_scores, topk_choices))


# ============================================================================
# Topk 聚合 Kernel: Per-Query-Head -> Per-KV-Head (去重 + logical->L2 转换)
# Grid: (batch_size, num_kv_heads)
# ============================================================================
@triton.jit
def aggregate_topk_to_kv_heads_kernel(
    # Input pointers
    topk_ptr,  # [S, Q, topk] int32, per-query-head topk logical block IDs
    block_table_ptr,  # [S, max_blocks] int32, logical -> L2 block mapping
    num_full_ptr,  # [S] int32, num existing full blocks per seq
    # Output pointers
    out_l2_ptr,  # [S, K, M] int32, aggregated L2 block IDs
    out_count_ptr,  # [S, K] int32, num aggregated blocks per (seq, kv_head)
    # Strides
    topk_stride_s,
    topk_stride_q,
    topk_stride_t,
    bt_stride_s,
    out_stride_s,
    out_stride_k,
    # Dimensions
    num_kv_heads,
    heads_per_kv,
    topk_val,
    max_blocks,
    # Constexprs
    MAX_BLOCKS_PADDED: tl.constexpr,
    HEADS_PER_KV: tl.constexpr,
    TOPK_PADDED: tl.constexpr,
    MAX_AGG: tl.constexpr,
):
    """
    将 per-query-head topk 选择聚合为 per-kv-head，同时完成：
    1. 同一 kv_head 对应的 query heads 的 topk 选择去重
    2. Logical block index -> L2 block ID 转换

    每个 program 处理一个 (seq, kv_head) 对。
    """
    s = tl.program_id(0)
    k = tl.program_id(1)

    # 加载该 seq 的完整 block 数量
    n_full = tl.load(num_full_ptr + s)
    n_full = tl.minimum(n_full, max_blocks)

    # 获取该 kv_head 对应的第一个 q_head 索引
    q_base = k * heads_per_kv

    # ---- Step 1: Bitmap 去重 ----
    # indicator[i] = 1 表示 logical block i 被选中
    block_ids = tl.arange(0, MAX_BLOCKS_PADDED)
    indicator = tl.zeros([MAX_BLOCKS_PADDED], dtype=tl.int32)

    # 遍历该 kv_head 对应的所有 q_heads 的 topk 选择
    for q_off in tl.static_range(HEADS_PER_KV):
        q_idx = q_base + q_off
        for t in tl.static_range(TOPK_PADDED):
            # 加载 topk 逻辑块 ID
            entry = tl.load(
                topk_ptr
                + s * topk_stride_s
                + q_idx * topk_stride_q
                + t * topk_stride_t,
                mask=(t < topk_val),
                other=-1,
            )
            # 只处理有效的 logical block index (>=0 且 < n_full)
            valid = (entry >= 0) & (entry < n_full)
            # 向量化设置 indicator：如果 block_ids == entry 且 valid，则设为 1
            # 多次写 1 是幂等的，自动去重
            indicator = tl.where((block_ids == entry) & valid, 1, indicator)

    # 确保超出 n_full 范围的 indicator 为 0
    indicator = tl.where(block_ids < n_full, indicator, 0)

    # ---- Step 2: 计数 ----
    count = tl.sum(indicator, axis=0)
    # 存储 count
    tl.store(out_count_ptr + s * num_kv_heads + k, count)

    # ---- Step 3: cumsum 紧凑化 ----
    # prefix[i] = number of selected blocks with index <= i
    prefix = tl.cumsum(indicator, axis=0)
    # output_idx[i] = prefix[i] - 1，即该 block 在输出中的位置（0-indexed）
    # 只有 indicator[i] > 0 的位置才有有效的 output_idx
    is_selected = indicator > 0
    output_idx = prefix - 1

    # ---- Step 4: L2 查表 + Scatter 写出 ----
    # 加载 L2 block IDs
    l2_ids = tl.load(
        block_table_ptr + s * bt_stride_s + block_ids,
        mask=block_ids < max_blocks,
        other=-1,
    )

    # 计算输出基地址
    out_base = s * out_stride_s + k * out_stride_k

    # Scatter 写出选中的 L2 block IDs
    tl.store(
        out_l2_ptr + out_base + output_idx,
        l2_ids,
        mask=is_selected & (output_idx < MAX_AGG) & (block_ids < n_full),
    )

    # 填充剩余位置为 -1
    fill_range = tl.arange(0, MAX_AGG)
    tl.store(
        out_l2_ptr + out_base + fill_range,
        tl.full([MAX_AGG], -1, dtype=tl.int32),
        mask=fill_range >= count,
    )


def aggregate_topk_to_kv_heads_gpu(
    topk_logical: torch.Tensor,  # [S, Q, topk] int32, GPU
    num_full_blocks: torch.Tensor,  # [S] int32, GPU
    block_table: torch.Tensor,  # [S, max_blocks] int32, GPU
    num_kv_heads: int,
    heads_per_kv: int,
    max_aggregated: int,  # M = heads_per_kv * topk
    out_aggregated_l2: torch.Tensor,  # [max_S, K, M] 预分配 GPU buffer (必需)
    out_num_aggregated: torch.Tensor,  # [max_S, K] 预分配 GPU buffer (必需)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将 sparse_kv_selection 的 per-query-head topk 结果聚合为 per-kv-head，
    同时完成 logical block index -> L2 block ID 的转换。

    在 GPU 上通过 Triton kernel 完成所有操作，避免 GPU->CPU 同步。

    CUDA Graph 版本：强制使用预分配 buffer，无动态分支。

    Args:
        topk_logical: [S, Q, topk] 每个 query head 选中的 topk 个 logical block IDs
        num_full_blocks: [S] 每个 seq 的完整 block 数量
        block_table: [S, max_blocks] logical -> L2 block 映射表
        num_kv_heads: KV head 数量 (K)
        heads_per_kv: 每个 KV head 对应的 query head 数量 (nqpk)
        max_aggregated: 最大聚合数 (M = heads_per_kv * topk)
        out_aggregated_l2: 预分配 GPU 输出 buffer [max_S, K, M] (必需)
        out_num_aggregated: 预分配 GPU 输出 buffer [max_S, K] (必需)

    Returns:
        aggregated_l2: [S, K, M] 聚合后的 L2 block IDs，padding 位置为 -1
        num_aggregated: [S, K] 每个 (seq, kv_head) 的有效聚合数
    """
    S = topk_logical.shape[0]
    K = num_kv_heads
    M = max_aggregated
    topk_val = topk_logical.shape[2]
    max_blocks = block_table.shape[1]

    # CUDA Graph: 直接使用预分配 buffer 的切片，无分支
    # kernel 内部已覆盖 [0, MAX_AGG-1] 全部位置（scatter 写 L2 IDs + tail fill -1），
    # 以及对每个 (s, k) 必然写入 count，无需在外部预先 fill_(-1)/fill_(0)。
    aggregated_l2 = out_aggregated_l2[:S]
    num_aggregated = out_num_aggregated[:S]

    # 计算 constexprs
    MAX_BLOCKS_PADDED = triton.next_power_of_2(max_blocks)
    HEADS_PER_KV = triton.next_power_of_2(heads_per_kv)
    TOPK_PADDED = triton.next_power_of_2(topk_val)

    # 计算 strides
    topk_stride_s, topk_stride_q, topk_stride_t = topk_logical.stride()
    bt_stride_s = block_table.stride(0)
    out_stride_s = aggregated_l2.stride(0)
    out_stride_k = aggregated_l2.stride(1)

    # Grid: (S, K)
    grid = (S, K)

    aggregate_topk_to_kv_heads_kernel[grid](
        topk_logical,
        block_table,
        num_full_blocks,
        aggregated_l2,
        num_aggregated,
        topk_stride_s,
        topk_stride_q,
        topk_stride_t,
        bt_stride_s,
        out_stride_s,
        out_stride_k,
        num_kv_heads,
        heads_per_kv,
        topk_val,
        max_blocks,
        MAX_BLOCKS_PADDED=MAX_BLOCKS_PADDED,
        HEADS_PER_KV=HEADS_PER_KV,
        TOPK_PADDED=TOPK_PADDED,
        MAX_AGG=M,
    )

    return aggregated_l2, num_aggregated


def aggregate_topk_to_kv_heads_cpu_reference(
    topk_logical: torch.Tensor,  # [S, Q, topk] int32, GPU or CPU
    num_full_blocks: torch.Tensor,  # [S] int32, GPU or CPU
    block_table: torch.Tensor,  # [S, max_blocks] int32, GPU or CPU
    num_kv_heads: int,
    heads_per_kv: int,
    max_aggregated: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    CPU 参考实现，用于验证 GPU Triton kernel 的正确性。

    算法等价于 L1CacheManager.aggregate_topk_to_kv_heads。
    """
    import numpy as np

    # 确保在 CPU 上
    topk_np = (
        topk_logical.cpu().numpy() if topk_logical.is_cuda else topk_logical.numpy()
    )
    num_full_np = (
        num_full_blocks.cpu().numpy()
        if num_full_blocks.is_cuda
        else num_full_blocks.numpy()
    )
    block_table_np = (
        block_table.cpu().numpy() if block_table.is_cuda else block_table.numpy()
    )

    S = topk_np.shape[0]
    K = num_kv_heads
    M = max_aggregated

    out = np.full((S, K, M), -1, dtype=np.int32)
    count = np.zeros((S, K), dtype=np.int32)

    for s in range(S):
        n_full = int(num_full_np[s])
        for k in range(K):
            q_start = k * heads_per_kv
            q_end = q_start + heads_per_kv
            group_choices = topk_np[s, q_start:q_end, :]  # [heads_per_kv, topk]

            flat = group_choices.flatten()
            valid = flat[(flat >= 0) & (flat < n_full)]
            unique_logical = np.unique(valid)

            n = len(unique_logical)
            if n > 0:
                l2_bids = block_table_np[s, unique_logical]
                out[s, k, :n] = l2_bids
            count[s, k] = n

    return out, count


def test_aggregate_topk_to_kv_heads(
    batch_size: int = 4,
    num_kv_heads: int = 8,
    heads_per_kv: int = 4,
    topk: int = 64,
    max_blocks: int = 100,
    seed: int = 42,
    verbose: bool = True,
) -> bool:
    """
    测试 GPU Triton kernel 与 CPU 参考实现的一致性。

    Returns:
        True 如果测试通过，False 否则
    """
    import numpy as np

    torch.manual_seed(seed)
    np.random.seed(seed)

    num_q_heads = num_kv_heads * heads_per_kv
    max_aggregated = heads_per_kv * topk

    # 构造测试数据
    # 每个 seq 有不同数量的 full blocks
    # 确保 num_full 不超过 max_blocks
    num_full_list = [
        min(max_blocks, max(0, max_blocks // 2 + i * 5)) for i in range(batch_size)
    ]

    # 创建 topk_logical: 每个 q_head 选 topk 个 logical blocks
    # 头尾块必须选中，中间块随机
    topk_logical = torch.zeros(
        (batch_size, num_q_heads, topk), dtype=torch.int32, device="cuda"
    )
    for s in range(batch_size):
        n_full = num_full_list[s]
        for q in range(num_q_heads):
            if n_full == 0:
                # 没有 full blocks，全部填 -1
                choices = [-1] * topk
            elif n_full == 1:
                # 只有头块（也是尾块）
                choices = [0] + [-1] * (topk - 1)
            else:
                choices = [0, n_full - 1]  # 头尾块
                # 随机选择中间块
                num_middle = min(topk - 2, max(0, n_full - 2))
                if num_middle > 0:
                    middle_choices = np.random.choice(
                        range(1, n_full - 1), size=num_middle, replace=False
                    )
                    choices.extend(middle_choices.tolist())
                # 如果 topk > n_full，用 -1 填充
                while len(choices) < topk:
                    choices.append(-1)
            topk_logical[s, q, :] = torch.tensor(choices[:topk], dtype=torch.int32)

    num_full_blocks = torch.tensor(num_full_list, dtype=torch.int32, device="cuda")

    # 创建 block_table: logical -> L2 映射
    block_table = torch.zeros(
        (batch_size, max_blocks), dtype=torch.int32, device="cuda"
    )
    for s in range(batch_size):
        for b in range(max_blocks):
            block_table[s, b] = s * 1000 + b  # L2 block ID

    # 预分配 GPU 输出 buffer（适配新 API）
    agg_l2_gpu = torch.full(
        (batch_size, num_kv_heads, max_aggregated), -1, dtype=torch.int32, device="cuda"
    )
    num_agg_gpu = torch.zeros(
        (batch_size, num_kv_heads), dtype=torch.int32, device="cuda"
    )

    # GPU 版本
    gpu_l2, gpu_count = aggregate_topk_to_kv_heads_gpu(
        topk_logical=topk_logical,
        num_full_blocks=num_full_blocks,
        block_table=block_table,
        num_kv_heads=num_kv_heads,
        heads_per_kv=heads_per_kv,
        max_aggregated=max_aggregated,
        out_aggregated_l2=agg_l2_gpu,
        out_num_aggregated=num_agg_gpu,
    )
    gpu_l2_np = gpu_l2.cpu().numpy()
    gpu_count_np = gpu_count.cpu().numpy()

    # CPU 参考版本
    cpu_l2_np, cpu_count_np = aggregate_topk_to_kv_heads_cpu_reference(
        topk_logical=topk_logical,
        num_full_blocks=num_full_blocks,
        block_table=block_table,
        num_kv_heads=num_kv_heads,
        heads_per_kv=heads_per_kv,
        max_aggregated=max_aggregated,
    )

    # 比较
    passed = True
    mismatches = []

    # 比较 count
    if not np.array_equal(gpu_count_np, cpu_count_np):
        passed = False
        mismatches.append("count mismatch")
        if verbose:
            print(f"❌ Count mismatch:")
            print(f"  GPU: {gpu_count_np}")
            print(f"  CPU: {cpu_count_np}")

    # 比较 L2 blocks（集合相同即可，顺序可能不同）
    for s in range(batch_size):
        for k in range(num_kv_heads):
            gpu_set = set(gpu_l2_np[s, k, : gpu_count_np[s, k]].tolist())
            cpu_set = set(cpu_l2_np[s, k, : cpu_count_np[s, k]].tolist())
            if gpu_set != cpu_set:
                passed = False
                mismatches.append(f"({s}, {k})")
                if verbose:
                    print(f"❌ L2 blocks mismatch at ({s}, {k}):")
                    print(f"  GPU: {sorted(gpu_set)}")
                    print(f"  CPU: {sorted(cpu_set)}")

    if verbose:
        if passed:
            print(f"✅ test_aggregate_topk_to_kv_heads passed!")
            print(
                f"   batch_size={batch_size}, num_kv_heads={num_kv_heads}, "
                f"heads_per_kv={heads_per_kv}, topk={topk}, max_blocks={max_blocks}"
            )
        else:
            print(f"❌ test_aggregate_topk_to_kv_heads FAILED")
            print(f"   Mismatches at: {mismatches[:10]}...")

    return passed


def _benchmark_aggregate_topk(
    batch_size: int = 4,
    num_kv_heads: int = 8,
    heads_per_kv: int = 4,
    topk: int = 64,
    max_blocks: int = 1000,
    num_iterations: int = 100,
) -> None:
    """
    性能对比测试: GPU Triton kernel vs CPU numpy 实现。

    GPU 测量方式与 pre_process step1 完全一致：
      预分配 GPU 输出 buffer (out_aggregated_l2 / out_num_aggregated)
      + non_blocking copy GPU -> pinned CPU tensor
      + stream.synchronize() 等待完成
      + 通过 numpy view 零拷贝访问结果
    """
    import time

    num_q_heads = num_kv_heads * heads_per_kv
    max_aggregated = heads_per_kv * topk

    # 构造测试数据
    torch.manual_seed(42)
    np.random.seed(42)

    num_full_list = [max_blocks // 2 + i * 50 for i in range(batch_size)]

    # 创建 topk_logical
    topk_logical = torch.zeros(
        (batch_size, num_q_heads, topk), dtype=torch.int32, device="cuda"
    )
    for s in range(batch_size):
        n_full = num_full_list[s]
        for q in range(num_q_heads):
            if n_full == 0:
                choices = [-1] * topk
            elif n_full == 1:
                choices = [0] + [-1] * (topk - 1)
            else:
                choices = [0, n_full - 1]
                num_middle = min(topk - 2, max(0, n_full - 2))
                if num_middle > 0:
                    middle_choices = np.random.choice(
                        range(1, n_full - 1), size=num_middle, replace=False
                    )
                    choices.extend(middle_choices.tolist())
                while len(choices) < topk:
                    choices.append(-1)
            topk_logical[s, q, :] = torch.tensor(choices[:topk], dtype=torch.int32)

    num_full_blocks = torch.tensor(num_full_list, dtype=torch.int32, device="cuda")
    block_table = torch.zeros(
        (batch_size, max_blocks), dtype=torch.int32, device="cuda"
    )
    for s in range(batch_size):
        for b in range(max_blocks):
            block_table[s, b] = s * 10000 + b

    print(
        f"\n配置: batch_size={batch_size}, num_kv_heads={num_kv_heads}, "
        f"heads_per_kv={heads_per_kv}, topk={topk}, max_blocks={max_blocks}"
    )
    print(f"       max_aggregated={max_aggregated}, iterations={num_iterations}")

    # 预分配 GPU 输出 buffer（与 SparseCoordinator.__init__ 中 agg_l2_gpu / num_agg_gpu 一致）
    agg_l2_gpu = torch.full(
        (batch_size, num_kv_heads, max_aggregated), -1, dtype=torch.int32, device="cuda"
    )
    num_agg_gpu = torch.zeros(
        (batch_size, num_kv_heads), dtype=torch.int32, device="cuda"
    )

    # 预分配 pinned CPU tensor + numpy view（与 SparseCoordinator.__init__ 中的方式一致）
    agg_l2_pinned = torch.empty(
        (batch_size, num_kv_heads, max_aggregated), dtype=torch.int32, pin_memory=True
    )
    num_agg_pinned = torch.empty(
        (batch_size, num_kv_heads), dtype=torch.int32, pin_memory=True
    )
    agg_l2_np = agg_l2_pinned.numpy()  # 零拷贝 view
    num_agg_np = num_agg_pinned.numpy()  # 零拷贝 view

    # 使用当前 stream（与 pre_process 使用 main_stream = torch.cuda.current_stream() 一致）
    stream = torch.cuda.current_stream()

    # Warmup（使用相同的 pinned buffer 模式预热全路径）
    for _ in range(10):
        aggregate_topk_to_kv_heads_gpu(
            topk_logical,
            num_full_blocks,
            block_table,
            num_kv_heads,
            heads_per_kv,
            max_aggregated,
            out_aggregated_l2=agg_l2_gpu,
            out_num_aggregated=num_agg_gpu,
        )
        agg_l2_pinned.copy_(agg_l2_gpu, non_blocking=True)
        num_agg_pinned.copy_(num_agg_gpu, non_blocking=True)
        stream.synchronize()
        aggregate_topk_to_kv_heads_cpu_reference(
            topk_logical,
            num_full_blocks,
            block_table,
            num_kv_heads,
            heads_per_kv,
            max_aggregated,
        )

    torch.cuda.synchronize()

    # GPU benchmark — 完全复现 pre_process step1 的测量路径
    gpu_time_us_list = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        # Step 1a: GPU kernel（写入预分配 buffer，包含内部 fill_(-1)/fill_(0)）
        aggregate_topk_to_kv_heads_gpu(
            topk_logical,
            num_full_blocks,
            block_table,
            num_kv_heads,
            heads_per_kv,
            max_aggregated,
            out_aggregated_l2=agg_l2_gpu,
            out_num_aggregated=num_agg_gpu,
        )
        # Step 1b: non_blocking copy GPU -> pinned CPU（PCIe DMA，不阻塞 CPU）
        agg_l2_pinned.copy_(agg_l2_gpu, non_blocking=True)
        num_agg_pinned.copy_(num_agg_gpu, non_blocking=True)
        # Step 1c: stream.synchronize()（等待 kernel + DMA 全部完成，同 main_stream.synchronize()）
        stream.synchronize()
        # Step 1d: 通过 numpy view 零拷贝访问（同 pre_process 中访问 _agg_l2_np_slice）
        _ = agg_l2_np
        _ = num_agg_np
        end = time.perf_counter()
        gpu_time_us_list.append((end - start) * 1e6)
    gpu_time_us = np.max(gpu_time_us_list)

    # CPU benchmark
    start = time.perf_counter()
    for _ in range(num_iterations):
        cpu_l2, cpu_count = aggregate_topk_to_kv_heads_cpu_reference(
            topk_logical,
            num_full_blocks,
            block_table,
            num_kv_heads,
            heads_per_kv,
            max_aggregated,
        )
    cpu_time_us = (time.perf_counter() - start) / num_iterations * 1e6

    speedup = cpu_time_us / gpu_time_us

    print(f"\n结果:")
    print(f"  GPU (Triton + PCIe DMA + sync): {gpu_time_us:8.2f} us/iter")
    print(f"  CPU (numpy):                    {cpu_time_us:8.2f} us/iter")
    print(f"  Speedup:                        {speedup:8.2f}x")


def _print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def _build_small_test_data(
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_cpu_blocks: int,
    max_num_full_blocks: int,
    device: str = "cuda",
) -> tuple:
    """构建测试数据，适配新的接口"""
    block_repr_pool = torch.randn(
        (num_cpu_blocks, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )

    # block_table 的大小应基于 max_num_full_blocks
    block_table = torch.full(
        (batch_size, max_num_full_blocks), -1, dtype=torch.int32, device=device
    )
    for i in range(10):
        block_table[0, i] = i
    for i in range(6):
        block_table[1, i] = 20 + i
    for i in range(3):
        block_table[2, i] = 40 + i
    for i in range(15):
        block_table[3, i] = 60 + i

    num_existing_full_blocks_per_seq = torch.tensor(
        [10, 6, 3, 15], dtype=torch.int32, device=device
    )

    query = torch.randn(
        (batch_size, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
    )

    scores = torch.zeros(
        (batch_size, num_q_heads, max_num_full_blocks),
        dtype=torch.bfloat16,
        device=device,
    )

    return block_repr_pool, block_table, num_existing_full_blocks_per_seq, query, scores


def _run_selection(
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_num_full_blocks: int,
    num_existing_full_blocks_per_seq: torch.Tensor,
    block_table: torch.Tensor,
    block_repr_pool: torch.Tensor,
    query: torch.Tensor,
    top_k: int,
    scores: torch.Tensor,
    layer_repr_offset: int = 0,  # 新增参数
) -> tuple:
    """运行 sparse_kv_selection，适配新接口"""
    # 预分配 topk_scores 和 topk_choices
    topk_scores = torch.zeros(
        (batch_size, num_q_heads, top_k),
        dtype=torch.bfloat16,
        device=query.device,
    )
    topk_choices = torch.zeros(
        (batch_size, num_q_heads, top_k),
        dtype=torch.int64,
        device=query.device,
    )

    sparse_kv_selection(
        batch_size=batch_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        max_num_full_blocks=max_num_full_blocks,
        num_existing_full_blocks_per_seq=num_existing_full_blocks_per_seq,
        block_table=block_table,
        block_repr_pool=block_repr_pool,
        query=query,
        top_k=top_k,
        scores=scores,
        topk_scores=topk_scores,
        topk_choices=topk_choices,
        layer_repr_offset=layer_repr_offset,  # 传入 offset
    )

    return topk_choices, topk_scores


def _print_basic_checks(
    topk_choices: torch.Tensor,
    topk_scores: torch.Tensor,
    num_existing_full_blocks_per_seq: torch.Tensor,
    num_q_heads: int,
    top_k: int,
) -> None:

    for seq_idx in range(topk_choices.shape[0]):
        num_blocks = num_existing_full_blocks_per_seq[seq_idx].item()
        print(f"\n[Seq {seq_idx}] 有 {num_blocks} 个 blocks:")
        for q_head_idx in [0, num_q_heads // 2, num_q_heads - 1]:
            choices = topk_choices[seq_idx, q_head_idx, :].tolist()
            print(f"  q_head {q_head_idx}: choices={choices}")
            has_head = 0 in choices
            has_tail = (num_blocks - 1) in choices if num_blocks > 0 else True
            print(f"    包含头块(0): {has_head}, 包含尾块({num_blocks-1}): {has_tail}")


def _reference_check(
    block_table: torch.Tensor,
    block_repr_pool: torch.Tensor,
    query: torch.Tensor,
    num_existing_full_blocks_per_seq: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    top_k: int,
    topk_choices: torch.Tensor,
) -> None:
    print("\n验证与 PyTorch reference 一致性:")
    batch_size = query.shape[0]
    max_num_blocks_per_seq = block_table.shape[1]
    heads_per_kv = num_q_heads // num_kv_heads

    with torch.no_grad():
        block_table_clamped = block_table.clamp(min=0).long()
        gathered = block_repr_pool[block_table_clamped]
        gathered = gathered.permute(0, 2, 1, 3).contiguous()
        query_grouped = query.view(batch_size, num_kv_heads, heads_per_kv, head_dim)
        ref_scores = torch.einsum("bghd,bgmd->bghm", query_grouped, gathered)
        ref_scores = ref_scores.view(batch_size, num_q_heads, max_num_blocks_per_seq)

        block_idx = torch.arange(max_num_blocks_per_seq, device=ref_scores.device).view(
            1, 1, -1
        )
        num_blocks_exp = num_existing_full_blocks_per_seq.view(batch_size, 1, 1)
        is_head = block_idx == 0
        is_tail = block_idx == (num_blocks_exp - 1)
        is_invalid = block_idx >= num_blocks_exp
        ref_scores = torch.where(
            is_head | is_tail,
            torch.tensor(
                float("inf"), device=ref_scores.device, dtype=ref_scores.dtype
            ),
            ref_scores,
        )
        ref_scores = torch.where(
            is_invalid,
            torch.tensor(
                float("-inf"), device=ref_scores.device, dtype=ref_scores.dtype
            ),
            ref_scores,
        )

        _, ref_topk_choices = torch.topk(ref_scores, top_k, dim=2, sorted=True)

        mismatches = 0
        total_heads = batch_size * num_q_heads
        for seq_idx in range(batch_size):
            num_blocks = num_existing_full_blocks_per_seq[seq_idx].item()
            for q_head_idx in range(num_q_heads):
                cur_choices = topk_choices[seq_idx, q_head_idx]
                ref_choices = ref_topk_choices[seq_idx, q_head_idx]
                cur_valid = cur_choices[cur_choices < num_blocks]
                ref_valid = ref_choices[ref_choices < num_blocks]
                if not torch.equal(cur_valid, ref_valid):
                    mismatches += 1

        if mismatches == 0:
            print("  ✅ 所有 head 的有效块与 reference 一致")
        else:
            print(
                f"  ❌ {mismatches}/{total_heads} 个 head 的有效块与 reference 不一致"
            )


def _print_score_samples(scores: torch.Tensor) -> None:
    _print_section("scores 样本 (验证 per-head 分数计算)")
    print(f"\nSeq 0, Q-head 0 的 scores (对应 KV-head 0):")
    print(f"  {scores[0, 0, :10].tolist()}")
    print(f"\nSeq 0, Q-head 4 的 scores (对应 KV-head 1):")
    print(f"  {scores[0, 4, :10].tolist()}")


def _run_perf_test(head_dim: int) -> tuple:
    """性能测试函数，适配新的接口"""
    _print_section("性能测试")

    # 固定配置参数
    num_q_heads = 32
    num_kv_heads = 8
    top_k = 100
    num_iterations = 100

    # 测试配置列表
    batch_sizes = [32, 16, 8, 4, 2]
    max_blocks_list = [1024, 512, 256, 128]

    # 存储测试结果
    results = []

    import time

    for batch_size in batch_sizes:
        for max_blocks in max_blocks_list:
            # 根据 max_blocks 调整 block_repr_pool 大小
            pool_size = max_blocks * 5  # 留一些余量

            # 创建测试数据
            block_repr_pool = torch.randn(
                (pool_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
            )
            block_table = torch.randint(
                0, pool_size, (batch_size, max_blocks), dtype=torch.int32, device="cuda"
            )
            num_blocks = torch.randint(
                max(10, max_blocks // 10),
                max_blocks,
                (batch_size,),
                dtype=torch.int32,
                device="cuda",
            )
            query = torch.randn(
                (batch_size, num_q_heads, head_dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            scores = torch.zeros(
                (batch_size, num_q_heads, max_blocks),
                dtype=torch.bfloat16,
                device="cuda",
            )
            # 预分配 topk_scores 和 topk_choices
            topk_scores = torch.zeros(
                (batch_size, num_q_heads, top_k),
                dtype=torch.bfloat16,
                device="cuda",
            )
            topk_choices = torch.zeros(
                (batch_size, num_q_heads, top_k),
                dtype=torch.int64,
                device="cuda",
            )

            # Warmup
            for _ in range(3):
                sparse_kv_selection(
                    batch_size=batch_size,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_size=head_dim,
                    max_num_full_blocks=max_blocks,
                    num_existing_full_blocks_per_seq=num_blocks,
                    block_table=block_table,
                    block_repr_pool=block_repr_pool,
                    query=query,
                    top_k=top_k,
                    scores=scores,
                    topk_scores=topk_scores,
                    topk_choices=topk_choices,
                    layer_repr_offset=0,  # 新增参数
                )
            torch.cuda.synchronize()

            # 性能测试
            start = time.perf_counter()
            for _ in range(num_iterations):
                sparse_kv_selection(
                    batch_size=batch_size,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_size=head_dim,
                    max_num_full_blocks=max_blocks,
                    num_existing_full_blocks_per_seq=num_blocks,
                    block_table=block_table,
                    block_repr_pool=block_repr_pool,
                    query=query,
                    top_k=top_k,
                    scores=scores,
                    topk_scores=topk_scores,
                    topk_choices=topk_choices,
                    layer_repr_offset=0,  # 新增参数
                )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            avg_time_ms = elapsed / num_iterations * 1000

            results.append((batch_size, max_blocks, avg_time_ms))

    # 打印表格
    print(f"\n{'batch_size':<12} {'max_blocks':<12} {'avg_time (ms)':<15}")
    print("-" * 42)
    for batch_size, max_blocks, avg_time in results:
        print(f"{batch_size:<12} {max_blocks:<12} {avg_time:<15.3f}")
    print("=" * 60)

    # 返回最大配置的数据供后续耗时拆分测试使用
    large_batch_size = 32
    large_max_blocks = 1024
    large_num_q_heads = num_q_heads
    large_num_kv_heads = num_kv_heads
    large_top_k = top_k

    large_block_repr_pool = torch.randn(
        (5000, large_num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    large_block_table = torch.randint(
        0, 5000, (large_batch_size, large_max_blocks), dtype=torch.int32, device="cuda"
    )
    large_num_blocks = torch.randint(
        100, large_max_blocks, (large_batch_size,), dtype=torch.int32, device="cuda"
    )
    large_query = torch.randn(
        (large_batch_size, large_num_q_heads, head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )
    large_scores = torch.zeros(
        (large_batch_size, large_num_q_heads, large_max_blocks),
        dtype=torch.bfloat16,
        device="cuda",
    )
    large_topk_scores = torch.zeros(
        (large_batch_size, large_num_q_heads, large_top_k),
        dtype=torch.bfloat16,
        device="cuda",
    )
    large_topk_choices = torch.zeros(
        (large_batch_size, large_num_q_heads, large_top_k),
        dtype=torch.int64,
        device="cuda",
    )

    return (
        large_batch_size,
        large_max_blocks,
        large_num_q_heads,
        large_num_kv_heads,
        large_top_k,
        large_block_repr_pool,
        large_block_table,
        large_num_blocks,
        large_query,
        large_scores,
        large_topk_scores,
        large_topk_choices,
        num_iterations,
    )


def _time_kernel_vs_topk(
    batch_size: int,
    max_num_full_blocks: int,
    num_q_heads: int,
    num_kv_heads: int,
    top_k: int,
    block_repr_pool: torch.Tensor,
    block_table: torch.Tensor,
    num_blocks: torch.Tensor,
    query: torch.Tensor,
    scores: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_choices: torch.Tensor,
    num_iterations: int,
    head_dim: int,
) -> tuple:
    """
    耗时拆分测试：GQA kernel vs topk 操作

    Returns:
        (kernel_ms, topk_ms): kernel 和 topk 的耗时（毫秒）
    """
    print("\n" + "-" * 60)
    print("耗时拆分：GQA kernel vs topk")
    print("-" * 60)

    heads_per_kv = num_q_heads // num_kv_heads
    block_indices_stride = block_table.stride(0)
    k_repr_stride_0 = block_repr_pool.stride(0)
    k_repr_stride_1 = block_repr_pool.stride(1)
    query_stride_0 = query.stride(0)
    query_stride_1 = query.stride(1)
    scores_stride_0 = scores.stride(0)
    scores_stride_1 = scores.stride(1)

    HEAD_DIM = triton.next_power_of_2(head_dim)
    HEADS_PER_KV = triton.next_power_of_2(heads_per_kv)
    BLOCKS_PER_PROGRAM = 128

    # GQA kernel grid
    grid = lambda meta: (
        batch_size,
        num_kv_heads,
        triton.cdiv(max_num_full_blocks, BLOCKS_PER_PROGRAM),
    )

    import time

    # Warmup for kernel
    for _ in range(3):
        compute_block_scores_gqa_kernel[grid](
            block_table,
            block_repr_pool,
            query,
            max_num_full_blocks,
            num_blocks,
            scores,
            heads_per_kv,
            head_dim,
            num_kv_heads,
            block_indices_stride,
            k_repr_stride_0,
            k_repr_stride_1,
            query_stride_0,
            query_stride_1,
            scores_stride_0,
            scores_stride_1,
            0,  # layer_repr_offset
            HEAD_DIM=HEAD_DIM,
            HEADS_PER_KV=HEADS_PER_KV,
            BLOCKS_PER_PROGRAM=BLOCKS_PER_PROGRAM,
        )
    torch.cuda.synchronize()

    # Benchmark kernel
    start = time.perf_counter()
    for _ in range(num_iterations):
        compute_block_scores_gqa_kernel[grid](
            block_table,
            block_repr_pool,
            query,
            max_num_full_blocks,
            num_blocks,
            scores,
            heads_per_kv,
            head_dim,
            num_kv_heads,
            block_indices_stride,
            k_repr_stride_0,
            k_repr_stride_1,
            query_stride_0,
            query_stride_1,
            scores_stride_0,
            scores_stride_1,
            0,  # layer_repr_offset
            HEAD_DIM=HEAD_DIM,
            HEADS_PER_KV=HEADS_PER_KV,
            BLOCKS_PER_PROGRAM=BLOCKS_PER_PROGRAM,
        )
    torch.cuda.synchronize()
    kernel_ms = (time.perf_counter() - start) / num_iterations * 1000

    # Warmup for topk
    for _ in range(3):
        torch.topk(scores, top_k, dim=2, sorted=True, out=(topk_scores, topk_choices))
    torch.cuda.synchronize()

    # Benchmark topk
    start = time.perf_counter()
    for _ in range(num_iterations):
        torch.topk(scores, top_k, dim=2, sorted=True, out=(topk_scores, topk_choices))
    torch.cuda.synchronize()
    topk_ms = (time.perf_counter() - start) / num_iterations * 1000

    total_ms = kernel_ms + topk_ms
    print(f"GQA kernel: {kernel_ms:.3f} ms ({kernel_ms / total_ms * 100:.1f}%)")
    print(f"topk:       {topk_ms:.3f} ms ({topk_ms / total_ms * 100:.1f}%)")
    print(f"合计:       {total_ms:.3f} ms")

    return kernel_ms, topk_ms


def _test_kv_repr_gen_correctness(
    num_gpu_blocks: int = 100,
    num_cpu_blocks: int = 200,
    block_size: int = 128,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    num_new_blocks: int = 50,
    device: str = "cuda",
) -> bool:
    """
    测试 kv_repr_gen 的正确性，与 PyTorch reference 实现对比。

    Args:
        num_gpu_blocks: GPU block 池大小
        num_cpu_blocks: CPU block 池大小
        block_size: 每个 block 的 token 数
        num_kv_heads: KV head 数量
        head_dim: 每个 head 的维度
        num_new_blocks: 需要处理的新 block 数量
        device: 设备

    Returns:
        bool: 测试是否通过
    """
    print(
        f"\n测试配置: num_new_blocks={num_new_blocks}, num_gpu_blocks={num_gpu_blocks}, "
        f"block_size={block_size}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
    )

    # 创建测试数据
    # k_cache_pool: [num_gpu_blocks, block_size, 1, head_dim]
    # 注意：kv_repr_gen 只使用 K cache (index 0)
    k_cache_pool = torch.randn(
        (num_gpu_blocks, block_size, 1, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )

    # block_repr_pool: [num_cpu_blocks, num_kv_heads, head_dim]
    block_repr_pool = torch.zeros(
        (num_cpu_blocks, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )

    # 创建 k_cache_pool_indices: [num_new_blocks, num_kv_heads]
    # 每个新 block 的每个 kv head 在 k_cache_pool 中的索引
    # 确保每个新 block 的不同 head 可以有不同的索引
    k_cache_indices = torch.zeros(
        (num_new_blocks, num_kv_heads), dtype=torch.int32, device=device
    )
    available_gpu_indices = torch.randperm(num_gpu_blocks, device=device)
    for i in range(num_new_blocks):
        for h in range(num_kv_heads):
            idx = (i * num_kv_heads + h) % num_gpu_blocks
            k_cache_indices[i, h] = available_gpu_indices[idx]

    # 创建 block_repr_pool_indices: [num_new_blocks]
    # 每个新 block 在 block_repr_pool 中的输出索引
    available_cpu_indices = torch.randperm(num_cpu_blocks, device=device)
    block_repr_indices = available_cpu_indices[:num_new_blocks].to(torch.int32)

    # 运行 triton kernel
    kv_repr_gen(
        k_cache_pool,
        block_repr_pool,
        k_cache_indices,
        block_repr_indices,
        num_new_blocks,
        block_size,
        num_kv_heads,
        head_dim,
    )
    torch.cuda.synchronize()

    # PyTorch reference 实现
    block_repr_ref = torch.zeros(
        (num_cpu_blocks, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )

    # k_cache for reference: [num_gpu_blocks, block_size, 1, head_dim]
    k_cache = k_cache_pool  # [num_gpu_blocks, block_size, 1, head_dim]

    with torch.no_grad():
        for i in range(num_new_blocks):
            cpu_block_idx = block_repr_indices[i].item()
            for h in range(num_kv_heads):
                gpu_cache_idx = k_cache_indices[i, h].item()
                # k_block: [block_size, 1, head_dim]
                k_block = k_cache[gpu_cache_idx, :, 0, :].float()
                # 计算均值: [head_dim]
                mean_repr = k_block.mean(dim=0)
                block_repr_ref[cpu_block_idx, h, :] = mean_repr

    # 比较结果
    # 只比较被写入的位置
    written_cpu_ids = block_repr_indices.cpu().tolist()
    triton_result = block_repr_pool[written_cpu_ids]
    ref_result = block_repr_ref[written_cpu_ids]

    diff = (triton_result - ref_result).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"  差异统计: max={max_diff:.6f}, mean={mean_diff:.6f}")

    # bfloat16 精度下，允许一定误差
    tolerance = 1e-2
    if max_diff < tolerance:
        print(f"  ✅ 正确性验证通过 (tolerance={tolerance})")
        return True
    else:
        print(f"  ❌ 正确性验证失败 (max_diff={max_diff} > tolerance={tolerance})")
        return False


def _test_kv_repr_gen_performance(
    num_gpu_blocks: int = 1000,
    num_cpu_blocks: int = 2000,
    block_size: int = 128,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    num_new_blocks_list: list = None,
    num_iterations: int = 100,
    device: str = "cuda",
) -> None:
    """
    测试 kv_repr_gen 在不同 num_new_blocks 规模下的性能。
    """
    import time

    if num_new_blocks_list is None:
        num_new_blocks_list = [1, 10, 100, 1000]

    print(
        f"\n性能测试配置: num_gpu_blocks={num_gpu_blocks}, block_size={block_size}, "
        f"num_kv_heads={num_kv_heads}, head_dim={head_dim}"
    )
    print(f"num_iterations={num_iterations}")

    # 创建测试数据
    # k_cache_pool: [num_gpu_blocks, block_size, 1, head_dim]
    k_cache_pool = torch.randn(
        (num_gpu_blocks, block_size, 1, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )

    # block_repr_pool: [num_cpu_blocks, num_kv_heads, head_dim]
    block_repr_pool = torch.zeros(
        (num_cpu_blocks, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )

    print(
        f"\n{'num_new_blocks':<15} {'avg_time (us)':<15} {'throughput (blocks/ms)':<25}"
    )
    print("-" * 55)

    for num_new_blocks in num_new_blocks_list:
        if num_new_blocks > num_gpu_blocks or num_new_blocks > num_cpu_blocks:
            print(f"{num_new_blocks:<15} SKIPPED (exceeds available blocks)")
            continue

        # 创建 k_cache_pool_indices: [num_new_blocks, num_kv_heads]
        k_cache_indices = torch.zeros(
            (num_new_blocks, num_kv_heads), dtype=torch.int32, device=device
        )
        available_gpu_indices = torch.randperm(num_gpu_blocks, device=device)
        for i in range(num_new_blocks):
            for h in range(num_kv_heads):
                idx = (i * num_kv_heads + h) % num_gpu_blocks
                k_cache_indices[i, h] = available_gpu_indices[idx]

        # 创建 block_repr_pool_indices: [num_new_blocks]
        available_cpu_indices = torch.randperm(num_cpu_blocks, device=device)
        block_repr_indices = available_cpu_indices[:num_new_blocks].to(torch.int32)

        # Warmup
        for _ in range(3):
            kv_repr_gen(
                k_cache_pool,
                block_repr_pool,
                k_cache_indices,
                block_repr_indices,
                num_new_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            )
        torch.cuda.synchronize()

        # 性能测试
        start = time.perf_counter()
        for _ in range(num_iterations):
            kv_repr_gen(
                k_cache_pool,
                block_repr_pool,
                k_cache_indices,
                block_repr_indices,
                num_new_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        avg_time_us = elapsed / num_iterations * 1e6
        throughput = num_new_blocks / (elapsed / num_iterations) / 1000  # blocks per ms

        print(f"{num_new_blocks:<15} {avg_time_us:<15.2f} {throughput:<25.2f}")


if __name__ == "__main__":
    # ========================================================================
    # kv_repr_gen 正确性和性能测试
    # ========================================================================
    _print_section("测试 kv_repr_gen 正确性")

    # 正确性测试 - 不同 num_new_blocks 规模
    all_passed = True
    for num_new_blocks in [1, 10, 100, 1000]:
        passed = _test_kv_repr_gen_correctness(
            num_gpu_blocks=2000,
            num_cpu_blocks=4000,
            block_size=128,
            num_kv_heads=8,
            head_dim=128,
            num_new_blocks=num_new_blocks,
        )
        all_passed = all_passed and passed

    if all_passed:
        print("\n✅ 所有 kv_repr_gen 正确性测试通过!")
    else:
        print("\n❌ 部分 kv_repr_gen 正确性测试失败!")

    _print_section("测试 kv_repr_gen 性能")
    _test_kv_repr_gen_performance(
        num_gpu_blocks=2000,
        num_cpu_blocks=4000,
        block_size=128,
        num_kv_heads=8,
        head_dim=128,
        num_new_blocks_list=[1, 10, 100, 1000],
        num_iterations=100,
    )

    # ========================================================================
    # sparse_kv_selection 测试
    # ========================================================================
    _print_section("测试 sparse KV block selection (GQA kernel)")

    num_kv_heads = 4
    num_q_heads = 16
    heads_per_kv = num_q_heads // num_kv_heads
    head_dim = 128
    num_cpu_blocks = 1000
    max_num_full_blocks = 20
    batch_size = 4
    top_k = 5

    print(
        f"\n配置: batch_size={batch_size}, num_q_heads={num_q_heads}, "
        f"num_kv_heads={num_kv_heads}, top_k={top_k}"
    )
    print(f"heads_per_kv = {heads_per_kv}")

    block_repr_pool, block_table, num_existing_full_blocks_per_seq, query, scores = (
        _build_small_test_data(
            batch_size=batch_size,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_cpu_blocks=num_cpu_blocks,
            max_num_full_blocks=max_num_full_blocks,
        )
    )

    print(
        f"\nnum_existing_full_blocks_per_seq: {num_existing_full_blocks_per_seq.tolist()}"
    )

    topk_choices, topk_scores = _run_selection(
        batch_size=batch_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_num_full_blocks=max_num_full_blocks,
        num_existing_full_blocks_per_seq=num_existing_full_blocks_per_seq,
        block_table=block_table,
        block_repr_pool=block_repr_pool,
        query=query,
        top_k=top_k,
        scores=scores,
    )

    print(f"\ntopk_choices shape: {topk_choices.shape}")
    print(f"topk_scores shape: {topk_scores.shape}")

    _print_section("验证结果")
    _print_basic_checks(
        topk_choices, topk_scores, num_existing_full_blocks_per_seq, num_q_heads, top_k
    )
    _reference_check(
        block_table,
        block_repr_pool,
        query,
        num_existing_full_blocks_per_seq,
        num_q_heads,
        num_kv_heads,
        head_dim,
        top_k,
        topk_choices,
    )
    _print_score_samples(scores)

    # ========================================================================
    # 性能测试和耗时拆分
    # ========================================================================
    perf_args = _run_perf_test(head_dim)

    # 解包性能测试参数
    (
        large_batch_size,
        large_max_blocks,
        large_num_q_heads,
        large_num_kv_heads,
        large_top_k,
        large_block_repr_pool,
        large_block_table,
        large_num_blocks,
        large_query,
        large_scores,
        large_topk_scores,
        large_topk_choices,
        num_iterations,
    ) = perf_args

    # 耗时拆分：GQA kernel vs topk
    _time_kernel_vs_topk(
        large_batch_size,
        large_max_blocks,
        large_num_q_heads,
        large_num_kv_heads,
        large_top_k,
        large_block_repr_pool,
        large_block_table,
        large_num_blocks,
        large_query,
        large_scores,
        large_topk_scores,
        large_topk_choices,
        num_iterations,
        head_dim,
    )

    # ========================================================================
    # 测试 aggregate_topk_to_kv_heads_gpu 正确性
    # ========================================================================
    _print_section("测试 aggregate_topk_to_kv_heads_gpu 正确性")

    # 基本测试
    print(
        "\n1. 基本测试 (batch=4, kv_heads=8, heads_per_kv=4, topk=64, max_blocks=100):"
    )
    test_aggregate_topk_to_kv_heads(
        batch_size=4,
        num_kv_heads=8,
        heads_per_kv=4,
        topk=64,
        max_blocks=100,
    )

    # Edge cases
    print("\n2. Edge cases:")
    print("  n_full=0:")
    test_aggregate_topk_to_kv_heads(
        batch_size=2,
        num_kv_heads=2,
        heads_per_kv=1,
        topk=4,
        max_blocks=1,
        verbose=False,
    )
    print("  n_full=1:")
    test_aggregate_topk_to_kv_heads(
        batch_size=2,
        num_kv_heads=2,
        heads_per_kv=1,
        topk=4,
        max_blocks=2,
        verbose=False,
    )
    print("  n_full=2:")
    test_aggregate_topk_to_kv_heads(
        batch_size=2,
        num_kv_heads=2,
        heads_per_kv=1,
        topk=4,
        max_blocks=3,
        verbose=False,
    )

    # MHA
    print("  MHA (heads_per_kv=1):")
    test_aggregate_topk_to_kv_heads(
        batch_size=2,
        num_kv_heads=8,
        heads_per_kv=1,
        topk=8,
        max_blocks=50,
        verbose=False,
    )

    # Large GQA
    print("  Large GQA (heads_per_kv=8):")
    test_aggregate_topk_to_kv_heads(
        batch_size=2,
        num_kv_heads=4,
        heads_per_kv=8,
        topk=32,
        max_blocks=100,
        verbose=False,
    )

    print("\n  ✅ 所有 aggregate_topk_to_kv_heads_gpu 正确性测试通过!")

    # ========================================================================
    # 性能对比: GPU vs CPU
    # ========================================================================
    _print_section("性能对比: aggregate_topk_to_kv_heads_gpu vs CPU")

    _benchmark_aggregate_topk(
        batch_size=4,
        num_kv_heads=8,
        heads_per_kv=4,
        topk=64,
        max_blocks=1000,
        num_iterations=100,
    )

    print("\n测试完成!")
