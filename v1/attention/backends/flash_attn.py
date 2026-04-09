# SPDX-License-Identifier: Apache-2.0
"""Attention layer with FlashAttention."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionType,
    is_quantized_kv_cache,
)
from vllm.attention.layer import Attention
from vllm.attention.ops.merge_attn_states import merge_attn_states
from vllm.attention.utils.fa_utils import (
    flash_attn_supports_fp8,
    get_flash_attn_version,
)
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils import cdiv

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu_input_batch import InputBatch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

if current_platform.is_cuda():
    from vllm.vllm_flash_attn import flash_attn_varlen_func, get_scheduler_metadata

logger = init_logger(__name__)

# TODO: Support prefill with num_computed_tokens > 0.
#
# Current limitations:
# 1. Prefill requests must have num_computed_tokens == 0.
#    - This means prefix caching must be disabled.
#    - Chunked prefill must be disabled.
#    - Resumed prefill (from preemption) must start from 0.
#
# Future work to support num_computed_tokens > 0:
# 1. Block table format: Need [num_seqs, num_kv_heads, max_blocks] instead of
#    [num_seqs, max_blocks] to support per-head KV cache layout.
# 2. Prefill attention: Must pass block_table to flash_attn_varlen_func so it
#    can read cached KV from prefix cache or previous chunks.
# 3. Resumed prefill: Need to handle the case where num_computed_tokens was
#    reset to 0 by preemption, but we have external cache (CPU offloading
#    or remote KV transfer).
#
# For now, we assert num_computed_tokens == 0 for all prefill requests
# in reorder_batch(). See the NotImplementedError there for details.


class FlashAttentionBackend(AttentionBackend):

    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN_VLLM_V1"

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        return FlashAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["FlashAttentionMetadataBuilder"]:
        return FlashAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> tuple[int, ...]:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (2, num_kv_heads, num_blocks, block_size, 1, head_size)

    @staticmethod
    def get_gpu_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        head_size: int,
    ) -> torch.dtype:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (2, num_blocks, block_size, 1, head_size)


@dataclass
class FlashAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    num_seqs: int

    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    query_start_loc_np: np.ndarray

    max_seq_len: int

    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    seq_lens_np: np.ndarray

    block_table: torch.Tensor
    block_table_cpu: torch.Tensor
    block_table_np: np.ndarray

    slot_mapping: torch.Tensor
    slot_mapping_cpu: torch.Tensor
    slot_mapping_np: np.ndarray

    # 每个 query token 的 in-block offset = slot_mapping % block_size
    in_block_offset_np: Optional[np.ndarray] = None

    num_decode_seqs: int = 0

    max_num_existing_full_blocks: int = 0

    # 每个 seq 已经 cache 的完整 block 数量 (seq_len - query_len) // block_size
    num_existing_full_blocks: Optional[torch.Tensor] = None
    num_existing_full_blocks_cpu: Optional[torch.Tensor] = None
    num_existing_full_blocks_np: Optional[np.ndarray] = None

    # 每个 seq 总共的 block 数量 (seq_len + block_size - 1) // block_size
    num_blocks: Optional[torch.Tensor] = None
    num_blocks_cpu: Optional[torch.Tensor] = None
    num_blocks_np: Optional[np.ndarray] = None


class FlashAttentionMetadataBuilder:

    def __init__(self, runner: "GPUModelRunner"):
        model_config = runner.model_config

        self.runner = runner
        self.num_heads_q = model_config.get_num_attention_heads(runner.parallel_config)
        self.num_heads_kv = model_config.get_num_kv_heads(runner.parallel_config)
        self.headdim = model_config.get_head_size()
        self.page_size = self.runner.block_size

        self.aot_schedule = False
        # Sliding window size to be used with the AOT scheduler will be
        # populated on first build() call.
        self.aot_sliding_window: Optional[tuple[int, int]] = None
        # Number of decode seqs in the current batch (set by reorder_batch for
        # next build() call). Decode seqs are moved to the front so that
        # block_table[:num_decode_seqs] are decode requests.
        self._num_decode_seqs: int = 0

    def reorder_batch(
        self, input_batch: "InputBatch", scheduler_output: "SchedulerOutput"
    ) -> bool:
        # Reorder so that decode requests are at the front:
        # block_table[:num_decode_seqs] = decode, block_table[num_decode_seqs:]
        # = prefill. Decode = (num_computed_tokens >= num_prompt_tokens).
        num_reqs = input_batch.num_reqs
        decodes: list[int] = []
        prefills: list[int] = []

        for i in range(num_reqs):
            num_computed = input_batch.num_computed_tokens_cpu[i]
            num_prompt = input_batch.num_prompt_tokens[i]
            if num_computed >= num_prompt:
                decodes.append(i)
            else:
                prefills.append(i)

        # TODO: Remove this assertion once we support prefill with partial KV cache.
        # Currently we only support prefill with num_computed_tokens == 0.
        # See the TODO at the top of this file for more details.
        for i in prefills:
            num_computed = input_batch.num_computed_tokens_cpu[i]
            if num_computed != 0:
                raise NotImplementedError(
                    f"Prefill with partial KV cache (num_computed_tokens="
                    f"{num_computed}) is not yet supported. "
                    f"Currently only num_computed_tokens==0 is supported for prefill. "
                    f"Please disable prefix caching and chunked prefill. "
                    f"See TODO at the top of flash_attn.py for details."
                )

        num_decodes = len(decodes)
        num_prefills = len(prefills)
        self._num_decode_seqs = num_decodes

        # Swap decodes that are "at the back" (index >= num_decodes) with
        # prefills from the front, using the fewest swaps.
        modified_batch = False
        for i in range(1, min(num_decodes, num_prefills) + 1):
            decode_idx = decodes[num_decodes - i]
            if decode_idx < num_decodes:
                break
            input_batch.swap_states(prefills[i - 1], decode_idx)
            modified_batch = True

        return modified_batch

    def build(
        self,
        num_reqs: int,
        num_actual_tokens: int,
        max_query_len: int,
        common_prefix_len: int,
    ):
        max_seq_len = self.runner.seq_lens_np[:num_reqs].max()
        max_num_existing_full_blocks = self.runner.num_existing_full_blocks_np[
            :num_reqs
        ].max()
        query_start_loc_cpu = self.runner.query_start_loc_cpu[: num_reqs + 1]
        query_start_loc = query_start_loc_cpu.to(self.runner.device, non_blocking=True)
        seq_lens_cpu = self.runner.seq_lens_cpu[:num_reqs]
        seq_lens = seq_lens_cpu.to(self.runner.device, non_blocking=True)

        # Copy num_existing_full_blocks from CPU to GPU
        num_existing_full_blocks_cpu = self.runner.num_existing_full_blocks_cpu[
            :num_reqs
        ]
        num_existing_full_blocks = num_existing_full_blocks_cpu.to(
            self.runner.device, non_blocking=True
        )

        # Copy num_blocks from CPU to GPU
        num_blocks_cpu = self.runner.num_blocks_cpu[:num_reqs]
        num_blocks = num_blocks_cpu.to(self.runner.device, non_blocking=True)

        block_table = self.runner.input_batch.block_table.get_device_tensor()[:num_reqs]
        slot_mapping = (
            self.runner.slot_mapping_cpu[:num_actual_tokens]
            .to(self.runner.device, non_blocking=True)
            .long()
        )

        num_decode_seqs = getattr(self, "_num_decode_seqs", 0)

        attn_metadata = FlashAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            num_seqs=num_reqs,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=self.runner.query_start_loc_cpu,
            query_start_loc_np=self.runner.query_start_loc_np,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            seq_lens_cpu=self.runner.seq_lens_cpu,
            seq_lens_np=self.runner.seq_lens_np,
            block_table=block_table,
            block_table_cpu=self.runner.input_batch.block_table.get_cpu_tensor(),
            block_table_np=self.runner.input_batch.block_table.get_numpy_array(),
            slot_mapping=slot_mapping,
            slot_mapping_cpu=self.runner.slot_mapping_cpu,
            slot_mapping_np=self.runner.slot_mapping_np,
            in_block_offset_np=self.runner.block_offsets,
            num_decode_seqs=num_decode_seqs,
            max_num_existing_full_blocks=max_num_existing_full_blocks,
            num_existing_full_blocks=num_existing_full_blocks,
            num_existing_full_blocks_cpu=self.runner.num_existing_full_blocks_cpu,
            num_existing_full_blocks_np=self.runner.num_existing_full_blocks_np,
            num_blocks=num_blocks,
            num_blocks_cpu=self.runner.num_blocks_cpu,
            num_blocks_np=self.runner.num_blocks_np,
        )
        return attn_metadata

    def use_cascade_attention(self, *args, **kwargs) -> bool:
        return False


class FlashAttentionImpl(AttentionImpl):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[list[float]],
        sliding_window: Optional[int],
        kv_cache_dtype: str,
        blocksparse_params: Optional[dict[str, Any]] = None,
        logits_soft_cap: Optional[float] = None,
        attn_type: AttentionType = AttentionType.DECODER,
        use_irope: bool = False,
    ) -> None:
        if blocksparse_params is not None:
            raise ValueError("FlashAttention does not support block-sparse attention.")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap

        assert self.num_heads % self.num_kv_heads == 0
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        support_head_sizes = FlashAttentionBackend.get_supported_head_sizes()
        if head_size not in support_head_sizes:
            raise ValueError(
                f"Head size {head_size} is not supported by FlashAttention. "
                f"Supported head sizes are: {support_head_sizes}. "
                "Set VLLM_USE_V1=0 to use another attention backend."
            )

        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "Encoder self-attention and "
                "encoder/decoder cross-attention "
                "are not implemented for "
                "FlashAttentionImpl"
            )
        self.use_irope = use_irope
        self.vllm_flash_attn_version = get_flash_attn_version()
        if is_quantized_kv_cache(self.kv_cache_dtype) and not flash_attn_supports_fp8():
            raise NotImplementedError(
                "FlashAttention does not support fp8 kv-cache on this device."
            )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        prefill_attn_metadata: Optional[FlashAttentionMetadata] = None,
        decode_attn_metadata: Optional[FlashAttentionMetadata] = None,
        output: Optional[torch.Tensor] = None,
        kv_swap_in_event: Optional[torch.cuda.Event] = None,
        main_stream: Optional[torch.cuda.Stream] = None,
    ) -> torch.Tensor:
        """Forward pass with FlashAttention.

        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            key_cache = [num_blocks, block_size, 1, head_size]
            value_cache = [num_blocks, block_size, 1, head_size]
            prefill_attn_metadata: Metadata for prefill attention.
            decode_attn_metadata: Metadata for decode attention.
            output: shape = [num_tokens, num_heads * head_size]
            kv_swap_in_event: CUDA Event for kv swap in.
            main_stream: CUDA Stream for flash-attn.
        Returns:
            shape = [num_tokens, num_heads * head_size]
        NOTE: FP8 quantization, flash-attn expect the size of
              {q,k,v}_descale to be (num_sequences, num_kv_heads).
              We use torch's .expand() to avoid duplicating values
        """
        assert output is not None, "Output tensor must be provided."

        if prefill_attn_metadata is None and decode_attn_metadata is None:
            # Profiling run.
            return output

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        # query/key/value/ouput: decode 序列在前，prefill 序列在后 [num_decode_tokens | num_prefill_tokens]
        prefill_token_start_loc = decode_attn_metadata.num_decode_seqs
        prefill_token_end_loc = (
            prefill_token_start_loc + prefill_attn_metadata.num_actual_tokens
        )

        # Prefill tokens
        if prefill_token_start_loc < prefill_token_end_loc:
            q_prefill = query[prefill_token_start_loc:]
            k_prefill = key[prefill_token_start_loc:]
            v_prefill = value[prefill_token_start_loc:]
            out_prefill = output[prefill_token_start_loc:prefill_token_end_loc]
            flash_attn_varlen_func(
                q=q_prefill,
                k=k_prefill,
                v=v_prefill,
                out=out_prefill,
                cu_seqlens_q=prefill_attn_metadata.query_start_loc,
                cu_seqlens_k=prefill_attn_metadata.query_start_loc,
                max_seqlen_q=prefill_attn_metadata.max_query_len,
                max_seqlen_k=prefill_attn_metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=True,
                alibi_slopes=self.alibi_slopes,
                window_size=self.sliding_window,
                softcap=self.logits_soft_cap,
                fa_version=self.vllm_flash_attn_version,
            )

        num_decode_tokens = decode_attn_metadata.num_decode_seqs
        # Decode tokens
        if num_decode_tokens > 0:
            q_decode = query[:num_decode_tokens]
            # 构造伪 batch, 每个 kv head 展开成一个单独的伪序列
            q_kvexp = q_decode.view(
                num_decode_tokens * self.num_kv_heads,
                self.num_queries_per_kv,
                q_decode.shape[-1],
            )

            out_decode_kvexp = output[:num_decode_tokens].view(
                num_decode_tokens * self.num_kv_heads,
                self.num_queries_per_kv,
                q_decode.shape[-1],
            )

            # decode attention 计算需要等待 swap in 完成后才能开始
            if kv_swap_in_event is not None:
                kv_swap_in_event.wait(main_stream)

            flash_attn_varlen_func(
                q=q_kvexp,
                k=key_cache,
                v=value_cache,
                out=out_decode_kvexp,
                cu_seqlens_q=decode_attn_metadata.query_start_loc,
                max_seqlen_q=decode_attn_metadata.max_query_len,
                seqused_k=decode_attn_metadata.seq_lens,
                max_seqlen_k=decode_attn_metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=True,
                alibi_slopes=self.alibi_slopes,
                window_size=self.sliding_window,
                block_table=decode_attn_metadata.block_table,
                softcap=self.logits_soft_cap,
                scheduler_metadata=None,
                fa_version=self.vllm_flash_attn_version,
            )

        return output

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: torch.Tensor,
    ) -> None:
        return swap_blocks(src_kv_cache, dst_kv_cache, src_to_dst)


def swap_blocks(
    src_kv_cache: torch.Tensor,
    dst_kv_cache: torch.Tensor,
    src_to_dst: torch.Tensor,
) -> None:
    src_key_cache = src_kv_cache[0]
    dst_key_cache = dst_kv_cache[0]
    ops.swap_blocks(src_key_cache, dst_key_cache, src_to_dst)
    src_value_cache = src_kv_cache[1]
    dst_value_cache = dst_kv_cache[1]
    ops.swap_blocks(src_value_cache, dst_value_cache, src_to_dst)
