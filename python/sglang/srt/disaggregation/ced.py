"""DeepSeek-V4.1 encoder to decoder handoff for eager, disaggregated prefill."""

import logging
from copy import copy

import msgspec
import torch

logger = logging.getLogger(__name__)

SOURCE_LAYER = 20
WINDOW = 128
STREAMS = 4
HIDDEN = 5120
RESIDUAL_BYTES = STREAMS * HIDDEN * 2
ROW_BYTES = RESIDUAL_BYTES + STREAMS * 4
PAYLOAD_BYTES = WINDOW * ROW_BYTES
# An impossible vocabulary id distinguishes this payload from a sampled token.
WIRE_ID = -4101


class CedState(msgspec.Struct):
    rows: torch.Tensor | None = None
    end: int = 0
    prompt_length: int = 0

    def append(self, rows, end):
        # Retain earlier rows only when they immediately precede this chunk.
        if self.rows is not None and len(rows) < WINDOW and self.end == end - len(rows):
            rows = torch.cat((self.rows[len(rows) - WINDOW :], rows))
        # Never keep a view of the whole batch alive while waiting for a peer.
        self.rows = rows.clone()
        self.end = end

    def write(self, buffer, length):
        n = min(length, WINDOW)
        if self.end != length or self.rows is None or len(self.rows) != n:
            raise RuntimeError(f"Incomplete CED tail for {length} tokens")
        dest = buffer.view(WINDOW, ROW_BYTES)
        dest[:n].copy_(self.rows)
        dest[n:].zero_()

    def read(self, buffer, length, token_id):
        if token_id != WIRE_ID or buffer.numel() != PAYLOAD_BYTES:
            raise RuntimeError("Incompatible CED payload. Check both Mooncake peers.")
        self.rows = buffer.view(WINDOW, ROW_BYTES)[: min(length, WINDOW)].clone()
        self.end = length


def collect_tail(batch, state, tail):
    """Pack logical rows only. DP padding must never enter a request's payload."""
    if not batch.ced_states:
        return
    # Long contexts have many intermediate chunks. Only the last window
    # intersects the outgoing payload. Avoid packing 5 MiB on every chunk.
    ends = batch.seq_lens_cpu.tolist()
    if all(
        end <= slot.prompt_length - WINDOW
        for slot, end in zip(batch.ced_states, ends, strict=True)
    ):
        return
    residual = tail.real_rows(state.residual)
    pre = tail.real_rows(state.pre)
    if residual.dtype != torch.bfloat16 or residual.shape[1:] != (STREAMS, HIDDEN):
        raise RuntimeError("CED requires BF16 [tokens, 4, 5120] residuals")
    data = torch.cat(
        (
            residual.flatten(1).contiguous().view(torch.uint8),
            pre.reshape(-1, STREAMS).float().contiguous().view(torch.uint8),
        ),
        dim=1,
    )
    pieces = data.split(tail.extend_seq_lens_cpu)
    for slot, rows, end in zip(batch.ced_states, pieces, ends, strict=True):
        if end > slot.prompt_length - WINDOW:
            slot.append(rows, end)


def unpack_tail(batch, nrows):
    """Restore mHC state on the D rank that owns the transferred KV pages."""
    if not batch.ced_states:
        return (
            torch.zeros(
                (nrows, STREAMS, HIDDEN),
                device=batch.input_ids.device,
                dtype=torch.bfloat16,
            ),
            torch.zeros(
                (nrows, STREAMS), device=batch.input_ids.device, dtype=torch.float32
            ),
        )
    packed = torch.cat([slot.rows for slot in batch.ced_states])
    if len(packed) < nrows:
        packed = torch.nn.functional.pad(packed, (0, 0, 0, nrows - len(packed)))
    residual = packed[:, :RESIDUAL_BYTES].contiguous().view(torch.bfloat16)
    pre = packed[:, RESIDUAL_BYTES:].contiguous().view(torch.float32)
    return residual.view(nrows, STREAMS, HIDDEN), pre


def make_tail_batch(batch):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    # A host-restored request already has a sampled token and a complete SWA.
    if batch is None or not batch.reqs or batch.reqs[0].output_ids:
        return None
    if any(
        req.ced_state.rows is None or req.ced_state.end != len(req.origin_input_ids)
        for req in batch.reqs
    ):
        raise RuntimeError("Missing transferred CED state before decode admission")
    replay = copy(batch)
    replay.sampling_info = copy(batch.sampling_info)
    replay.forward_mode = ForwardMode.EXTEND
    replay.is_prefill_only = False
    replay.is_extend_in_batch = True
    ends = batch.seq_lens_cpu.tolist()
    starts = [max(0, end - WINDOW) for end in ends]
    replay.prefix_lens = starts
    replay.extend_lens = [end - start for start, end in zip(starts, ends)]
    replay.extend_num_tokens = sum(replay.extend_lens)
    replay.extend_logprob_start_lens = replay.extend_lens
    replay.prefill_input_ids_cpu = None
    replay.input_ids = torch.tensor(
        [
            t
            for req, start in zip(batch.reqs, starts)
            for t in req.origin_input_ids[start:]
        ],
        device=batch.device,
        dtype=torch.int64,
    )
    # Reuse the preallocated PD locations. A second allocation would disconnect
    # the source KV pages from the SWA written by the late layers.
    table = batch.req_to_token_pool.req_to_token
    replay.out_cache_loc = torch.cat(
        [
            table[req.kv.req_pool_idx, start:end]
            for req, start, end in zip(batch.reqs, starts, ends, strict=True)
        ]
    ).long()
    return replay


def run_tail(scheduler, batch):
    """All DP ranks enter this step, even when only one rank admitted work."""
    replay = make_tail_batch(batch)
    step = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(replay)
    if step is None:
        return
    step.ced_tail = True
    result = scheduler.run_batch(step)
    if replay is None:
        return
    ids = result.next_token_ids.tolist()
    for req, token in zip(batch.reqs, ids, strict=True):
        scheduler.batch_result_processor.commit_handoff_token(req, token)
        req.ced_state.rows = None
    logger.info(
        "CED eager tail requests=%d rows=%d", len(ids), replay.extend_num_tokens
    )
