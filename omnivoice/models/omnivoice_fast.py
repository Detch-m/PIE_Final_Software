"""Pure-PyTorch accelerated iterative decoding for OmniVoice.

A FlashInfer/Triton-free counterpart of ``omnivoice_flashinfer.py`` for
platforms where those are unavailable (e.g. native Windows). The scoring /
unmasking math is identical to ``OmniVoice._generate_iterative``; only the
way the LLM forward is executed changes:

- Sequence packing: the baseline pads the uncond (CFG) sequence to the cond
  length and runs batch=2 through HF SDPA with a (2,1,S,S) bool mask. Here
  every item's cond and uncond documents are packed into ONE row and
  attention runs per document, so there is no pad compute and no S^2 mask.
- Lean forward: the Qwen3 stack runs directly from its weights on a
  (S, hidden) tensor with fused QKV and gate/up GEMMs, a joint q/k RMSNorm +
  RoPE, RoPE tables built once per generation, and no KV cache, HF mask
  construction or per-layer dispatch. Ops mirror the HF modules (same dtypes,
  same order); the one deliberate deviation is RMSNorm's fp32 statistic (see
  ``_rms_norm``). In single-step argmax agreement against an fp32 reference
  this path scores within ~0.5 pt of stock fp16.
- Attention: one SDPA call per document with an explicit backend priority.
  The default order (flash -> efficient -> math -> cuDNN) drops GQA shapes
  to the ~15x slower math kernel on builds without flash attention.
- The audio head runs only on the positions whose logits are consumed.
- CUDA graphs: one graph per bucketed packed layout (forward + CFG scoring),
  captured on first use and replayed for every step and every later
  generation that fits it. Items sit in fixed [cond | uncond] slots and the
  padding is excluded with per-document key-padding masks, so results do not
  depend on the bucket. ``prewarm`` captures the common buckets up front.
- Long texts: all chunks whose reference is known are generated in one
  batched pass instead of one pass per chunk index.

Usage:
    from omnivoice.models.omnivoice_fast import apply_fast, prewarm
    apply_fast(model)                          # CUDA graphs on (cuda only)
    prewarm(model, voice_clone_prompt)         # optional
"""

import dataclasses
import logging
import math
from collections import OrderedDict
from types import MethodType
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from omnivoice.models.omnivoice import (
    GenerationTask,
    OmniVoiceGenerationConfig,
    _get_time_steps,
    _gumbel_sample,
)
from omnivoice.utils.text import chunk_text_punctuation

logger = logging.getLogger(__name__)

# cuDNN: fastest kernel, GQA-native, but builds an execution plan (~0.5-0.9 s)
# for every new sequence length. Efficient: no plan build, needs K/V expanded
# to the query head count, ~2x slower kernel.
_SDPA_BACKENDS = {
    "cudnn": [
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ],
    "efficient": [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
}


def _bucket(n: int) -> int:
    """Round up to a multiple of max(16, 2^(bits-4)): <=1/8 padding waste with
    a logarithmic number of distinct buckets."""
    g = max(16, 1 << max(0, n.bit_length() - 4))
    return -(-n // g) * g


# ---------------------------------------------------------------------------
# Lean Qwen3 forward on a packed (S, hidden) row
# ---------------------------------------------------------------------------


def _rms_norm(x, weight, eps):
    """Qwen3RMSNorm with 3 full-tensor passes instead of 6.

    The fp32 sum of squares comes from one vector_norm pass over the fp16
    input, and x * rstd is computed in fp32 and rounded straight into fp16,
    which is the same value as HF's x.float() * rstd -> .to(fp16). The only
    deviation from HF is the rounding of the fp32 statistic (~1e-7 relative),
    which can flip a rare element by 1 fp16 ulp.

    eps: fp32 tensor of shape (1,).
    """
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
    rstd = torch.addcmul(eps, n, n, value=1.0 / x.shape[-1]).rsqrt_()
    y = torch.empty_like(x)
    torch.mul(x, rstd, out=y)
    return y.mul_(weight)


def _rope(x, cos, nsin_lo, sin_hi):
    """apply_rotary_pos_emb for one tensor in (S, H, D) layout, bit-exact.

    rotate_half(x) * sin == [x_hi * -sin_lo, x_lo * sin_hi]; writing the two
    halves in place skips the neg + cat passes.
    """
    half = x.shape[-1] // 2
    rot = torch.empty_like(x)
    torch.mul(x[..., half:], nsin_lo, out=rot[..., :half])
    torch.mul(x[..., :half], sin_hi, out=rot[..., half:])
    return (x * cos).add_(rot)


def _decoder_layer(layer, x, rope, docs, expand_kv, eps):
    """Qwen3DecoderLayer.forward on a packed row; attention per document.

    q and k are adjacent in the fused QKV output, so their per-head RMSNorm
    and RoPE run once over a joint (S, Hq + Hkv, D) view.

    rope: (cos, -sin[..., :D/2], sin[..., D/2:]) tables of shape (S, 1, *).
    docs: list of (start, length, key_padding_mask or None).
    expand_kv: repeat K/V to the query head count (backends without GQA).
    """
    attn, mlp = layer.self_attn, layer.mlp
    s, d, hq, hqk = x.shape[0], attn.head_dim, attn._fast_q_heads, attn._fast_qk_heads

    qkv = F.linear(_rms_norm(x, layer.input_layernorm.weight, eps), attn._fast_w_qkv)
    qk = _rms_norm(qkv[:, : hqk * d].view(s, hqk, d), attn._fast_w_qk_norm, eps)
    qk = _rope(qk, *rope)
    q, k = qk[:, :hq], qk[:, hq:]
    v = qkv[:, hqk * d :].view(s, -1, d)
    if expand_kv:
        k = k.repeat_interleave(attn.num_key_value_groups, dim=1)
        v = v.repeat_interleave(attn.num_key_value_groups, dim=1)
    o = torch.empty_like(q)
    for start, length, mask in docs:
        sl = slice(start, start + length)
        o[sl] = F.scaled_dot_product_attention(
            q[sl].transpose(0, 1).unsqueeze(0),
            k[sl].transpose(0, 1).unsqueeze(0),
            v[sl].transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            enable_gqa=not expand_kv,
        )[0].transpose(0, 1)
    # (folding the residual adds into the GEMMs via addmm_ measurably lowered
    # agreement with an fp32 reference, so they stay separate)
    x = x + F.linear(o.view(s, -1), attn.o_proj.weight)

    h = _rms_norm(x, layer.post_attention_layernorm.weight, eps)
    gate, up = F.linear(h, mlp._fast_w_gate_up).chunk(2, dim=-1)
    return x + F.linear(F.silu(gate) * up, mlp.down_proj.weight)


def _forward_logits(model, input_ids, audio_mask, rope, docs, tgt_index):
    """Packed LLM forward + audio head over the consumed positions only.

    Returns fp32 logits of shape (1, C, len(tgt_index), V).
    """
    x = model._prepare_embed_inputs(input_ids, audio_mask)[0]  # (S, hidden)
    expand_kv = model._fast_attn_backend == "efficient"
    eps = model._fast_eps
    with sdpa_kernel(_SDPA_BACKENDS[model._fast_attn_backend], set_priority=True):
        for layer in model.llm.layers:
            x = _decoder_layer(layer, x, rope, docs, expand_kv, eps)
    # final RMSNorm is per-row, so gathering first is exact
    logits = model.audio_heads(_rms_norm(x[tgt_index], model.llm.norm.weight, eps))
    n = logits.shape[0]
    return (
        logits.view(1, n, model.config.num_audio_codebook, model.config.audio_vocab_size)
        .permute(0, 2, 1, 3)
        .to(torch.float32)
    )


def _score(model, logits, tokens_flat, gen_config):
    """Guidance + confidence scoring for every item at once.

    Same math as the per-item loop body of OmniVoice._generate_iterative up to
    (and including) the "already unmasked -> -inf" fill. logits are laid out
    as [all cond targets | all uncond targets]; returns pred/scores (C, T_flat).
    """
    T_flat = tokens_flat.shape[-1]
    pred, scores = model._predict_tokens_with_scoring(
        logits[:, :, :T_flat, :], logits[:, :, T_flat:, :], gen_config
    )
    layer_ids = torch.arange(model.config.num_audio_codebook, device=logits.device)
    scores = scores - (layer_ids.view(1, -1, 1) * gen_config.layer_penalty_factor)
    if gen_config.position_temperature > 0.0:
        scores = _gumbel_sample(scores, gen_config.position_temperature)
    # -inf for already-unmasked positions AND slot junk (-1)
    scores.masked_fill_(
        (tokens_flat != model.config.audio_mask_id).unsqueeze(0), -float("inf")
    )
    return pred[0], scores[0]


def _rope_tables(model, position_ids):
    """(cos, -sin_lo, sin_hi) of shape (S, 1, *) from the model's own rotary
    module, so the values are bit-identical to the HF path."""
    dummy = torch.empty(0, dtype=model.dtype, device=position_ids.device)
    cos, sin = model.llm.rotary_emb(dummy, position_ids.unsqueeze(0))
    cos, sin = cos[0].unsqueeze(1), sin[0].unsqueeze(1)
    half = sin.shape[-1] // 2
    return cos, -sin[..., :half], sin[..., half:].contiguous()


def _scoring_key(gen_config):
    return (
        gen_config.guidance_scale,
        gen_config.class_temperature,
        gen_config.layer_penalty_factor,
        gen_config.position_temperature,
    )


# ---------------------------------------------------------------------------
# CUDA graphs
# ---------------------------------------------------------------------------


def _get_or_capture_graph(model, B, C_b, U_b, gen_config):
    """One graph per (batch, cond-slot, uncond-slot, scoring config).

    The graph covers the forward AND the batched scoring, so its outputs are
    just pred/scores of shape (C, B*U_b); the fp32 logits stay inside the
    shared memory pool. Items sit in fixed [C_b | U_b] slots; key-padding
    masks, RoPE tables, the target gather and the token state are static
    buffers rewritten per generation/step.
    """
    key = (B, C_b, U_b, _scoring_key(gen_config))
    cache = model._fast_graph_cache
    entry = cache.get(key)
    if entry is not None:
        cache.move_to_end(key)
        return entry

    device = model.device
    C = model.config.num_audio_codebook
    half = model.config.llm_config.head_dim // 2
    total_len = B * (C_b + U_b)
    static = {
        "input_ids": torch.full(
            (1, C, total_len), model.config.audio_mask_id, dtype=torch.long, device=device
        ),
        "audio_mask": torch.zeros((1, total_len), dtype=torch.bool, device=device),
        "rope": (
            torch.ones((total_len, 1, 2 * half), dtype=model.dtype, device=device),
            torch.zeros((total_len, 1, half), dtype=model.dtype, device=device),
            torch.zeros((total_len, 1, half), dtype=model.dtype, device=device),
        ),
        "tgt_index": torch.zeros(2 * B * U_b, dtype=torch.long, device=device),
        "tokens_flat": torch.full(
            (C, B * U_b), model.config.audio_mask_id, dtype=torch.long, device=device
        ),
    }
    # init all-True so warmup/capture has no fully-masked softmax rows
    docs = []
    for i in range(B):
        base = i * (C_b + U_b)
        for start, length in ((base, C_b), (base + C_b, U_b)):
            docs.append(
                (start, length, torch.ones(1, 1, 1, length, dtype=torch.bool, device=device))
            )

    def run():
        logits = _forward_logits(
            model,
            static["input_ids"],
            static["audio_mask"],
            static["rope"],
            docs,
            static["tgt_index"],
        )
        return _score(model, logits, static["tokens_flat"], gen_config)

    # warmup outside capture: cuDNN builds an attention plan per new shape
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        run()
    torch.cuda.current_stream().wait_stream(side_stream)

    # Graphs never replay concurrently and nothing reads a graph's outputs
    # without replaying it first, so all graphs can share one memory pool.
    # Borrow it from a live graph: a pool whose graphs were all freed must not
    # be reused.
    pool = next(iter(cache.values()))["graph"].pool() if cache else None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        pred, scores = run()

    entry = {"graph": graph, "pred": pred, "scores": scores, "docs": docs, **static}
    cache[key] = entry
    while len(cache) > model._fast_max_graphs:
        cache.popitem(last=False)
    logger.debug("Captured CUDA graph for layout %s (%d cached)", key, len(cache))
    return entry


# ---------------------------------------------------------------------------
# Iterative decoding
# ---------------------------------------------------------------------------


def _generate_iterative_fast(
    self, task: GenerationTask, gen_config: OmniVoiceGenerationConfig
) -> List[torch.Tensor]:
    """Packed-sequence rewrite of OmniVoice._generate_iterative.

    Documents are laid out as [cond_0, uncond_0, cond_1, uncond_1, ...] in a
    single row; the scoring/unmasking math is identical to the original.
    """
    B = task.batch_size
    C = self.config.num_audio_codebook
    inputs_list = [
        self._prepare_inference_inputs(
            task.texts[i],
            task.target_lens[i],
            task.ref_texts[i],
            task.ref_audio_tokens[i],
            task.langs[i],
            task.instructs[i],
            gen_config.denoise,
        )
        for i in range(B)
    ]
    c_lens = [inp["input_ids"].size(2) for inp in inputs_list]
    t_lens = list(task.target_lens)

    # Layout: (offset, slot_len) per document. Graph mode uses bucketed slots
    # so one captured graph serves many lengths; eager mode packs tightly.
    use_graph = self._fast_enable_cuda_graph
    if use_graph:
        C_b, U_b = _bucket(max(c_lens)), _bucket(max(t_lens))
        use_graph = B * (C_b + U_b) <= self._fast_graph_max_tokens
    if use_graph:
        slots = []
        for i in range(B):
            base = i * (C_b + U_b)
            slots.extend([(base, C_b), (base + C_b, U_b)])
        total_len = B * (C_b + U_b)
    else:
        slots, off = [], 0
        for c_len, t_len in zip(c_lens, t_lens):
            slots.extend([(off, c_len), (off + c_len, t_len)])
            off += c_len + t_len
        total_len = off

    packed_ids = torch.full(
        (1, C, total_len), self.config.audio_mask_id, dtype=torch.long, device=self.device
    )
    packed_audio_mask = torch.zeros((1, total_len), dtype=torch.bool, device=self.device)
    position_ids = torch.zeros(total_len, dtype=torch.long, device=self.device)
    for i, inp in enumerate(inputs_list):
        (c_off, _), (u_off, _) = slots[2 * i], slots[2 * i + 1]
        c_len, t_len = c_lens[i], t_lens[i]
        packed_ids[0, :, c_off : c_off + c_len] = inp["input_ids"][0]
        packed_audio_mask[0, c_off : c_off + c_len] = inp["audio_mask"][0]
        position_ids[c_off : c_off + c_len] = torch.arange(c_len, device=self.device)
        # uncond doc = target region only
        packed_ids[0, :, u_off : u_off + t_len] = inp["input_ids"][0, :, -t_len:]
        packed_audio_mask[0, u_off : u_off + t_len] = inp["audio_mask"][0, -t_len:]
        position_ids[u_off : u_off + t_len] = torch.arange(t_len, device=self.device)

    # Gather indices of the logits-consuming positions, laid out as
    # [all cond-target blocks | all uncond blocks] so the guidance/scoring
    # math runs over every item in one batched pass. flat_spans[i] is the
    # item's (start, len) within each half; in graph mode items sit at a fixed
    # stride U_b with junk rows (pointing at position 0) in between.
    stride = U_b if use_graph else None
    cond_rows, uncond_rows, flat_spans = [], [], []
    for i in range(B):
        (c_off, _), (u_off, _) = slots[2 * i], slots[2 * i + 1]
        c_len, t_len = c_lens[i], t_lens[i]
        width = stride or t_len
        st = stride * i if stride else (flat_spans[-1][0] + flat_spans[-1][1] if i else 0)
        flat_spans.append((st, t_len))
        rows_c = torch.zeros(width, dtype=torch.long, device=self.device)
        rows_u = torch.zeros(width, dtype=torch.long, device=self.device)
        rows_c[:t_len] = torch.arange(c_off + c_len - t_len, c_off + c_len, device=self.device)
        rows_u[:t_len] = torch.arange(u_off, u_off + t_len, device=self.device)
        cond_rows.append(rows_c)
        uncond_rows.append(rows_u)
    tgt_index = torch.cat(cond_rows + uncond_rows)
    T_flat = tgt_index.numel() // 2

    # Flat per-position token state aligned with the cond half of the gathered
    # layout. Junk positions are -1 so the "already unmasked" fill gives them
    # -inf scores and topk never selects them.
    tokens_flat = torch.full((C, T_flat), -1, dtype=torch.long, device=self.device)
    for st, t_len in flat_spans:
        tokens_flat[:, st : st + t_len] = self.config.audio_mask_id

    rope = _rope_tables(self, position_ids)
    if use_graph:
        entry = _get_or_capture_graph(self, B, C_b, U_b, gen_config)
        entry["input_ids"].copy_(packed_ids)
        entry["audio_mask"].copy_(packed_audio_mask)
        for dst, src in zip(entry["rope"], rope):
            dst.copy_(src)
        entry["tgt_index"].copy_(tgt_index)
        entry["tokens_flat"].copy_(tokens_flat)
        for d_idx, (_, _, m) in enumerate(entry["docs"]):
            i = d_idx // 2
            length = c_lens[i] if d_idx % 2 == 0 else t_lens[i]
            m[..., :length] = True
            m[..., length:] = False
        # the graph reads its own static buffers; update state there in place
        packed_ids, tokens_flat = entry["input_ids"], entry["tokens_flat"]
    else:
        docs = [(off, length, None) for off, length in slots]

    timesteps = _get_time_steps(
        t_start=0.0, t_end=1.0, num_step=gen_config.num_step, t_shift=gen_config.t_shift
    ).tolist()
    schedules = []
    for t_len in t_lens:
        total_mask = t_len * C
        rem = total_mask
        sched = []
        for step in range(gen_config.num_step):
            num = (
                rem
                if step == gen_config.num_step - 1
                else min(math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
            )
            sched.append(int(num))
            rem -= int(num)
        schedules.append(sched)

    for step in range(gen_config.num_step):
        if use_graph:
            entry["graph"].replay()
            pred_all, scores_all = entry["pred"], entry["scores"]
        else:
            batch_logits = _forward_logits(
                self, packed_ids, packed_audio_mask, rope, docs, tgt_index
            )
            pred_all, scores_all = _score(self, batch_logits, tokens_flat, gen_config)

        for i in range(B):
            k = schedules[i][step]
            if k <= 0:
                continue
            (c_off, _), (u_off, _) = slots[2 * i], slots[2 * i + 1]
            c_len, t_len = c_lens[i], t_lens[i]
            st, _ = flat_spans[i]

            _, topk_idx = torch.topk(scores_all[:, st : st + t_len].reshape(-1), k)
            flat_tokens = tokens_flat[:, st : st + t_len].reshape(-1)
            flat_tokens[topk_idx] = pred_all[:, st : st + t_len].reshape(-1)[topk_idx]
            new_tokens = flat_tokens.view(C, t_len)
            tokens_flat[:, st : st + t_len] = new_tokens

            packed_ids[0, :, c_off + c_len - t_len : c_off + c_len] = new_tokens
            packed_ids[0, :, u_off : u_off + t_len] = new_tokens

    return [tokens_flat[:, st : st + t_len].clone() for (st, t_len) in flat_spans]


# ---------------------------------------------------------------------------
# Long-text chunking
# ---------------------------------------------------------------------------


def _generate_chunked_fast(
    self, task: GenerationTask, gen_config: OmniVoiceGenerationConfig
) -> List[List[torch.Tensor]]:
    """OmniVoice._generate_chunked with chunks batched across chunk index.

    Same chunking and the same per-chunk inputs as the original, but every
    chunk whose reference is known is generated in one packed pass (documents
    never attend to each other, so batching does not change the result).
    """
    frame_rate = self.audio_tokenizer.config.frame_rate
    all_chunks = []
    for i in range(task.batch_size):
        avg_tokens_per_char = task.target_lens[i] / len(task.texts[i])
        text_chunk_len = int(gen_config.audio_chunk_duration * frame_rate / avg_tokens_per_char)
        chunks = chunk_text_punctuation(
            text=task.texts[i], chunk_len=text_chunk_len, min_chunk_len=3
        )
        logger.debug(f"Item {i} chunked into {len(chunks)} pieces: {chunks}")
        all_chunks.append(chunks)

    has_ref = [t is not None for t in task.ref_audio_tokens]
    assert all(has_ref) or not any(has_ref), (
        "Chunked inference requires all items to either have or not have "
        "ref_audio. Mixed ref/non-ref is not supported."
    )
    chunk_results = [[None] * len(c) for c in all_chunks]

    def _run_jobs(jobs):
        """jobs: list of (item, chunk_idx, ref_audio_tokens, ref_text)."""
        # bound the per-pass size so activations/logits stay within VRAM
        groups, cur, cur_tokens = [], [], 0
        for job in jobs:
            i, ci, ref_audio, ref_text = job
            n = self._estimate_target_tokens(
                all_chunks[i][ci],
                ref_text,
                ref_audio.size(-1) if ref_audio is not None else None,
                speed=task.speed[i] if task.speed else 1.0,
            )
            if cur and cur_tokens + n > self._fast_max_batch_target_tokens:
                groups.append(cur)
                cur, cur_tokens = [], 0
            cur.append((job, n))
            cur_tokens += n
        if cur:
            groups.append(cur)

        for group in groups:
            sub_task = GenerationTask(
                batch_size=len(group),
                texts=[all_chunks[i][ci] for (i, ci, _, _), _ in group],
                target_lens=[n for _, n in group],
                langs=[task.langs[i] for (i, _, _, _), _ in group],
                instructs=[task.instructs[i] for (i, _, _, _), _ in group],
                ref_texts=[rt for (_, _, _, rt), _ in group],
                ref_audio_tokens=[ra for (_, _, ra, _), _ in group],
                ref_rms=[task.ref_rms[i] for (i, _, _, _), _ in group],
                speed=[task.speed[i] for (i, _, _, _), _ in group] if task.speed else None,
            )
            gen_tokens = self._generate_iterative(sub_task, gen_config)
            for ((i, ci, _, _), _), tokens in zip(group, gen_tokens):
                chunk_results[i][ci] = tokens

    if all(has_ref):
        _run_jobs(
            [
                (i, ci, task.ref_audio_tokens[i], task.ref_texts[i])
                for i in range(task.batch_size)
                for ci in range(len(all_chunks[i]))
            ]
        )
    else:
        # No reference audio: chunk 0 of every item first, then every later
        # chunk with that item's chunk 0 as its fixed reference.
        _run_jobs([(i, 0, None, None) for i in range(task.batch_size) if all_chunks[i]])
        _run_jobs(
            [
                (i, ci, chunk_results[i][0], all_chunks[i][0])
                for i in range(task.batch_size)
                for ci in range(1, len(all_chunks[i]))
            ]
        )
    return chunk_results


# ---------------------------------------------------------------------------
# Graph prewarming
# ---------------------------------------------------------------------------


@torch.inference_mode()
def prewarm(
    model,
    voice_clone_prompt,
    language=None,
    max_seconds: float = 10.0,
    texts: Optional[List[str]] = None,
    generation_config: Optional[OmniVoiceGenerationConfig] = None,
) -> int:
    """Capture the CUDA graphs that texts up to ``max_seconds`` will use with
    this voice, so the first request of each length is not slowed by capture.

    Lengths are swept by growing prefixes of each sample text (repeated as
    needed); samples in the language and style of real requests give the best
    coverage. Defaults to the prompt's own transcript. Each new bucket runs a
    single decoding step. Returns the number of graphs captured.
    """
    if not model._fast_enable_cuda_graph:
        return 0
    cfg = dataclasses.replace(generation_config or OmniVoiceGenerationConfig(), num_step=1)
    max_tokens = max_seconds * model.audio_tokenizer.config.frame_rate
    n_before = len(model._fast_graph_cache)
    seen = set()
    for base in texts or [voice_clone_prompt.ref_text]:
        base = base.strip()
        if not base:
            continue
        for n_chars in range(1, 100_000):
            text = ((base + " ") * (n_chars // (len(base) + 1) + 1))[:n_chars].strip()
            if not text:
                continue
            task = model._preprocess_all(
                text=text,
                language=language,
                voice_clone_prompt=voice_clone_prompt,
                preprocess_prompt=cfg.preprocess_prompt,
            )
            t_len = task.target_lens[0]
            if t_len > max_tokens:
                break
            c_len = model._prepare_inference_inputs(
                task.texts[0], t_len, task.ref_texts[0], task.ref_audio_tokens[0],
                task.langs[0], task.instructs[0], cfg.denoise,
            )["input_ids"].size(2)
            key = (_bucket(c_len), _bucket(t_len))
            if key not in seen:
                seen.add(key)
                model._generate_iterative(task, cfg)
    return len(model._fast_graph_cache) - n_before


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _fuse_weights(llm):
    """Concatenate q/k/v and gate/up weights into single GEMM operands, and
    q_norm/k_norm weights into one per-head (Hq + Hkv, D) table.

    The original Linear weights are re-pointed at views of the fused tensors,
    so no extra memory is used and the stock forward keeps working.
    """
    with torch.no_grad():
        for layer in llm.layers:
            attn, mlp = layer.self_attn, layer.mlp
            projs = [attn.q_proj, attn.k_proj, attn.v_proj]
            w_qkv = torch.cat([p.weight for p in projs], dim=0)
            for p, w in zip(projs, w_qkv.split([p.weight.shape[0] for p in projs])):
                p.weight = nn.Parameter(w, requires_grad=False)
            attn._fast_w_qkv = w_qkv
            d = attn.head_dim
            attn._fast_q_heads = attn.q_proj.weight.shape[0] // d
            attn._fast_qk_heads = attn._fast_q_heads + attn.k_proj.weight.shape[0] // d
            attn._fast_w_qk_norm = torch.cat(
                [
                    attn.q_norm.weight.expand(attn._fast_q_heads, d),
                    attn.k_norm.weight.expand(attn._fast_qk_heads - attn._fast_q_heads, d),
                ]
            )

            projs = [mlp.gate_proj, mlp.up_proj]
            mlp._fast_w_gate_up = torch.cat([p.weight for p in projs], dim=0)
            for p, w in zip(projs, mlp._fast_w_gate_up.chunk(2)):
                p.weight = nn.Parameter(w, requires_grad=False)


def apply_fast(
    model,
    enable_cuda_graph: bool = True,
    attn_backend: str = "efficient",
    graph_max_tokens: int = 4096,
    max_graphs: int = 96,
    max_batch_target_tokens: int = 2048,
):
    """Patch an OmniVoice instance (inference only) with the fast decoding path.

    Apply after any LoRA merge: the fused QKV / gate-up weights are built here.

    Args:
        model: An OmniVoice model loaded with ``from_pretrained``.
        enable_cuda_graph: Capture/replay CUDA graphs (CUDA devices only).
            Mostly removes per-kernel launch overhead, which dominates for
            short texts.
        attn_backend: ``"efficient"`` (K/V expanded to full heads; flash or
            mem-efficient kernels, no per-shape setup) or ``"cudnn"``
            (GQA-native and ~10% faster per step on builds without flash
            attention, but every new sequence length first costs a ~0.5-0.9 s
            plan build, and cuDNN's plan cache is per thread).
        graph_max_tokens: Packed layouts longer than this run eagerly (they
            are GPU-bound, so a graph would only cost memory).
        max_graphs: LRU bound on cached graphs.
        max_batch_target_tokens: Max target tokens per batched pass when
            generating long-text chunks together.
    """
    if any(p.dtype == torch.float32 for p in model.llm.parameters()):
        logger.warning("apply_fast: model is fp32; load with dtype=torch.float16 for speed.")
    if attn_backend not in _SDPA_BACKENDS:
        raise ValueError(f"attn_backend must be one of {list(_SDPA_BACKENDS)}")
    _fuse_weights(model.llm)
    model._fast_eps = torch.full(
        (1,), model.config.llm_config.rms_norm_eps, dtype=torch.float32, device=model.device
    )
    model._fast_attn_backend = attn_backend
    model._fast_enable_cuda_graph = enable_cuda_graph and model.device.type == "cuda"
    model._fast_graph_max_tokens = graph_max_tokens
    model._fast_max_graphs = max_graphs
    model._fast_max_batch_target_tokens = max_batch_target_tokens
    model._fast_graph_cache = OrderedDict()
    model._generate_iterative = MethodType(_generate_iterative_fast, model)
    model._generate_chunked = MethodType(_generate_chunked_fast, model)
    return model
