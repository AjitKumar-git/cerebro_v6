"""
CerebroSpheroid V6: Native Token-Free UTF-8 Byte Tokenizer
==========================================================

Replaces the 32,000-vocabulary BPE tokenizer (which consumed 23-24% of model
parameters in embedding tables) with a lossless UTF-8 byte vocabulary:

- IDs 0..255   : Raw UTF-8 byte values (1:1 identity mapping, zero offset bugs)
- IDs 256..279 : Special, cognitive, KV Book, Context, Multimodal & FIM tokens
- IDs 280..287 : Reserved control slots (8 spare)
- Total vocab  : 288 (aligned to multiple of 16 for TPU/GPU MXU efficiency)

Properties:
- 100% lossless round-trip on arbitrary UTF-8 (English, code, math, Unicode).
- Zero `<unk>` tokens.
- Zero external files or network dependencies.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence


BYTE_VOCAB_SIZE: int = 256
TOTAL_VOCAB_SIZE: int = 288

# Special & cognitive control tokens (placed cleanly after raw bytes 0..255)
PAD_ID: int = 256
BOS_ID: int = 257
EOS_ID: int = 258
IM_START_ID: int = 259
IM_END_ID: int = 260
THINK_ID: int = 261
THINK_END_ID: int = 262
TOOL_CALL_ID: int = 263
TOOL_CALL_END_ID: int = 264
TOOL_RESP_ID: int = 265
TOOL_RESP_END_ID: int = 266
KV_BOOK_ID: int = 267
KV_BOOK_END_ID: int = 268
CONTEXT_ID: int = 269
CONTEXT_END_ID: int = 270
IMAGE_ID: int = 271
IMAGE_END_ID: int = 272
AUDIO_ID: int = 273
AUDIO_END_ID: int = 274
VIDEO_ID: int = 275
VIDEO_END_ID: int = 276
FIM_PREFIX_ID: int = 277
FIM_MIDDLE_ID: int = 278
FIM_SUFFIX_ID: int = 279

SPECIAL_TOKENS: Dict[str, int] = {
    "<pad>": PAD_ID,
    "<s>": BOS_ID,
    "</s>": EOS_ID,
    "<|im_start|>": IM_START_ID,
    "<|im_end|>": IM_END_ID,
    "<think>": THINK_ID,
    "</think>": THINK_END_ID,
    "<tool_call>": TOOL_CALL_ID,
    "</tool_call>": TOOL_CALL_END_ID,
    "<tool_response>": TOOL_RESP_ID,
    "</tool_response>": TOOL_RESP_END_ID,
    "<kv_book>": KV_BOOK_ID,
    "</kv_book>": KV_BOOK_END_ID,
    "<context>": CONTEXT_ID,
    "</context>": CONTEXT_END_ID,
    "<image>": IMAGE_ID,
    "</image>": IMAGE_END_ID,
    "<audio>": AUDIO_ID,
    "</audio>": AUDIO_END_ID,
    "<video>": VIDEO_ID,
    "</video>": VIDEO_END_ID,
    "<|fim_prefix|>": FIM_PREFIX_ID,
    "<|fim_middle|>": FIM_MIDDLE_ID,
    "<|fim_suffix|>": FIM_SUFFIX_ID,
}

ID_TO_SPECIAL: Dict[int, str] = {v: k for k, v in SPECIAL_TOKENS.items()}

# Compile longest-first pattern for exact special token matching
_SPECIAL_PATTERN = re.compile(
    "|".join(re.escape(tok) for tok in sorted(SPECIAL_TOKENS.keys(), key=len, reverse=True))
)


class ByteTokenizerV6:
    """Lossless token-free UTF-8 byte tokenizer with cognitive control tokens."""

    vocab_size: int = TOTAL_VOCAB_SIZE
    pad_token_id: int = PAD_ID
    bos_token_id: int = BOS_ID
    eos_token_id: int = EOS_ID
    im_start_token_id: int = IM_START_ID
    im_end_token_id: int = IM_END_ID
    think_token_id: int = THINK_ID
    think_end_token_id: int = THINK_END_ID
    tool_call_token_id: int = TOOL_CALL_ID
    tool_call_end_token_id: int = TOOL_CALL_END_ID
    tool_response_token_id: int = TOOL_RESP_ID
    tool_response_end_token_id: int = TOOL_RESP_END_ID
    kv_book_token_id: int = KV_BOOK_ID
    kv_book_end_token_id: int = KV_BOOK_END_ID
    context_token_id: int = CONTEXT_ID
    context_end_token_id: int = CONTEXT_END_ID
    image_token_id: int = IMAGE_ID
    image_end_token_id: int = IMAGE_END_ID
    audio_token_id: int = AUDIO_ID
    audio_end_token_id: int = AUDIO_END_ID
    video_token_id: int = VIDEO_ID
    video_end_token_id: int = VIDEO_END_ID
    fim_prefix_token_id: int = FIM_PREFIX_ID
    fim_middle_token_id: int = FIM_MIDDLE_ID
    fim_suffix_token_id: int = FIM_SUFFIX_ID

    def __init__(self) -> None:
        self.special_tokens = dict(SPECIAL_TOKENS)
        self.id_to_special = dict(ID_TO_SPECIAL)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        parse_special: bool = True,
    ) -> List[int]:
        """Encode UTF-8 text into byte + cognitive control token IDs."""
        out: List[int] = []
        if add_bos:
            out.append(BOS_ID)
        if not text:
            if add_eos:
                out.append(EOS_ID)
            return out

        if not parse_special:
            out.extend(text.encode("utf-8"))
        else:
            pos = 0
            for match in _SPECIAL_PATTERN.finditer(text):
                start, end = match.span()
                if start > pos:
                    out.extend(text[pos:start].encode("utf-8"))
                out.append(SPECIAL_TOKENS[match.group(0)])
                pos = end
            if pos < len(text):
                out.extend(text[pos:].encode("utf-8"))

        if add_eos:
            out.append(EOS_ID)
        return out

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> str:
        """Decode byte + control token IDs losslessly back into UTF-8 text."""
        parts: List[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors=errors))
                byte_buf.clear()

        for tid in token_ids:
            t = int(tid)
            if 0 <= t < BYTE_VOCAB_SIZE:
                byte_buf.append(t)
            else:
                _flush_bytes()
                if t == PAD_ID:
                    continue
                if not skip_special_tokens and t in ID_TO_SPECIAL:
                    parts.append(ID_TO_SPECIAL[t])

        _flush_bytes()
        return "".join(parts)

    def encode_batch(
        self,
        texts: Sequence[str],
        max_len: Optional[int] = None,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[List[int]]:
        """Encode a batch of strings, optionally right-padding/truncating to `max_len`."""
        encoded = [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]
        if max_len is None:
            return encoded
        padded: List[List[int]] = []
        for seq in encoded:
            if len(seq) >= max_len:
                padded.append(seq[:max_len])
            else:
                padded.append(seq + [PAD_ID] * (max_len - len(seq)))
        return padded


def build_byte_tokenizer_v6() -> ByteTokenizerV6:
    """Factory helper returning a native CerebroSpheroid V6 byte tokenizer."""
    return ByteTokenizerV6()
