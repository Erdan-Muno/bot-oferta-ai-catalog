"""Leitor do cabeçalho GGUF por Range (R1-S2-02 §2, passo 5)."""

from pathlib import Path

import pytest

from conftest import BytesFetch, gguf_file, gguf_kv
from gguf_header import NEEDED_KEYS, GgufError, params_from_header, read_header, read_params

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "qwen3-1.7b-q4km-header.bin"
URL = "https://huggingface.co/x/y/resolve/0/model.gguf"


def qwen_like(*, kv: bool = True, key_length: bool = True, vocab: int = 0, extra_before: list[bytes] = ()) -> bytes:
    pairs = [gguf_kv("general.architecture", "qwen3"), *extra_before]
    if vocab:
        pairs.append(gguf_kv("tokenizer.ggml.tokens", [f"token-{i}" for i in range(vocab)]))
        pairs.append(gguf_kv("tokenizer.ggml.scores", [0.5] * vocab, item_type=6))
    pairs += [
        gguf_kv("general.size_label", "1.7B"),
        gguf_kv("qwen3.block_count", 28),
        gguf_kv("qwen3.context_length", 40960),
        gguf_kv("qwen3.embedding_length", 2048),
        gguf_kv("qwen3.attention.head_count", 16),
    ]
    if kv:
        pairs.append(gguf_kv("qwen3.attention.head_count_kv", 8))
    if key_length:
        pairs.append(gguf_kv("qwen3.attention.key_length", 128))
    pairs.append(gguf_kv("tokenizer.ggml.model", "gpt2"))
    return gguf_file(pairs)


def test_real_qwen3_1_7b_header():
    """Cabeçalho real truncado (4 KiB) do unsloth/Qwen3-1.7B-GGUF, Q4_K_M."""
    fetch = BytesFetch(FIXTURE.read_bytes())
    params = read_params(URL, fetch=fetch, block_size=1024)
    assert params.architecture == "qwen3"
    assert (params.block_count, params.head_count, params.head_count_kv) == (28, 16, 8)
    assert params.head_dim == 128
    assert params.kv_bytes_per_token == 114688
    assert params.context_length == 40960
    assert params.size_label == "1.7B"
    # Para assim que leu as chaves: não chega ao fim dos 4 KiB.
    assert fetch.downloaded == 1024


def test_vocabulary_array_crossing_block_boundaries():
    data = qwen_like(vocab=3000)
    fetch = BytesFetch(data)
    params = read_params(URL, fetch=fetch, block_size=256)
    assert params.kv_bytes_per_token == 114688
    assert len(fetch.calls) > 10  # o array de strings cruzou vários blocos


def test_numeric_array_is_skipped_without_downloading():
    data = qwen_like(vocab=3000)
    fetch = BytesFetch(data)
    read_params(URL, fetch=fetch, block_size=256)
    scores_bytes = 3000 * 4
    assert fetch.downloaded < len(data) - scores_bytes + 256


def test_missing_head_count_kv_uses_head_count():
    params = read_params(URL, fetch=BytesFetch(qwen_like(kv=False)))
    assert params.head_count_kv == 16
    assert params.kv_bytes_per_token == 2 * 28 * 16 * 128 * 2


def test_missing_key_length_uses_embedding_over_heads():
    params = read_params(URL, fetch=BytesFetch(qwen_like(key_length=False)))
    assert params.head_dim == 2048 // 16


def test_per_layer_head_count_kv_uses_the_largest():
    header = {
        "general.architecture": "x", "x.block_count": 2, "x.attention.head_count": 4,
        "x.attention.head_count_kv": [1, 4], "x.embedding_length": 64, "x.context_length": 1024,
    }
    assert params_from_header(header).head_count_kv == 4


def test_keys_before_architecture_are_kept():
    data = gguf_file([
        gguf_kv("general.size_label", "4B"),
        gguf_kv("general.architecture", "llama"),
        gguf_kv("llama.block_count", 2),
        gguf_kv("llama.context_length", 4096),
        gguf_kv("llama.embedding_length", 256),
        gguf_kv("llama.attention.head_count", 4),
    ])
    params = read_params(URL, fetch=BytesFetch(data))
    assert params.size_label == "4B"
    assert params.head_count_kv == 4


def test_needed_keys_resolve_arch_template():
    header = read_header(URL, NEEDED_KEYS, fetch=BytesFetch(qwen_like()))
    assert header["qwen3.block_count"] == 28
    assert "tokenizer.ggml.model" not in header


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"GGML" + bytes(20), "magic"),
        (b"GGUF" + (1).to_bytes(4, "little") + bytes(16), "versão"),
        (qwen_like()[:200], "truncado"),
        (gguf_file([gguf_kv("general.architecture", "qwen3")]), "cabeçalho sem qwen3"),
    ],
)
def test_invalid_headers_raise(data, message):
    with pytest.raises(GgufError, match=message):
        read_params(URL, fetch=BytesFetch(data))


def test_header_larger_than_limit_raises():
    data = qwen_like(vocab=3000)
    with pytest.raises(GgufError, match="maior que"):
        read_params(URL, fetch=BytesFetch(data), block_size=256, max_bytes=2048)


def test_v2_is_supported():
    data = qwen_like()
    data = data[:4] + (2).to_bytes(4, "little") + data[8:]
    assert read_params(URL, fetch=BytesFetch(data)).block_count == 28
