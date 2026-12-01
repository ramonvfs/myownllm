"""Testes de sanidade do GPT (rodam em CPU em poucos segundos): uv run pytest tests/test_model.py -q"""

import math

import pytest
import torch
import torch.nn.functional as F

from myownllm.model import GPT, GPTConfig, build_config


def expected_params(cfg: GPTConfig):
    """Conta à mão (com bias), para conferir a implementação.
    Por bloco: ln_1 (2C) + c_attn (3C^2 + 3C) + c_proj (C^2 + C) + ln_2 (2C)
               + c_fc (4C^2 + 4C) + c_proj (4C^2 + C)  =  12C^2 + 13C
    Total: wte (V*C, compartilhado com lm_head) + wpe (T*C) + L*(12C^2 + 13C) + ln_f (2C)
    """
    V, T, C, L = cfg.vocab_size, cfg.block_size, cfg.n_embd, cfg.n_layer
    return V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C


@pytest.mark.parametrize("preset", ["tiny", "small", "base"])
def test_param_count(preset):
    cfg = build_config(preset, vocab_size=16384)
    model = GPT(cfg)
    assert model.num_params() == expected_params(cfg)


def test_param_count_reference_sizes():
    small = GPT(build_config("small", vocab_size=16384)).num_params()
    base = GPT(build_config("base", vocab_size=16384)).num_params()
    assert 27e6 < small < 29e6, small
    assert 97e6 < base < 99e6, base


def test_weight_tying():
    model = GPT(build_config("tiny", vocab_size=100))
    assert model.lm_head.weight is model.wte.weight


def test_initial_loss_is_close_to_uniform():
    torch.manual_seed(0)
    cfg = build_config("small", vocab_size=16384, block_size=64)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (4, 64))
    targets = torch.randint(
        0, cfg.vocab_size, (4, 64)
    )  # alvos independentes da entrada
    _, loss = model(idx, targets)
    # sem treino, a distribuição deve ser ~uniforme: loss ~ ln(V) = 9.70
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.5, loss.item()


@pytest.mark.parametrize("impl", ["sdpa", "manual"])
def test_causality(impl):
    """Mudar o token na posição t não pode alterar a saída das posições < t."""
    torch.manual_seed(0)
    cfg = build_config("tiny", vocab_size=100, attn_impl=impl)
    model = GPT(cfg).eval()
    idx = torch.randint(0, 100, (1, 32))
    t = 20
    idx2 = idx.clone()
    idx2[0, t] = (idx[0, t] + 1) % 100
    with torch.no_grad():
        a, _ = model(
            idx, idx
        )  # passa targets para obter os logits de todas as posições
        b, _ = model(idx2, idx2)
    assert torch.allclose(a[0, :t], b[0, :t], atol=1e-5)
    assert not torch.allclose(a[0, t:], b[0, t:], atol=1e-5)


def test_sdpa_matches_manual():
    torch.manual_seed(0)
    m1 = GPT(build_config("tiny", vocab_size=100, attn_impl="sdpa")).eval()
    m2 = GPT(build_config("tiny", vocab_size=100, attn_impl="manual")).eval()
    m2.load_state_dict(m1.state_dict())
    idx = torch.randint(0, 100, (2, 48))
    with torch.no_grad():
        a, la = m1(idx, idx)
        b, lb = m2(idx, idx)
    assert torch.allclose(a, b, atol=1e-5)
    assert abs(la.item() - lb.item()) < 1e-5


def test_overfit_single_batch():
    """Um modelo funcionando consegue decorar um batch pequeno."""
    torch.manual_seed(0)
    cfg = build_config("tiny", vocab_size=50)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 50, (4, 32))
    y = torch.roll(x, shifts=-1, dims=1)
    for _ in range(400):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2, loss.item()


def test_generate_shapes():
    model = GPT(build_config("tiny", vocab_size=50)).eval()
    out = model.generate(
        torch.zeros((1, 3), dtype=torch.long), max_new_tokens=5, top_k=10
    )
    assert out.shape == (1, 8)
    assert out.max() < 50


def test_flops_per_token_formula():
    cfg = build_config("small", vocab_size=16384)
    model = GPT(cfg)
    n = model.num_params(include_wpe=False)
    assert (
        model.flops_per_token()
        == 6 * n + 12 * cfg.n_layer * cfg.n_embd * cfg.block_size
    )


def test_ce_matches_manual():
    """A loss é a cross-entropy média do próximo token."""
    torch.manual_seed(0)
    model = GPT(build_config("tiny", vocab_size=20)).eval()
    x = torch.randint(0, 20, (2, 10))
    y = torch.randint(0, 20, (2, 10))
    with torch.no_grad():
        logits, loss = model(x, y)
    manual = -F.log_softmax(logits, dim=-1).gather(-1, y.unsqueeze(-1)).mean()
    assert abs(loss.item() - manual.item()) < 1e-5
