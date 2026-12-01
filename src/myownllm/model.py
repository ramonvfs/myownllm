"""Modelo no estilo GPT-2 (baseado no nanoGPT).

Formato dos tensores:
    B = tamanho do batch, T = tokens na sequência, C = n_embd (d_model),
    V = vocab_size, nh = número de cabeças, hd = C // nh (dimensão por cabeça)

Fluxo do forward:
    ids (B, T)
      -> wte(ids) + wpe(posições)          (B, T, C)
      -> n_layer x Block                    (B, T, C)
           x = x + attn(ln_1(x))   # tokens trocam informação (só olhando para trás)
           x = x + mlp(ln_2(x))    # cada token é processado sozinho
      -> ln_f -> lm_head                    (B, T, V)  = logits do próximo token
"""

import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 16384
    block_size: int = 1024        # Context Window/Janela de Contexto (T)
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0          # 0 no pré-treino; útil no SFT
    bias: bool = True             # bias nas Linear e LayerNorm
    attn_impl: str = "sdpa"       # "sdpa" (kernel fundido do PyTorch) ou "manual"


PRESETS = {
    "small": dict(n_layer=6, n_head=8, n_embd=512),     # ~28M: desenvolvimento
    "base": dict(n_layer=12, n_head=12, n_embd=768),    # ~98M: treino principal
    "tiny": dict(n_layer=2, n_head=2, n_embd=64, block_size=64),  # testes de CPU
}


class CausalSelfAttention(nn.Module):
    """Atenção multi-cabeça causal.

    Cada token produz três vetores: query (o que procuro), key (o que ofereço) e
    value (o que entrego). A nota entre o token i e o token j é q_i . k_j; a máscara
    causal zera (com -inf antes do softmax) as notas de j > i, para que nenhum token
    veja o futuro. A saída de cada token é a média dos values ponderada pelas notas.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd precisa ser divisível por n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout
        self.attn_impl = cfg.attn_impl
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_PROJ = True
        self.resid_dropout = nn.Dropout(cfg.dropout)
        if self.attn_impl == "manual":
            mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
            self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)
        elif self.attn_impl != "sdpa":
            raise ValueError(f"attn_impl desconhecido: {self.attn_impl!r}")

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)                          # 3 x (B, T, C)
        # separa as cabeças: (B, T, C) -> (B, T, nh, hd) -> (B, nh, T, hd)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.attn_impl == "sdpa":
            # escolhe sozinho o melhor kernel disponível (FlashAttention, memory-efficient, ...)
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)    # (B, nh, T, T)
            att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
            att = F.softmax(att, dim=-1)
            att = F.dropout(att, p=self.dropout, training=self.training)
            y = att @ v                                                   # (B, nh, T, hd)

        # junta as cabeças de volta: (B, nh, T, hd) -> (B, T, nh, hd) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Expande para 4C, aplica GELU e volta para C. Processa cada token isoladamente."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU(approximate="tanh")       # igual ao GPT-2
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_PROJ = True
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LN: normaliza antes de cada sub-camada e soma o resultado ao fluxo residual."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)     # embedding de tokens
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)     # embedding de posições
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # weight tying: a matriz que lê os tokens é a mesma que escreve os logits
        # (economiza V*C parâmetros: 12,6M no preset base)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_PROJ", False):
                std *= (2 * self.cfg.n_layer) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ contagens

    def num_params(self, include_wpe=True):
        """Parâmetros únicos (o peso compartilhado wte/lm_head conta uma vez)."""
        n = sum(p.numel() for p in self.parameters())
        if not include_wpe:
            n -= self.wpe.weight.numel()
        return n

    def flops_per_token(self):
        """FLOPs de treino (forward + backward) por token, aproximação do PaLM (apêndice B):
        6*N para as matmuls dos pesos + 12*L*C*T para as matmuls da atenção (q@k e att@v).
        N exclui o wpe (lookup não custa FLOPs) mas inclui o wte, porque o lm_head (tied) é uma matmul.
        """
        cfg = self.cfg
        n = self.num_params(include_wpe=False)
        return 6 * n + 12 * cfg.n_layer * cfg.n_embd * cfg.block_size

    # --------------------------------------------------------------------- forward

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequência de {T} tokens > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)                   # (T,)
        x = self.drop(self.wte(idx) + self.wpe(pos))               # (B, T, C) + (T, C) -> (B, T, C)
        for block in self.h:
            x = block(x)
        x = self.ln_f(x)

        if targets is None:
            return self.lm_head(x[:, [-1], :]), None

        logits = self.lm_head(x)                                    # (B, T, V)
        # cross_entropy espera (N, V) e (N,): achata batch e tempo juntos
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    # ------------------------------------------------------------------ otimizador

    def configure_optimizer(self, lr, weight_decay, betas, fused, device_type):
        """AdamW com weight decay só nos tensores de dim >= 2 (matrizes das Linear e os
        embeddings). Bias e pesos das LayerNorm (dim 1) ficam sem decay."""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        use_fused = fused and device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
        extra = {"fused": True} if use_fused else {}
        return torch.optim.AdamW(groups, lr=lr, betas=betas, **extra), use_fused

    # -------------------------------------------------------------------- geração

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
        """Amostragem autoregressiva simples (sem KV cache: recalcula o contexto todo a cada token)."""
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return idx


def build_config(preset: str, **overrides) -> GPTConfig:
    if preset not in PRESETS:
        raise ValueError(f"preset desconhecido: {preset!r} (opções: {list(PRESETS)})")
    kw = dict(PRESETS[preset])
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return GPTConfig(**kw)
