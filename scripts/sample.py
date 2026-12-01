"""Gera texto a partir de um checkpoint.

    uv run python scripts/sample.py --ckpt $DATA/runs/base/ckpt_latest.pt \
        --tokenizer data/tokenizer/ptbr16k_50mb.model --prompt "O Brasil é" -n 3
"""

import argparse

import torch

from myownllm.model import GPT, GPTConfig
from myownllm.tokenizer.bpe import BPETokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", default=None, help="padrão: o caminho gravado no checkpoint")
    p.add_argument("--prompt", default="O")
    p.add_argument("-n", "--num-samples", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["model_config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    tok_path = args.tokenizer or ckpt.get("meta", {}).get("tokenizer")
    if not tok_path:
        raise SystemExit("passe --tokenizer")
    tok = BPETokenizer()
    tok.load(tok_path)
    eot = tok.special_tokens.get("<|endoftext|>")
    real_vocab = len(tok.vocab)

    print(f"passo {ckpt['step']}, {ckpt['tokens_seen'] / 1e9:.2f}B tokens vistos\n")
    torch.manual_seed(args.seed)
    ids = torch.tensor([tok.encode_ordinary(args.prompt)], dtype=torch.long, device=device)
    for i in range(args.num_samples):
        out = model.generate(ids, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, eos_id=eot)
        gen = [t for t in out[0].tolist() if t < real_vocab]      # descarta ids de padding, se houver
        if eot in gen:
            gen = gen[: gen.index(eot)]
        print(f"--- amostra {i + 1} ---\n{tok.decode(gen)}\n")


if __name__ == "__main__":
    main()
