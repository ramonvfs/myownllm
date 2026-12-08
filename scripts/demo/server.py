"""Servidor de demonstração: página web para conversar com o modelo.

    uv run python scripts/demo/server.py --ckpt artifacts/base-3b/model_fp16.pt
    # abra http://localhost:8000

Só usa a biblioteca padrão (http.server) além de torch. Endpoints:
    GET  /           -> index.html
    GET  /info       -> metadados do checkpoint
    POST /generate   -> stream (text/event-stream) dos pedaços de texto gerados
    POST /next       -> top-N do próximo token para um prompt
"""

import argparse
import codecs
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F

from myownllm.model import GPT, GPTConfig
from myownllm.tokenizer.bpe import BPETokenizer

HERE = Path(__file__).resolve().parent
MAX_NEW_TOKENS = 1000


class Engine:
    def __init__(self, ckpt_path, tok_path, device):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = GPTConfig(**ckpt["model_config"])
        self.model = GPT(cfg)
        self.model.load_state_dict(ckpt["model"])
        # fp16 é ótimo na GPU; na CPU, float32 é mais rápido e mais preciso
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model.to(device=device, dtype=dtype).eval()
        self.device = device
        self.cfg = cfg

        tok_path = tok_path or ckpt.get("meta", {}).get("tokenizer")
        if not tok_path:
            raise SystemExit("passe --tokenizer")
        self.tok = BPETokenizer()
        self.tok.load(tok_path)
        self.eot = self.tok.special_tokens.get("<|endoftext|>")
        self.real_vocab = len(self.tok.vocab)
        self.lock = threading.Lock()  # um pedido por vez no modelo

        self.info = {
            "checkpoint": str(ckpt_path),
            "step": ckpt.get("step"),
            "tokens_seen": ckpt.get("tokens_seen"),
            "params": self.model.num_params(),
            "config": ckpt["model_config"],
            "device": device,
            "dtype": str(dtype).replace("torch.", ""),
            "tokenizer": str(tok_path),
        }

    def _logits(self, ids):
        ctx = ids[:, -self.cfg.block_size:]
        logits, _ = self.model(ctx)
        logits = logits[:, -1, :].float()
        logits[:, self.real_vocab:] = -float("inf")   # ids de padding, se houver
        return logits

    @torch.no_grad()
    def stream(self, prompt, max_new_tokens, temperature, top_k, top_p, seed):
        """Gera token a token, devolvendo pedaços de texto já decodificados."""
        if seed is not None:
            torch.manual_seed(seed)
        prompt_ids = self.tok.encode_ordinary(prompt) or [self.eot]
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for _ in range(max_new_tokens):
            logits = self._logits(ids)
            if temperature <= 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                if top_p and top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = sp.cumsum(dim=-1)
                    sp[(cum - sp) > top_p] = 0.0
                    probs = torch.zeros_like(probs).scatter_(-1, si, sp)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                nxt = torch.multinomial(probs, num_samples=1)
            t = nxt.item()
            if t == self.eot:
                yield {"done": "eot"}
                return
            ids = torch.cat([ids, nxt], dim=1)
            text = decoder.decode(self.tok.vocab[t])
            yield {"text": text, "id": t, "n_prompt": len(prompt_ids)}
        tail = decoder.decode(b"", final=True)
        if tail:
            yield {"text": tail}
        yield {"done": "length"}

    @torch.no_grad()
    def next_tokens(self, prompt, n=20):
        ids = self.tok.encode_ordinary(prompt) or [self.eot]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        probs = F.softmax(self._logits(x), dim=-1)[0]
        p, i = torch.topk(probs, n)
        out = []
        for pi, ii in zip(p.tolist(), i.tolist()):
            raw = self.tok.vocab[ii]
            out.append({"id": ii, "p": pi, "token": raw.decode("utf-8", errors="replace")})
        return {
            "prompt_tokens": [
                {"id": t, "token": self.tok.vocab[t].decode("utf-8", errors="replace")} for t in ids
            ],
            "next": out,
        }


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[{self.address_string()}] {fmt % args}")

        def _json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (HERE / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/info":
                self._json(engine.info)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            try:
                req = self._body()
            except json.JSONDecodeError:
                return self._json({"error": "JSON inválido"}, 400)

            if self.path == "/next":
                with engine.lock:
                    return self._json(engine.next_tokens(str(req.get("prompt", ""))))

            if self.path != "/generate":
                return self._json({"error": "not found"}, 404)

            seed = req.get("seed")
            params = dict(
                prompt=str(req.get("prompt", "")),
                max_new_tokens=max(1, min(int(req.get("max_new_tokens", 200)), MAX_NEW_TOKENS)),
                temperature=float(req.get("temperature", 0.8)),
                top_k=int(req.get("top_k", 50)) or None,
                top_p=float(req.get("top_p", 1.0)),
                seed=None if seed in (None, "") else int(seed),
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            t0, n = time.perf_counter(), 0
            with engine.lock:
                try:
                    for ev in engine.stream(**params):
                        if "text" in ev:
                            n += 1
                        if "done" in ev:
                            dt = time.perf_counter() - t0
                            ev.update(tokens=n, seconds=round(dt, 2), tok_per_s=round(n / dt, 1) if dt else None)
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # usuário clicou em "parar"

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="artifacts/base-3b/model_fp16.pt")
    p.add_argument("--tokenizer", default=None, help="padrão: o caminho gravado no checkpoint")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    print(f"carregando {args.ckpt} em {args.device}...")
    engine = Engine(args.ckpt, args.tokenizer, args.device)
    print(f"passo {engine.info['step']}, {engine.info['params'] / 1e6:.1f}M parâmetros")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"pronto: http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
