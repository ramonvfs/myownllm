"""Leitura dos tokens pré-tokenizados (arquivos .bin de uint16) para o treino.

Cada batch sorteia B janelas aleatórias de T+1 tokens: os T primeiros são a entrada
e os T últimos (deslocados de 1) são os alvos. Os documentos já vêm separados por
<|endoftext|>, então uma janela pode atravessar documentos.

O sorteio é DETERMINÍSTICO em função de (seed, rank, passo, micro-passo). Com isso o
resume não precisa guardar estado do dataloader: retomar no passo 1234 reproduz
exatamente os mesmos batches que o run original veria.
"""

import json
from pathlib import Path

import numpy as np
import torch


class TokenLoader:
    def __init__(self, bin_path, batch_size, block_size, device, seed=1337, rank=0):
        self.bin_path = str(bin_path)
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = torch.device(device)
        self.seed = seed
        self.rank = rank
        n = len(np.memmap(self.bin_path, dtype=np.uint16, mode="r"))
        if n <= block_size + 1:
            raise ValueError(
                f"{bin_path} tem só {n} tokens (precisa de > block_size + 1)"
            )
        self.n_tokens = n

    def _generator(self, step, micro):
        g = torch.Generator()
        g.manual_seed(self.seed + 1_000_003 * self.rank + 7_919 * step + micro)
        return g

    def get_batch(self, step, micro=0):
        data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        T = self.block_size
        ix = torch.randint(
            self.n_tokens - T - 1,
            (self.batch_size,),
            generator=self._generator(step, micro),
        )
        x = torch.stack(
            [torch.from_numpy(data[i : i + T].astype(np.int64)) for i in ix.tolist()]
        )
        y = torch.stack(
            [
                torch.from_numpy(data[i + 1 : i + 1 + T].astype(np.int64))
                for i in ix.tolist()
            ]
        )
        if self.device.type == "cuda":
            # memória "pinned" permite a cópia assíncrona CPU->GPU (non_blocking)
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        return x, y


def load_meta(data_dir):
    """meta.json gravado pelo pretokenize.py (vocab, eot, bytes por token...)."""
    p = Path(data_dir) / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
