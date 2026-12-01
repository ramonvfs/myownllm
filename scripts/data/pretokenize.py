"""Pré-tokeniza um JSONL (um documento por linha, campo "text") num arquivo .bin de uint16.

Cada documento vira encode_ordinary(texto) + [<|endoftext|>]. O <|endoftext|> entra
como id, nunca como texto: um documento que contenha a string literal "<|endoftext|>"
não consegue produzir um fim de documento falso.

O trabalho é dividido entre processos (multiprocessing): cada processo carrega o seu
próprio tokenizer (e o seu cache) e codifica documentos independentes. A ordem dos
documentos é preservada.

Uso (rode em um nó de CPU, não no nó de login):
    uv run python scripts/data/pretokenize.py --tokenizer data/tokenizer/ptbr16k_50mb.model \
        --input $DATA/raw/train.jsonl --output-dir $DATA/shards --split train --workers 32
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from myownllm.tokenizer.bpe import BPETokenizer

EOT = "<|endoftext|>"
_tok = None
_eot_id = None


def _init_worker(tokenizer_path):
    global _tok, _eot_id
    _tok = BPETokenizer()
    _tok.load(tokenizer_path)
    if EOT not in _tok.special_tokens:
        raise ValueError(f"o tokenizer {tokenizer_path} não tem {EOT}")
    _eot_id = _tok.special_tokens[EOT]


def _encode_line(line):
    doc = json.loads(line)
    text = doc["text"]
    ids = _tok.encode_ordinary(text)
    ids.append(_eot_id)
    return np.asarray(ids, dtype=np.uint16), len(text.encode("utf-8"))


def _batches(path, n):
    """Lê o JSONL em blocos de n linhas. Importante: o Pool.imap consome o iterador inteiro
    o mais rápido que pode, sem limite; com um arquivo de 12 GB isso estoura a memória.
    Mandando um bloco por vez, a memória fica limitada ao tamanho do bloco."""
    batch = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                batch.append(line)
                if len(batch) == n:
                    yield batch
                    batch = []
    if batch:
        yield batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument(
        "--input", type=Path, required=True, help="JSONL com um campo 'text' por linha"
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", required=True, choices=["train", "val"])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument(
        "--flush-tokens",
        type=int,
        default=16_000_000,
        help="grava em blocos deste tamanho",
    )
    p.add_argument(
        "--docs-per-batch",
        type=int,
        default=20_000,
        help="documentos em memória por vez",
    )
    args = p.parse_args()

    # confere o tokenizer no processo principal também (e pega vocab/eot para o meta.json)
    _init_worker(args.tokenizer)
    vocab_size = len(_tok.vocab)
    if vocab_size > 65536:
        raise ValueError(f"vocab de {vocab_size} não cabe em uint16")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{args.split}.bin"
    tmp_path = out_path.with_suffix(".bin.tmp")

    n_docs = n_tokens = n_bytes = 0
    buf, buf_tokens = [], 0
    t0 = time.perf_counter()
    with (
        open(tmp_path, "wb") as fout,
        mp.Pool(
            args.workers, initializer=_init_worker, initargs=(args.tokenizer,)
        ) as pool,
    ):
        for lines in _batches(args.input, args.docs_per_batch):
            for arr, nb in pool.imap(_encode_line, lines, chunksize=64):
                buf.append(arr)
                buf_tokens += len(arr)
                n_docs += 1
                n_tokens += len(arr)
                n_bytes += nb
            if buf_tokens >= args.flush_tokens:
                np.concatenate(buf).tofile(fout)
                buf, buf_tokens = [], 0
                dt = time.perf_counter() - t0
                print(
                    f"{n_docs:>10,} docs  {n_tokens / 1e6:>9.1f}M tokens  "
                    f"{n_bytes / dt / 1e6:6.1f} MB/s  {dt / 60:6.1f} min",
                    flush=True,
                )
        if buf:
            np.concatenate(buf).tofile(fout)
    os.replace(tmp_path, out_path)  # só aparece com o nome final quando está completo

    dt = time.perf_counter() - t0
    split_meta = {
        "docs": n_docs,
        "tokens": n_tokens,
        "text_bytes": n_bytes,
        "bytes_per_token": n_bytes / max(n_tokens, 1),
        "seconds": round(dt, 1),
        "input": str(args.input),
    }
    meta_path = args.output_dir / "meta.json"
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    meta.update(
        {
            "vocab_size": vocab_size,
            "eot_id": _eot_id,
            "tokenizer": str(args.tokenizer),
            "dtype": "uint16",
        }
    )
    meta.setdefault("splits", {})[args.split] = split_meta
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\n{args.split}: {n_docs:,} docs, {n_tokens:,} tokens, "
        f"{split_meta['bytes_per_token']:.2f} bytes/token, {dt / 60:.1f} min -> {out_path}"
    )


if __name__ == "__main__":
    main()
