"""Amostra a mistura PT-BR (web filtrada + Wikipedia) para o tokenizer OU para o pré-treino.

Mistura padrão (ajuste em build_sources):
    ~90% FineWeb2-HQ por_Latn (web filtrada por qualidade)
         - sem domínios de outros países lusófonos (.pt, .ao, .mz, ...)
         - sem documentos com marcadores predominantes de português europeu
    ~10% Wikipedia PT (mesmo filtro de português europeu)

Saída em <out-dir>/{train,val}.{txt|jsonl}, com documentos disjuntos entre treino e val.
  --format txt   -> documentos separados por linha em branco (para treinar o tokenizer)
  --format jsonl -> um {"text": ..., "source": ...} por linha (para o pretokenize.py,
                    que precisa saber exatamente onde cada documento termina)

Exemplos:
    # amostra do tokenizer
    uv run python scripts/data/sample_mix.py --out-dir data/mix_sample --train-mb 50 --val-mb 2
    # corpus de pré-treino (~12 GB), no nó de login do NPAD (é só download)
    uv run python scripts/data/sample_mix.py --out-dir $DATA/raw --train-mb 12000 --val-mb 30 \
        --format jsonl --fw-files 0:220:4
"""

import argparse
import json
import random
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import regex

NON_BR_TLDS = (".pt", ".ao", ".mz", ".cv", ".gw", ".st", ".tl", ".mo")
_CONTROL = re.compile(r"[^\S\n\t ]|[\x00-\x08\x0b-\x1f\x7f-\x9f]")

PT_PT = regex.compile(
    r"\b(facto|factos|fenómenos?|económic\w*|académic\w*|António|género|"
    r"actual\w*|activ\w*|acção|acções|direcção|óptim\w*|equipa|equipas|"
    r"telemóvel|autocarro|comboio|ecrã|utilizador\w*|registo|percentagem|connosco|"
    r"para além d\w*|"
    r"(?:estou|está|estás|estão|estava|estavam|estamos) a \p{L}+r)\b",
    regex.IGNORECASE,
)
PT_BR = regex.compile(
    r"\b(fato|fatos|fenômenos?|econômic\w*|acadêmic\w*|Antônio|gênero|"
    r"atual\w*|ativ\w*|ação|ações|direção|ótim\w*|equipe|equipes|"
    r"celular|ônibus|trem|tela|usuári\w*|registro|porcentagem|"
    r"(?:estou|está|estão|estava|estavam|estamos) \p{L}+ndo)\b",
    regex.IGNORECASE,
)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub(lambda m: " " if m.group().isspace() else "", text)
    return text.strip()


def not_other_lusophone(doc) -> bool:
    host = urlparse(doc.get("url") or "").hostname or ""
    return not host.endswith(NON_BR_TLDS)


def looks_br(doc) -> bool:
    text = doc.get("text") or ""
    pt, br = len(PT_PT.findall(text)), len(PT_BR.findall(text))
    return not (pt >= 2 and pt > br)


@dataclass
class Source:
    name: str
    share: float
    path: str = ""
    config: str = ""
    text_field: str = "text"
    columns: list | None = None
    data_files: list | None = None  # parquet no Hub, lidos com pyarrow (um por vez)
    keep: Callable[[dict], bool] = lambda doc: True
    filters: list = field(default_factory=list)


def build_sources(fw_files):
    return [
        Source(
            name="fineweb2-hq",
            share=0.9,
            columns=["text", "url", "quality_score"],
            keep=lambda d: not_other_lusophone(d) and looks_br(d),
            data_files=[
                f"datasets/epfml/FineWeb2-HQ/por_Latn/000_{i:05d}.parquet"
                for i in fw_files
            ],
        ),
        Source(
            name="wikipedia-pt",
            share=0.1,
            path="wikimedia/wikipedia",
            config="20231101.pt",
            keep=looks_br,
        ),
    ]


def iter_parquet_hf(paths, columns, seed):
    """Lê parquet do Hub um arquivo e um row group por vez, só com as colunas pedidas."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rng = random.Random(seed)
    paths = list(paths)
    rng.shuffle(paths)
    for path in paths:
        try:
            f = fs.open(path, "rb", block_size=32 * 1024 * 1024)
        except FileNotFoundError:
            print(f"[aviso] não existe: {path}; pulando", flush=True)
            continue
        with f:
            pf = pq.ParquetFile(f)
            groups = list(range(pf.num_row_groups))
            rng.shuffle(groups)
            for g in groups:
                yield from pf.read_row_group(g, columns=columns).to_pylist()


def open_stream(src: Source, args):
    if src.data_files:
        return iter_parquet_hf(src.data_files, src.columns, args.seed)
    from datasets import load_dataset

    ds = load_dataset(src.path, src.config, split="train", streaming=True)
    return ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)


def write_doc(f, text, src_name, fmt):
    if fmt == "jsonl":
        f.write(
            json.dumps({"text": text, "source": src_name}, ensure_ascii=False) + "\n"
        )
    else:
        f.write(text + "\n\n")


def sample_source(src, targets, files, args):
    written = {"train": 0, "val": 0}
    stats = {"train": 0, "val": 0, "short": 0, "filtered": 0, "low_quality": 0}
    accepted = 0
    t0, last = time.perf_counter(), 0.0
    for doc in open_stream(src, args):
        if not src.keep(doc):
            stats["filtered"] += 1
            continue
        if (
            args.min_quality is not None
            and doc.get("quality_score") is not None
            and doc["quality_score"] < args.min_quality
        ):
            stats["low_quality"] += 1
            continue
        text = clean(doc[src.text_field])
        if len(text) < args.min_chars:
            stats["short"] += 1
            continue

        split = "val" if accepted % args.val_every == 0 else "train"
        accepted += 1
        if written[split] >= targets[split]:
            split = "train" if split == "val" else "val"
            if written[split] >= targets[split]:
                break
        write_doc(files[split], text, src.name, args.format)
        written[split] += len(text.encode("utf-8"))
        stats[split] += 1

        now = time.perf_counter() - t0
        if now - last > 60:
            last = now
            print(
                f"   {src.name}: {written['train'] / 2**20:,.0f} MB treino, "
                f"{written['val'] / 2**20:,.1f} MB val, {now / 60:.1f} min",
                flush=True,
            )

    stats["train_mb"] = written["train"] / 2**20
    stats["val_mb"] = written["val"] / 2**20
    for split in ("train", "val"):
        if written[split] < 0.95 * targets[split]:
            print(
                f"[aviso] {src.name}/{split}: só {written[split] / 2**20:.0f} MB de "
                f"{targets[split] / 2**20:.0f} MB (a fonte acabou; use mais arquivos)",
                flush=True,
            )
    return stats


def parse_range(s):
    a, b, c = (int(x) for x in s.split(":"))
    return range(a, b, c)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--train-mb", type=float, default=50.0)
    p.add_argument("--val-mb", type=float, default=2.0)
    p.add_argument("--format", choices=["txt", "jsonl"], default="txt")
    p.add_argument(
        "--fw-files",
        type=parse_range,
        default=parse_range("0:220:30"),
        help="índices dos parquet do FineWeb2-HQ, como início:fim:passo",
    )
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--min-chars", type=int, default=500)
    p.add_argument("--min-quality", type=float, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    args = p.parse_args()

    sources = build_sources(args.fw_files)
    assert abs(sum(s.share for s in sources) - 1.0) < 1e-6
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = "jsonl" if args.format == "jsonl" else "txt"
    files = {
        s: open(args.out_dir / f"{s}.{ext}", "w", encoding="utf-8")
        for s in ("train", "val")
    }

    report, t0 = [], time.perf_counter()
    try:
        for src in sources:
            targets = {
                "train": int(args.train_mb * src.share * 2**20),
                "val": int(args.val_mb * src.share * 2**20),
            }
            print(
                f"-> {src.name}: {targets['train'] / 2**20:,.1f} MB treino, {targets['val'] / 2**20:,.2f} MB val",
                flush=True,
            )
            report.append((src, sample_source(src, targets, files, args)))
    finally:
        for f in files.values():
            f.close()

    print(
        f"\n{'fonte':14s} {'treino':>10s} {'val':>9s} {'docs tr':>9s} {'docs val':>8s} "
        f"{'curtos':>8s} {'filtr.':>8s} {'qual.':>6s}"
    )
    for src, s in report:
        print(
            f"{src.name:14s} {s['train_mb']:8.1f}MB {s['val_mb']:7.2f}MB {s['train']:9d} {s['val']:8d} "
            f"{s['short']:8d} {s['filtered']:8d} {s['low_quality']:6d}"
        )
    print(f"\ntempo: {(time.perf_counter() - t0) / 60:.1f} min -> {args.out_dir}")


if __name__ == "__main__":
    main()
