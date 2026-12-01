"""Treino do GPT, com as chaves das otimizações (para a tabela de ablação) e checkpoint à prova de preempção.

Uma GPU:
    uv run python scripts/train.py --preset small --data-dir $DATA/shards --out-dir $DATA/runs/small-dev \
        --batch-size 16 --tokens-per-step 131072 --max-tokens 2e8

Várias GPUs no mesmo nó (DDP):
    uv run torchrun --standalone --nproc_per_node=4 scripts/train.py --preset base ...

Medir throughput de uma configuração (uma linha da tabela de ablação; não salva checkpoint):
    uv run python scripts/train.py --preset small --data-dir $DATA/shards --out-dir $DATA/bench \
        --dtype fp32 --no-tf32 --attn manual --benchmark 30

Preempção no NPAD (PreemptMode=CANCEL, GraceTime=0): o job pode morrer a qualquer momento,
sem aviso. Por isso:
  * checkpoint a cada --ckpt-minutes, gravado de forma atômica (tmp + os.replace),
    mantendo o anterior (ckpt_prev.pt) caso o mais novo esteja corrompido;
  * ao iniciar, se --out-dir já tem checkpoint, o treino CONTINUA de onde parou.
    Ressubmeter exatamente o mesmo comando é seguro.
  * os batches são função determinística do passo (ver data.py), então o resume
    reproduz o mesmo fluxo de dados.
"""

import argparse
import json
import math
import os
import signal
import statistics
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from myownllm.data import TokenLoader, load_meta
from myownllm.model import GPT, build_config

# pico denso em 16 bits (tensor cores) por GPU, em TFLOP/s; usado como denominador do MFU
PEAK_TFLOPS = {"V100": 125.0, "A100": 312.0, "H100": 989.0, "H200": 989.0}


# ---------------------------------------------------------------------------- argumentos

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # dados e saída
    p.add_argument("--data-dir", type=Path, required=True, help="pasta com train.bin, val.bin e meta.json")
    p.add_argument("--out-dir", type=Path, required=True)
    # modelo
    p.add_argument("--preset", default="small", choices=["tiny", "small", "base"])
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "manual"])
    # batch e duração
    p.add_argument("--batch-size", type=int, default=16, help="micro-batch por GPU")
    p.add_argument("--tokens-per-step", type=int, default=524_288, help="tokens por passo do otimizador (todas as GPUs)")
    p.add_argument("--max-tokens", type=float, default=None, help="ex.: 3e9")
    p.add_argument("--max-steps", type=int, default=None)
    # otimizador
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=None, help="padrão: 3%% dos passos")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # otimizações de performance (as linhas da tabela)
    p.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"],
                   help="auto: bf16 se a GPU tiver bf16 de verdade (Ampere+), senão fp16")
    p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fused-adam", action=argparse.BooleanOptionalAction, default=True)
    # avaliação, logs, checkpoint
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-minutes", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--peak-tflops", type=float, default=None, help="sobrescreve a tabela de picos para o MFU")
    # benchmark
    p.add_argument("--benchmark", type=int, default=0, help="mede N passos e sai (sem eval/checkpoint)")
    p.add_argument("--benchmark-warmup", type=int, default=10, help="passos descartados (compile, autotune)")
    p.add_argument("--tag", default="", help="rótulo livre gravado no benchmark.jsonl")
    return p.parse_args()


# ------------------------------------------------------------------------------- setup

def setup_distributed():
    if int(os.environ.get("RANK", -1)) == -1:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return False, 0, 0, 1, torch.device(device)
    dist.init_process_group(backend="nccl")
    rank, local_rank, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world, torch.device(f"cuda:{local_rank}")


def resolve_dtype(name, device):
    if device.type != "cuda":
        return "fp32"
    if name != "auto":
        return name
    # is_bf16_supported() devolve True na V100 (emulado e lento!); o que importa é ter tensor cores bf16
    major, _ = torch.cuda.get_device_capability(device)
    return "bf16" if major >= 8 else "fp16"


def peak_flops(device, override):
    if override:
        return override * 1e12
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device)
    for key, tf in PEAK_TFLOPS.items():
        if key in name:
            return tf * 1e12
    return None


def lr_at(step, max_steps, warmup, base_lr, min_lr):
    """Warmup linear seguido de decaimento cosseno até min_lr."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (base_lr - min_lr)


# --------------------------------------------------------------------------- checkpoint

def save_checkpoint(out_dir, state):
    """Gravação atômica: nunca deixa um ckpt_latest.pt pela metade."""
    latest, prev, tmp = out_dir / "ckpt_latest.pt", out_dir / "ckpt_prev.pt", out_dir / "ckpt.tmp"
    torch.save(state, tmp)
    if latest.exists():
        os.replace(latest, prev)
    os.replace(tmp, latest)


def load_checkpoint(out_dir):
    for name in ("ckpt_latest.pt", "ckpt_prev.pt"):
        path = out_dir / name
        if not path.exists():
            continue
        try:
            return torch.load(path, map_location="cpu", weights_only=False), path
        except Exception as e:  # arquivo corrompido: tenta o anterior
            print(f"[aviso] não consegui ler {path}: {e}", flush=True)
    return None, None


# ----------------------------------------------------------------------------- principal

def main():
    args = parse_args()
    ddp, rank, local_rank, world, device = setup_distributed()
    master = rank == 0
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        if master:
            print(msg, flush=True)

    # --- precisão numérica
    dtype_name = resolve_dtype(args.dtype, device)
    ptdtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    autocast = (torch.autocast(device_type="cuda", dtype=ptdtype)
                if device.type == "cuda" and dtype_name != "fp32" else nullcontext())

    # --- dados
    meta = load_meta(args.data_dir)
    vocab_size = meta.get("vocab_size", 16384)
    vocab_padded = ((vocab_size + 63) // 64) * 64     # múltiplo de 64: matmul mais rápida
    bytes_per_token = meta.get("splits", {}).get("val", {}).get("bytes_per_token")
    train_loader = TokenLoader(args.data_dir / "train.bin", args.batch_size, args.block_size, device,
                               seed=args.seed, rank=rank)
    val_loader = TokenLoader(args.data_dir / "val.bin", args.batch_size, args.block_size, device,
                             seed=args.seed + 999, rank=0)

    # --- modelo
    torch.manual_seed(args.seed)
    cfg = build_config(args.preset, vocab_size=vocab_padded, block_size=args.block_size,
                       dropout=args.dropout, attn_impl=args.attn)
    raw_model = GPT(cfg).to(device)

    # --- tamanho do passo
    tokens_per_micro = args.batch_size * args.block_size * world
    if args.tokens_per_step % tokens_per_micro:
        raise SystemExit(f"--tokens-per-step ({args.tokens_per_step}) precisa ser múltiplo de "
                         f"batch*block*gpus = {tokens_per_micro}")
    accum = args.tokens_per_step // tokens_per_micro
    if args.benchmark:
        max_steps = args.benchmark_warmup + args.benchmark
    elif args.max_steps:
        max_steps = args.max_steps
    elif args.max_tokens:
        max_steps = math.ceil(args.max_tokens / args.tokens_per_step)
    else:
        raise SystemExit("defina --max-tokens, --max-steps ou --benchmark")
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(0.03 * max_steps))
    min_lr = args.lr * args.min_lr_ratio

    optimizer, fused_used = raw_model.configure_optimizer(
        args.lr, args.weight_decay, (args.beta1, args.beta2), args.fused_adam, device.type)
    # GradScaler só faz algo em fp16 (evita underflow dos gradientes); em bf16/fp32 é transparente
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype_name == "fp16"))

    # --- resume
    step, tokens_seen, best_val, train_seconds = 0, 0, float("inf"), 0.0
    if not args.benchmark:
        ckpt, path = load_checkpoint(args.out_dir)
        if ckpt is not None:
            saved = dict(ckpt["model_config"])
            current = asdict(cfg)
            saved.pop("attn_impl", None), current.pop("attn_impl", None)   # trocar o kernel é permitido
            if saved != current:
                raise SystemExit(f"checkpoint em {path} é de outra arquitetura:\n{saved}\n!=\n{current}")
            raw_model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt["scaler"] and scaler.is_enabled():   # vazio quando o run anterior não era fp16
                scaler.load_state_dict(ckpt["scaler"])
            step, tokens_seen = ckpt["step"], ckpt["tokens_seen"]
            best_val, train_seconds = ckpt.get("best_val", best_val), ckpt.get("train_seconds", 0.0)
            log(f"retomando de {path}: passo {step}, {tokens_seen / 1e6:.1f}M tokens")
            del ckpt

    model = torch.compile(raw_model) if args.compile else raw_model
    if ddp:
        model = DDP(model, device_ids=[local_rank])

    n_params = raw_model.num_params()
    flops_tok = raw_model.flops_per_token()
    peak = peak_flops(device, args.peak_tflops)
    log(f"modelo {args.preset}: {n_params / 1e6:.1f}M parâmetros (vocab {vocab_size} -> {vocab_padded}), "
        f"{flops_tok / 1e6:.0f} MFLOPs/token")
    log(f"device {device} x{world}, dtype {dtype_name}, tf32 {args.tf32}, attn {args.attn}, "
        f"compile {args.compile}, fused_adam {fused_used}")
    log(f"{args.tokens_per_step:,} tokens/passo = {args.batch_size} x {args.block_size} x {world} GPU x {accum} accum; "
        f"{max_steps} passos, warmup {warmup}")

    # --- parada limpa em scancel (SIGTERM) / Ctrl+C; a preempção do NPAD não avisa
    stop = {"flag": False}

    def _handler(signum, frame):
        stop["flag"] = True
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, _handler)

    metrics_f = open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8") if master and not args.benchmark else None

    def write_metrics(rec):
        if metrics_f:
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()

    def checkpoint_state():
        return {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "best_val": best_val,
            "train_seconds": train_seconds,
            "model_config": asdict(cfg),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "meta": meta,
        }

    @torch.no_grad()
    def evaluate():
        raw_model.eval()
        losses = []
        for i in range(args.eval_iters):
            x, y = val_loader.get_batch(step=i)          # sempre os mesmos batches: curvas comparáveis
            with autocast:
                _, loss = raw_model(x, y)
            losses.append(loss.item())
        raw_model.train()
        return sum(losses) / len(losses)

    # ------------------------------------------------------------------------- laço
    raw_model.train()
    last_ckpt = time.time()
    bench_dts = []
    while step < max_steps:
        if stop["flag"]:
            log("sinal recebido: salvando e saindo")
            break

        if not args.benchmark and master and (step % args.eval_every == 0):
            vl = evaluate()
            rec = {"step": step, "tokens": tokens_seen, "val_loss": vl}
            if bytes_per_token:
                rec["val_bpb"] = vl / math.log(2) / bytes_per_token
            best_val = min(best_val, vl)
            write_metrics(rec)
            log(f"[eval] passo {step}: val_loss {vl:.4f}" + (f"  bpb {rec['val_bpb']:.4f}" if "val_bpb" in rec else ""))

        lr = lr_at(step, max_steps, warmup, args.lr, min_lr) if not args.benchmark else args.lr
        for g in optimizer.param_groups:
            g["lr"] = lr

        t0 = time.perf_counter()
        loss_accum = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = train_loader.get_batch(step, micro)
            # em DDP, só sincroniza os gradientes no último micro-batch do acúmulo
            sync_ctx = model.no_sync() if (ddp and micro < accum - 1) else nullcontext()
            with sync_ctx:
                with autocast:
                    _, loss = model(x, y)
                loss = loss / accum
                loss_accum += loss.detach()
                scaler.scale(loss).backward()

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        else:
            grad_norm = torch.zeros(())
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        step += 1
        tokens_seen += args.tokens_per_step
        train_seconds += dt

        if args.benchmark and step > args.benchmark_warmup:
            bench_dts.append(dt)

        if step % args.log_every == 0 or step == max_steps:
            if ddp:
                dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
            tok_s = args.tokens_per_step / dt
            mfu = flops_tok * tok_s / (peak * world) if peak else None
            mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            rec = {"step": step, "tokens": tokens_seen, "loss": loss_accum.item(), "lr": lr,
                   "grad_norm": float(grad_norm), "dt_ms": dt * 1000, "tok_s": tok_s, "mfu": mfu, "mem_gb": mem}
            write_metrics(rec)
            log(f"passo {step:6d}/{max_steps} | loss {rec['loss']:.4f} | lr {lr:.2e} | norm {rec['grad_norm']:.2f} | "
                f"{dt * 1000:7.1f} ms | {tok_s / 1e3:8.1f}k tok/s" + (f" | MFU {mfu * 100:5.1f}%" if mfu else "")
                + f" | {mem:.1f} GB")

        if master and not args.benchmark and (time.time() - last_ckpt) > args.ckpt_minutes * 60:
            save_checkpoint(args.out_dir, checkpoint_state())
            last_ckpt = time.time()
            log(f"checkpoint salvo no passo {step}")

    # ------------------------------------------------------------------------ fim
    if args.benchmark:
        if master and bench_dts:
            med = statistics.median(bench_dts)
            tok_s = args.tokens_per_step / med
            rec = {
                "tag": args.tag, "preset": args.preset, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "world": world, "dtype": dtype_name, "tf32": args.tf32, "attn": args.attn, "compile": args.compile,
                "fused_adam": fused_used, "batch_size": args.batch_size, "block_size": args.block_size,
                "vocab": vocab_padded, "ms_step": med * 1000, "tok_s": tok_s,
                "mfu": flops_tok * tok_s / (peak * world) if peak else None,
                "mem_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0,
            }
            with open(args.out_dir / "benchmark.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            log("BENCHMARK " + json.dumps(rec))
    else:
        if master:
            if step >= max_steps:
                vl = evaluate()
                rec = {"step": step, "tokens": tokens_seen, "val_loss": vl}
                if bytes_per_token:
                    rec["val_bpb"] = vl / math.log(2) / bytes_per_token
                write_metrics(rec)
                log(f"[eval final] val_loss {vl:.4f}" + (f"  bpb {rec['val_bpb']:.4f}" if "val_bpb" in rec else ""))
            save_checkpoint(args.out_dir, checkpoint_state())
            log(f"checkpoint final no passo {step} ({train_seconds / 3600:.2f} h de treino)")
            if step >= max_steps:
                (args.out_dir / "DONE").write_text(f"{step}\n")
    if metrics_f:
        metrics_f.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
