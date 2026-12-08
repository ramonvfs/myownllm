"""Gera os gráficos do README a partir do metrics.jsonl gravado pelo train.py.

    uv run --group plot python scripts/plot_metrics.py artifacts/base-3b/metrics.jsonl --out docs/img

Saídas:
    loss.png   -> loss de treino e de validação por tokens vistos
    treino.png -> learning rate, norma do gradiente e throughput
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GRAY = "#2f5bd3", "#d9822b", "#6b6a66"


def smooth(xs, k=20):
    out, acc = [], []
    for x in xs:
        acc.append(x)
        if len(acc) > k:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return out


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/img"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.metrics.read_text().splitlines() if line.strip()]
    tr = [r for r in rows if "loss" in r]
    va = [r for r in rows if "val_loss" in r]
    gtok = lambda rs: [r["tokens"] / 1e9 for r in rs]  # noqa: E731

    # ---- loss
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(gtok(tr), [r["loss"] for r in tr], color=BLUE, alpha=0.2, lw=0.8)
    ax.plot(gtok(tr), smooth([r["loss"] for r in tr]), color=BLUE, lw=1.6, label="treino (média móvel)")
    ax.plot(gtok(va), [r["val_loss"] for r in va], "o-", color=ORANGE, ms=3, lw=1.4, label="validação")
    last = va[-1]
    ax.annotate(f"{last['val_loss']:.3f}", (last["tokens"] / 1e9, last["val_loss"]),
                xytext=(-10, 18), textcoords="offset points", ha="right", color=ORANGE)
    ax.set_yscale("log")
    ax.set_yticks([3, 4, 5, 6, 8, 10])
    ax.set_yticklabels(["3", "4", "5", "6", "8", "10"])
    ax.set_xlabel("tokens vistos (bilhões)")
    ax.set_ylabel("loss (cross-entropy, escala log)")
    ax.set_title("Curva de loss — base 98M, 4× V100")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(args.out / "loss.png")
    plt.close(fig)

    # ---- learning rate, norma do gradiente, throughput
    steps = [r["step"] for r in tr]
    fig, axs = plt.subplots(3, 1, figsize=(8, 7), dpi=150, sharex=True)
    axs[0].plot(steps, [r["lr"] * 1e4 for r in tr], color=BLUE)
    axs[0].set_ylabel("LR (×10⁻⁴)")
    axs[0].set_title("Dinâmica do treino")
    axs[1].plot(steps, [r["grad_norm"] for r in tr], color=GRAY, alpha=0.35, lw=0.8)
    axs[1].plot(steps, smooth([r["grad_norm"] for r in tr]), color=BLUE)
    axs[1].set_ylabel("norma do gradiente")
    axs[1].set_ylim(0, 1.0)
    axs[2].plot(steps, [r["tok_s"] / 1e3 for r in tr], color=GRAY, alpha=0.35, lw=0.8)
    axs[2].plot(steps, smooth([r["tok_s"] / 1e3 for r in tr]), color=BLUE)
    axs[2].set_ylabel("throughput (k tokens/s)")
    axs[2].set_xlabel("passo do otimizador")
    for ax in axs:
        style(ax)
    fig.tight_layout()
    fig.savefig(args.out / "treino.png")
    plt.close(fig)
    print(f"gráficos salvos em {args.out}/")


if __name__ == "__main__":
    main()
