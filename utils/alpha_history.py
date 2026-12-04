"""Record and visualize the learned global directional fusion weight (alpha)."""
from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path


def current_alpha(model):
    gates = [
        p
        for name, p in model.named_parameters()
        if name.rsplit(".", 1)[-1] == "fusion_gate_f"
    ]
    if not gates:
        return None  # Baseline without LDF has no learned alpha.
    if len(gates) != 1 or gates[0].ndim != 0:
        raise ValueError("Expected exactly one shared scalar fusion gate")
    return gates[0].detach().sigmoid().float().cpu().item()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def render_alpha_history_plot(output_dir: str | Path) -> Path | None:
    """Render alpha_history.png from alpha_history.csv (and alpha_checkpoints.csv if present)."""
    out_dir = Path(output_dir)
    csv_path = out_dir / "alpha_history.csv"
    if not csv_path.is_file():
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    epochs, steps, alphas = [], [], []
    with csv_path.open("r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                ep = int(row["epoch"])
                al = float(row["alpha"])
            except (KeyError, ValueError, TypeError):
                continue
            epochs.append(ep)
            alphas.append(al)
            gs = row.get("global_step", "")
            steps.append(int(gs) if gs != "" else None)

    if not epochs:
        return None

    ckpt_steps, ckpt_alphas = [], []
    ckpt_csv = out_dir / "alpha_checkpoints.csv"
    if ckpt_csv.is_file():
        with ckpt_csv.open("r", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                try:
                    ckpt_steps.append(int(row["global_step"]))
                    ckpt_alphas.append(float(row["alpha"]))
                except (KeyError, ValueError, TypeError):
                    continue

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    axes[0].plot(epochs, alphas, marker="o", linewidth=2, markersize=4, color="#2563eb", label=r"$\alpha$ (forward)")
    axes[0].plot(epochs, [1.0 - a for a in alphas], linestyle="--", linewidth=1.5, color="#dc2626", label=r"$1-\alpha$ (backward)")
    axes[0].axhline(0.5, color="#6b7280", linestyle=":", linewidth=1)
    axes[0].set_title("LDF Alpha vs Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weight")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    valid_step_pts = [(s, a) for s, a in zip(steps, alphas) if s is not None]
    if ckpt_steps:
        axes[1].scatter(ckpt_steps, ckpt_alphas, s=18, alpha=0.65, color="#0ea5e9", label="Checkpoint alpha")
    if valid_step_pts:
        xs, ys = zip(*valid_step_pts)
        axes[1].plot(xs, ys, marker="o", linewidth=2, markersize=4, color="#2563eb", label="Epoch alpha")
    axes[1].axhline(0.5, color="#6b7280", linestyle=":", linewidth=1)
    axes[1].set_title("LDF Alpha vs Global Step")
    axes[1].set_xlabel("Global Optimizer Step")
    axes[1].set_ylabel("Alpha")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_png = out_dir / "alpha_history.png"
    fd, tmp_png = tempfile.mkstemp(prefix=".alpha_history.", suffix=".png", dir=out_dir)
    os.close(fd)
    try:
        fig.savefig(tmp_png, format="png")
        os.replace(tmp_png, out_png)
    finally:
        plt.close(fig)
        if os.path.exists(tmp_png):
            os.unlink(tmp_png)
    return out_png


def record_initial_alpha(model, output_dir):
    """Record initial alpha at epoch=0, global_step=0 before training begins."""
    alpha = current_alpha(model)
    if alpha is None:
        return None
    out_dir = Path(output_dir)
    csv_path = out_dir / "alpha_history.csv"
    header = "epoch,global_step,alpha,one_minus_alpha"
    if csv_path.is_file():
        lines = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) > 1:
            return alpha  # Already has recorded history (resume case).
    _atomic_write_text(csv_path, f"{header}\n0,0,{alpha:.8f},{1.0 - alpha:.8f}\n")
    render_alpha_history_plot(out_dir)
    return alpha


def record_checkpoint_alpha(model, output_dir, epoch, global_step):
    """Record periodic/best/final checkpoint alpha without duplicating step rows on resume."""
    alpha = current_alpha(model)
    if alpha is None:
        return None
    out_dir = Path(output_dir)
    ckpt_csv = out_dir / "alpha_checkpoints.csv"
    header = "epoch,global_step,alpha,one_minus_alpha"
    rows = []
    if ckpt_csv.is_file():
        for line in ckpt_csv.read_text(encoding="utf-8").splitlines()[1:]:
            if not line.strip():
                continue
            parts = line.split(",")
            try:
                if int(parts[1]) < int(global_step):
                    rows.append(line)
            except (IndexError, ValueError):
                continue
    rows.append(f"{int(epoch)},{int(global_step)},{alpha:.8f},{1.0 - alpha:.8f}")
    _atomic_write_text(ckpt_csv, "\n".join([header, *rows]) + "\n")
    render_alpha_history_plot(out_dir)
    return alpha


def save_alpha_history(model, output_dir, epoch, global_step=None):
    """Legacy zero-based TXT and one-based CSV with actual optimizer step."""
    alpha = current_alpha(model)
    if alpha is None:
        return None
    out_dir = Path(output_dir)
    path = out_dir / "alpha_history.txt"

    # A resumed checkpoint can rewind training. Replace the current epoch and
    # discard stale later rows, without losing earlier recorded epochs.
    rows = []
    if epoch > 0 and path.exists():
        rows = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and int(line.split(",", 1)[0]) < epoch
        ]
    rows.append(f"{epoch}, {alpha:.8f}")
    _atomic_write_text(path, "\n".join(rows) + "\n")

    csv_path = out_dir / "alpha_history.csv"
    header = "epoch,global_step,alpha,one_minus_alpha"
    old = csv_path.read_text(encoding="utf-8").splitlines()[1:] if csv_path.exists() else []
    old = [
        line
        for line in old
        if line.strip() and int(line.split(",", 1)[0]) < epoch + 1
    ]
    old.append(f"{epoch + 1},{global_step if global_step is not None else ''},{alpha:.8f},{1.0 - alpha:.8f}")
    _atomic_write_text(csv_path, "\n".join([header, *old]) + "\n")
    render_alpha_history_plot(out_dir)
    return alpha
