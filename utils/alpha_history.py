"""Record the learned global directional fusion weight once per epoch."""
from pathlib import Path


def save_alpha_history(model, output_dir, epoch):
    """Write a zero-based completed epoch; call only on the main rank."""
    gates = [p for name, p in model.named_parameters()
             if name.rsplit(".", 1)[-1] == "fusion_gate_f"]
    if not gates:
        return  # Baseline without LDF has no learned alpha.
    if len(gates) != 1 or gates[0].ndim != 0:
        raise ValueError("Expected exactly one shared scalar fusion gate")
    alpha = gates[0].detach().sigmoid().float().cpu().item()
    path = Path(output_dir) / "alpha_history.txt"
    path.parent.mkdir(parents=True, exist_ok=True)

    # A resumed checkpoint can rewind training. Replace the current epoch and
    # discard stale later rows, without losing earlier recorded epochs.
    rows = []
    if epoch > 0 and path.exists():
        rows = [line for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and int(line.split(",", 1)[0]) < epoch]
    rows.append(f"{epoch}, {alpha:.8f}")
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    temp.replace(path)
