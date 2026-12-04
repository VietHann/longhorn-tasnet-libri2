"""Record the learned global directional fusion weight once per epoch."""
from pathlib import Path


def current_alpha(model):
    gates = [p for name, p in model.named_parameters()
             if name.rsplit(".", 1)[-1] == "fusion_gate_f"]
    if not gates:
        return  # Baseline without LDF has no learned alpha.
    if len(gates) != 1 or gates[0].ndim != 0:
        raise ValueError("Expected exactly one shared scalar fusion gate")
    return gates[0].detach().sigmoid().float().cpu().item()


def save_alpha_history(model, output_dir, epoch, global_step=None):
    """Legacy zero-based TXT and one-based CSV with actual optimizer step."""
    alpha = current_alpha(model)
    if alpha is None:
        return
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

    csv_path = Path(output_dir) / 'alpha_history.csv'
    header = 'epoch,global_step,alpha,one_minus_alpha'
    old = csv_path.read_text(encoding='utf-8').splitlines()[1:] if csv_path.exists() else []
    old = [line for line in old if line.strip() and int(line.split(',', 1)[0]) < epoch + 1]
    old.append(f'{epoch + 1},{global_step if global_step is not None else ""},{alpha:.8f},{1-alpha:.8f}')
    tmp = csv_path.with_suffix('.tmp')
    tmp.write_text('\n'.join([header, *old]) + '\n', encoding='utf-8')
    tmp.replace(csv_path)
