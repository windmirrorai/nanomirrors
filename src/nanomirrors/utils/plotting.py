import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_training_history(history: dict) -> Figure:
    """Plot the dictionary returned by trainer.train(); return a Matplotlib figure.

    Training loss, validation loss, and each metric get separate panels.
    All curves use the recorded training steps, without smoothing.
    """
    train_losses = history.get("train_losses", [])
    val_losses = history.get("val_losses", [])
    metrics_history = history.get("metrics_history", [])
    if not (train_losses or val_losses or metrics_history):
        raise ValueError("Training history is empty.")

    metric_keys = sorted({
        (category, name)
        for record in metrics_history
        for category, metrics in record.items()
        if category != "step"
        for name in metrics
    })
    loss_series = [
        (records, key, title)
        for records, key, title in (
            (train_losses, "train_loss", "Training loss"),
            (val_losses, "val_loss", "Validation loss"),
        )
        if records
    ]
    n_panels = len(loss_series) + len(metric_keys)
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(8, 3 * n_panels), sharex=True,
        squeeze=False, layout="constrained",
    )
    axes = axes[:, 0]

    for ax, (records, key, title) in zip(axes, loss_series):
        ax.plot(
            [record["step"] for record in records],
            [record[key] for record in records],
            marker="." if key == "val_loss" else None,
            color="tab:orange" if key == "val_loss" else "tab:blue",
        )
        ax.set_title(title)
        ax.set_ylabel("Loss")

    for ax, (category, name) in zip(axes[len(loss_series):], metric_keys):
        records = [record for record in metrics_history if name in record.get(category, {})]
        ax.plot(
            [record["step"] for record in records],
            [record[category][name] for record in records], marker=".",
        )
        ax.set_title(f"Validation: {category}.{name}")
        ax.set_ylabel("Value")

    for ax in axes:
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Training step")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, help="Path to training_history.json.")
    parser.add_argument("-o", "--output", type=Path, help="Output image; defaults to the input path with a .png suffix.")
    args = parser.parse_args()

    with args.history.open() as f:
        history = json.load(f)
    fig = plot_training_history(history)
    output = args.output or args.history.with_suffix(".png")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {output}")
