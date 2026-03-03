"""Windowed analysis of reentrant transformer training logs.

Parses the training output file and produces windowed summaries
of BPT, correction effectiveness, error prediction, and retro coverage.

Usage:
    python reentrant_transformers/analyze_training.py <log_file> [--windows N]

Example:
    python reentrant_transformers/analyze_training.py training_output.log
    python reentrant_transformers/analyze_training.py training_output.log --windows 20
"""
import argparse
import re
import sys
from dataclasses import dataclass, field


@dataclass
class StepMetrics:
    step: int = 0
    fwd_bpt: float = 0.0
    cor_bpt: float = 0.0
    delta: float = 0.0
    best_cor: float = 0.0
    win: float = 0.0
    harm: float = 0.0
    err_pred_acc: float = 0.0
    retro_coverage: float = 0.0
    fwd_acc: float = 0.0
    cor_acc: float = 0.0
    acc_delta: float = 0.0


def parse_log(path: str) -> list[StepMetrics]:
    """Parse training output into per-step metrics."""
    entries = []
    current = None

    # Patterns
    p_step = re.compile(r'Step (\d+) \|')
    p_bpt = re.compile(r'BPT: fwd=([\d.]+) cor=([\d.]+) d=([+\-][\d.]+) \| best_cor=([\d.]+)')
    p_corr = re.compile(r'Correction: win=([\d.]+)% harm=([\d.]+)%')
    p_gate = re.compile(r'err_pred_acc=([\d.]+)%')
    p_retro = re.compile(r'Retro: coverage=([\d.]+)%')
    p_mtp1 = re.compile(r'MTP \+1:.*acc fwd=([\d.]+)% cor=([\d.]+)% ad=\+?([\d.]+)%.*win=([\d.]+)% harm=([\d.]+)%')

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            m = p_step.search(line)
            if m:
                if current and current.step > 0:
                    entries.append(current)
                current = StepMetrics(step=int(m.group(1)))

            if current is None:
                continue

            m = p_bpt.search(line)
            if m:
                current.fwd_bpt = float(m.group(1))
                current.cor_bpt = float(m.group(2))
                current.delta = float(m.group(3))
                current.best_cor = float(m.group(4))

            m = p_corr.search(line)
            if m:
                current.win = float(m.group(1))
                current.harm = float(m.group(2))

            m = p_gate.search(line)
            if m:
                current.err_pred_acc = float(m.group(1))

            m = p_retro.search(line)
            if m:
                current.retro_coverage = float(m.group(1))

            m = p_mtp1.search(line)
            if m:
                current.fwd_acc = float(m.group(1))
                current.cor_acc = float(m.group(2))
                current.acc_delta = float(m.group(3))

    if current and current.step > 0:
        entries.append(current)

    return entries


def print_windowed(entries: list[StepMetrics], n_windows: int = 10):
    """Print windowed summary table."""
    if not entries:
        print("No entries found.")
        return

    window_size = max(1, len(entries) // n_windows)
    windows = []
    for i in range(0, len(entries), window_size):
        chunk = entries[i:i + window_size]
        if len(chunk) < window_size // 2 and windows:
            # Merge small trailing window into last
            windows[-1].extend(chunk)
        else:
            windows.append(chunk)

    def avg(vals):
        return sum(vals) / len(vals) if vals else 0.0

    print(f"\n{'='*120}")
    print(f"Training Analysis: {len(entries)} log entries, steps {entries[0].step}-{entries[-1].step}")
    print(f"{'='*120}")

    # BPT + Delta table
    print(f"\n--- BPT & Correction Delta ---")
    print(f"{'Window':<8} {'Steps':<16} {'N':>4}  {'fwd BPT':>8} {'cor BPT':>8} {'delta':>7} {'best_cor':>9} {'peak_cor':>9}")
    print("-" * 85)
    for i, chunk in enumerate(windows):
        step_range = f"{chunk[0].step}-{chunk[-1].step}"
        print(f"W{i+1:<6} {step_range:<16} {len(chunk):>4}  "
              f"{avg([e.fwd_bpt for e in chunk]):>8.3f} "
              f"{avg([e.cor_bpt for e in chunk]):>8.3f} "
              f"{avg([e.delta for e in chunk]):>+7.3f} "
              f"{min(e.best_cor for e in chunk):>9.3f} "
              f"{max(e.cor_bpt for e in chunk):>9.3f}")

    # Win/Harm table
    print(f"\n--- Correction Effectiveness ---")
    print(f"{'Window':<8} {'Steps':<16} {'win%':>6} {'harm%':>6} {'w/h':>6} {'fwd_acc':>8} {'cor_acc':>8} {'acc_d':>6}")
    print("-" * 75)
    for i, chunk in enumerate(windows):
        step_range = f"{chunk[0].step}-{chunk[-1].step}"
        w = avg([e.win for e in chunk])
        h = avg([e.harm for e in chunk])
        wh = w / h if h > 0.01 else float('inf')
        print(f"W{i+1:<6} {step_range:<16} "
              f"{w:>5.1f}% {h:>5.1f}% {wh:>5.1f}x "
              f"{avg([e.fwd_acc for e in chunk]):>7.1f}% "
              f"{avg([e.cor_acc for e in chunk]):>7.1f}% "
              f"{avg([e.acc_delta for e in chunk]):>+5.1f}%")

    # Error Prediction + Retro Coverage
    print(f"\n--- Error Prediction & Retro Coverage ---")
    print(f"{'Window':<8} {'Steps':<16} {'err_pred':>8} {'fwd_err':>8} {'margin':>8} {'retro_cov':>10}")
    print("-" * 70)
    for i, chunk in enumerate(windows):
        step_range = f"{chunk[0].step}-{chunk[-1].step}"
        epa = avg([e.err_pred_acc for e in chunk])
        # Forward error rate = 100 - fwd_acc (trivial baseline)
        fwd_err = avg([100.0 - e.fwd_acc for e in chunk])
        margin = epa - fwd_err
        retro = avg([e.retro_coverage for e in chunk])
        print(f"W{i+1:<6} {step_range:<16} "
              f"{epa:>7.1f}% {fwd_err:>7.1f}% {margin:>+7.1f}% "
              f"{retro:>9.1f}%")

    # Summary
    first_w = windows[0]
    last_w = windows[-1]
    print(f"\n--- Start vs End ---")
    print(f"  fwd BPT:    {avg([e.fwd_bpt for e in first_w]):.3f} -> {avg([e.fwd_bpt for e in last_w]):.3f}")
    print(f"  cor BPT:    {avg([e.cor_bpt for e in first_w]):.3f} -> {avg([e.cor_bpt for e in last_w]):.3f}")
    print(f"  delta:      {avg([e.delta for e in first_w]):+.3f} -> {avg([e.delta for e in last_w]):+.3f}")
    w0, h0 = avg([e.win for e in first_w]), avg([e.harm for e in first_w])
    w1, h1 = avg([e.win for e in last_w]), avg([e.harm for e in last_w])
    print(f"  win/harm:   {w0:.1f}%/{h0:.1f}% ({w0/h0 if h0>0.01 else 0:.1f}x) -> {w1:.1f}%/{h1:.1f}% ({w1/h1 if h1>0.01 else 0:.1f}x)")
    print(f"  err_pred:   {avg([e.err_pred_acc for e in first_w]):.1f}% -> {avg([e.err_pred_acc for e in last_w]):.1f}%")
    print(f"  retro_cov:  {avg([e.retro_coverage for e in first_w]):.1f}% -> {avg([e.retro_coverage for e in last_w]):.1f}%")
    epa0 = avg([e.err_pred_acc for e in first_w])
    ferr0 = avg([100.0 - e.fwd_acc for e in first_w])
    epa1 = avg([e.err_pred_acc for e in last_w])
    ferr1 = avg([100.0 - e.fwd_acc for e in last_w])
    print(f"  err margin: {epa0 - ferr0:+.1f}pp -> {epa1 - ferr1:+.1f}pp (above trivial baseline)")
    print()


def main():
    parser = argparse.ArgumentParser(description="Analyze reentrant transformer training logs")
    parser.add_argument("log_file", help="Path to training output log file")
    parser.add_argument("--windows", type=int, default=10, help="Number of windows (default: 10)")
    args = parser.parse_args()

    entries = parse_log(args.log_file)
    if not entries:
        print(f"No training entries found in {args.log_file}", file=sys.stderr)
        sys.exit(1)

    print_windowed(entries, args.windows)


if __name__ == "__main__":
    main()
