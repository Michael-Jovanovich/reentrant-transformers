"""Training monitor for Reentrant Transformer.

Provides:
- TrainingMonitor: writes metrics to JSON for GUI consumption
- MonitorGUI: Tkinter GUI displaying training progress
- check_stop_requested / request_stop: training stop coordination
"""
import argparse
import collections
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import ttk


CONTROL_FILE = Path("training_control.json")
SENTINEL_BEST_LOSS = 1e9


def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isinf(obj):
            return SENTINEL_BEST_LOSS if obj > 0 else -SENTINEL_BEST_LOSS
        if math.isnan(obj):
            return 0.0
    return obj


def request_stop() -> None:
    CONTROL_FILE.write_text(json.dumps({'command': 'stop_and_save'}))


def check_stop_requested() -> bool:
    if not CONTROL_FILE.exists():
        return False
    try:
        data = json.loads(CONTROL_FILE.read_text())
        if data.get('command') == 'stop_and_save':
            CONTROL_FILE.unlink()
            return True
    except (json.JSONDecodeError, KeyError):
        pass
    return False


@dataclass
class TrainingState:
    epoch: int = 0
    global_step: int = 0

    # BPT metrics
    fwd_bpt: float = 0.0
    retro_bpt: float = 0.0
    corr_bpt: float = 0.0
    corr_delta: float = 0.0

    # Correction effectiveness
    win_rate: float = 0.0
    harm_rate: float = 0.0
    fwd_error_rate: float = 0.0
    corr_error_rate: float = 0.0

    # Retro coverage
    retro_coverage: float = 0.0

    # Error gate
    gate_acc: float = 0.0

    # Learning rate
    perplexity: float = 0.0

    # Multi-token prediction
    active_horizon: int = 1
    mtp_horizons: dict = field(default_factory=dict)

    # Iterative correction
    iter_metrics: list = field(default_factory=list)

    # Best metrics
    best_fwd_bpt: float = SENTINEL_BEST_LOSS
    best_corr_bpt: float = SENTINEL_BEST_LOSS

    # Rolling peak (worst) over recent window
    peak_fwd_bpt: float = 0.0
    peak_corr_bpt: float = 0.0

    elapsed_sec: float = 0.0
    total_training_time: float = 0.0
    total_tokens: int = 0


class TrainingMonitor:
    """Writes training metrics to JSON for GUI consumption."""

    PEAK_WINDOW = 100  # rolling window for peak (worst) BPT

    def __init__(self, log_path: str = "training_reentrant_log.json"):
        self.log_path = Path(log_path)
        self.state = TrainingState()
        self.start_time = time.time()
        self._fwd_bpt_history = collections.deque(maxlen=self.PEAK_WINDOW)
        self._corr_bpt_history = collections.deque(maxlen=self.PEAK_WINDOW)

    def update(
        self,
        epoch: int,
        global_step: int,
        fwd_bpt: float,
        corr_bpt: float,
        retro_bpt: float = 0.0,
        win_rate: float = 0.0,
        harm_rate: float = 0.0,
        fwd_error_rate: float = 0.0,
        corr_error_rate: float = 0.0,
        retro_coverage: float = 0.0,
        perplexity: float = 0.0,
        gate_acc: float = 0.0,
        active_horizon: int = 1,
        mtp_horizons: dict = None,
        total_training_time: float = 0.0,
        total_tokens: int = 0,
        iter_metrics: list = None,
    ) -> None:
        self.state.epoch = epoch
        self.state.global_step = global_step
        self.state.fwd_bpt = fwd_bpt
        self.state.retro_bpt = retro_bpt
        self.state.corr_bpt = corr_bpt
        self.state.corr_delta = fwd_bpt - corr_bpt
        self.state.win_rate = win_rate
        self.state.harm_rate = harm_rate
        self.state.fwd_error_rate = fwd_error_rate
        self.state.corr_error_rate = corr_error_rate
        self.state.retro_coverage = retro_coverage
        self.state.gate_acc = gate_acc
        self.state.perplexity = perplexity
        self.state.active_horizon = active_horizon
        if mtp_horizons is not None:
            self.state.mtp_horizons = mtp_horizons
        if iter_metrics is not None:
            self.state.iter_metrics = iter_metrics
        self.state.elapsed_sec = time.time() - self.start_time
        self.state.total_training_time = total_training_time
        self.state.total_tokens = total_tokens

        if fwd_bpt < self.state.best_fwd_bpt:
            self.state.best_fwd_bpt = fwd_bpt
        if corr_bpt < self.state.best_corr_bpt:
            self.state.best_corr_bpt = corr_bpt

        self._fwd_bpt_history.append(fwd_bpt)
        self._corr_bpt_history.append(corr_bpt)
        self.state.peak_fwd_bpt = max(self._fwd_bpt_history)
        self.state.peak_corr_bpt = max(self._corr_bpt_history)

        if global_step % 10 == 0:
            self._save_state()

    def _save_state(self) -> None:
        data = {'state': asdict(self.state)}
        self.log_path.write_text(json.dumps(sanitize_for_json(data), indent=2))


class MonitorGUI:
    """Tkinter GUI for Reentrant Transformer training."""

    def __init__(self, log_path: str = "training_reentrant_log.json"):
        self.log_path = Path(log_path)
        self.running = True

        self.root = tk.Tk()
        self.root.title("Reentrant Transformer Training Monitor")
        self.root.geometry("850x500")
        self.root.configure(bg='#1e1e1e')

        self._setup_ui()
        self._start_update_loop()

    def _setup_ui(self) -> None:
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TLabel', background='#1e1e1e', foreground='#ffffff', font=('Consolas', 10))
        style.configure('Header.TLabel', font=('Consolas', 14, 'bold'))
        style.configure('TFrame', background='#1e1e1e')
        style.configure('Good.TLabel', foreground='#4aff9e')
        style.configure('Bad.TLabel', foreground='#ff6b6b')
        style.configure('Neutral.TLabel', foreground='#ffdd57')

        main = ttk.Frame(self.root, padding=15)
        main.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main, text="Reentrant Transformer Training", style='Header.TLabel').pack(pady=(0, 15))

        # Row 1: Basic
        row1 = ttk.Frame(main)
        row1.pack(fill=tk.X, pady=5)
        self.labels = {}
        for key, name in [('epoch', 'Epoch'), ('step', 'Step'), ('elapsed', 'Elapsed'), ('total_time', 'Total'), ('tokens', 'Tokens'), ('horizon', 'Horizon')]:
            frame = ttk.Frame(row1)
            frame.pack(side=tk.LEFT, padx=15)
            ttk.Label(frame, text=f"{name}:").pack(side=tk.LEFT)
            self.labels[key] = ttk.Label(frame, text="--")
            self.labels[key].pack(side=tk.LEFT, padx=(5, 0))

        # Row 2: BPT
        row2 = ttk.Frame(main)
        row2.pack(fill=tk.X, pady=5)
        for key, name in [('fwd_bpt', 'FWD BPT'), ('corr_bpt', 'CORR BPT'), ('delta', 'Delta'), ('best_corr', 'Best CORR'), ('peak_corr', 'Peak CORR')]:
            frame = ttk.Frame(row2)
            frame.pack(side=tk.LEFT, padx=15)
            ttk.Label(frame, text=f"{name}:").pack(side=tk.LEFT)
            label_style = 'Good.TLabel' if 'delta' in key else 'TLabel'
            self.labels[key] = ttk.Label(frame, text="--", style=label_style)
            self.labels[key].pack(side=tk.LEFT, padx=(5, 0))

        # Row 3: Correction
        row3 = ttk.Frame(main)
        row3.pack(fill=tk.X, pady=5)
        for key, name in [('win_rate', 'Win'), ('harm_rate', 'Harm'), ('fwd_err', 'FWD Err'),
                          ('corr_err', 'CORR Err'), ('gate_acc', 'Err Pred')]:
            frame = ttk.Frame(row3)
            frame.pack(side=tk.LEFT, padx=12)
            ttk.Label(frame, text=f"{name}:").pack(side=tk.LEFT)
            self.labels[key] = ttk.Label(frame, text="--")
            self.labels[key].pack(side=tk.LEFT, padx=(5, 0))

        # Row 4: Learning
        row4 = ttk.Frame(main)
        row4.pack(fill=tk.X, pady=5)
        for key, name in [('retro_cov', 'Retro Cov'), ('perplexity', 'Perplexity')]:
            frame = ttk.Frame(row4)
            frame.pack(side=tk.LEFT, padx=15)
            ttk.Label(frame, text=f"{name}:").pack(side=tk.LEFT)
            self.labels[key] = ttk.Label(frame, text="--")
            self.labels[key].pack(side=tk.LEFT, padx=(5, 0))

        # MTP
        self.mtp_frame = ttk.Frame(main)
        self.mtp_frame.pack(fill=tk.X, pady=5)
        self.mtp_label = ttk.Label(self.mtp_frame, text="MTP: locked", font=('Consolas', 9))
        self.mtp_label.pack(anchor=tk.W)

        # Stop button
        style.configure('Stop.TButton', font=('Consolas', 11, 'bold'))
        self.stop_btn = ttk.Button(main, text="Stop & Save", style='Stop.TButton', command=self._on_stop_save)
        self.stop_btn.pack(pady=10)
        self.status_label = ttk.Label(main, text="", foreground='#ff9944')
        self.status_label.pack()

        # Win rate gauge
        win_frame = ttk.Frame(main)
        win_frame.pack(fill=tk.X, pady=5)
        ttk.Label(win_frame, text="Correction Win Rate:").pack(side=tk.LEFT)
        self.win_gauge = tk.Canvas(win_frame, width=550, height=30, bg='#2d2d2d', highlightthickness=0)
        self.win_gauge.pack(side=tk.LEFT, padx=10)

        # BPT comparison bar
        bpt_frame = ttk.Frame(main)
        bpt_frame.pack(fill=tk.X, pady=5)
        ttk.Label(bpt_frame, text="BPT (FWD vs CORR):").pack(side=tk.LEFT)
        self.bpt_bar = tk.Canvas(bpt_frame, width=550, height=25, bg='#2d2d2d', highlightthickness=0)
        self.bpt_bar.pack(side=tk.LEFT, padx=10)

        # Delta history
        history_frame = ttk.Frame(main)
        history_frame.pack(fill=tk.X, pady=10)
        ttk.Label(history_frame, text="Delta History:").pack(side=tk.LEFT)
        self.history_label = ttk.Label(history_frame, text="", font=('Consolas', 9))
        self.history_label.pack(side=tk.LEFT, padx=10)

        self.delta_history = []
        self._last_step = -1

    def _start_update_loop(self) -> None:
        self.root.after(100, self._update_tick)

    def _update_tick(self) -> None:
        if not self.running:
            return
        self._update_display()
        self.root.after(1000, self._update_tick)

    def _update_display(self) -> None:
        if not self.log_path.exists():
            return
        try:
            data = json.loads(self.log_path.read_text())
            state = data['state']

            self.labels['epoch'].config(text=f"{state['epoch']}")
            self.labels['step'].config(text=f"{state['global_step']}")
            self.labels['horizon'].config(text=f"+{state.get('active_horizon', 1)}")

            elapsed = state['elapsed_sec']
            hours, remainder = divmod(int(elapsed), 3600)
            minutes, seconds = divmod(remainder, 60)
            self.labels['elapsed'].config(text=f"{hours}:{minutes:02d}:{seconds:02d}")

            total_time = state.get('total_training_time', 0)
            th, tr = divmod(int(total_time), 3600)
            tm, ts = divmod(tr, 60)
            self.labels['total_time'].config(text=f"{th}:{tm:02d}:{ts:02d}")

            total_tok = state.get('total_tokens', 0)
            self.labels['tokens'].config(text=f"{total_tok / 1e9:.2f}B")

            fwd_bpt = state.get('fwd_bpt', 0)
            corr_bpt = state.get('corr_bpt', 0)
            delta = state.get('corr_delta', fwd_bpt - corr_bpt)
            best_corr = state.get('best_corr_bpt', SENTINEL_BEST_LOSS)

            self.labels['fwd_bpt'].config(text=f"{fwd_bpt:.3f}")
            self.labels['corr_bpt'].config(text=f"{corr_bpt:.3f}")
            self.labels['delta'].config(text=f"{delta:+.3f}")
            self.labels['best_corr'].config(text=f"{best_corr:.3f}" if best_corr < SENTINEL_BEST_LOSS else "--")
            peak_corr = state.get('peak_corr_bpt', 0)
            self.labels['peak_corr'].config(text=f"{peak_corr:.3f}" if peak_corr > 0 else "--")

            self.labels['win_rate'].config(text=f"{state.get('win_rate', 0):.1%}")
            self.labels['harm_rate'].config(text=f"{state.get('harm_rate', 0):.1%}")
            self.labels['fwd_err'].config(text=f"{state.get('fwd_error_rate', 0):.1%}")
            self.labels['corr_err'].config(text=f"{state.get('corr_error_rate', 0):.1%}")
            self.labels['gate_acc'].config(text=f"{state.get('gate_acc', 0):.1%}")

            self.labels['retro_cov'].config(text=f"{state.get('retro_coverage', 0):.1%}")
            self.labels['perplexity'].config(text=f"{state.get('perplexity', 0):.0f}")

            # MTP
            mtp = state.get('mtp_horizons', {})
            horizon = state.get('active_horizon', 1)
            if mtp:
                lines = ["MTP:"]
                for h_str in sorted(mtp.keys(), key=int):
                    h = mtp[h_str]
                    acc_d = h.get('corr_acc', 0) - h.get('fwd_acc', 0)
                    lines.append(f"  +{h_str}: d={h.get('delta',0):+.3f}  fwd={h.get('fwd_bpt',0):.2f} cor={h.get('cor_bpt',0):.2f}  acc f={h.get('fwd_acc',0):.1%}/c={h.get('corr_acc',0):.1%} ad={acc_d:+.1%}  w={h.get('win',0):.1%} h={h.get('harm',0):.1%}")
                self.mtp_label.config(text="\n".join(lines))
            else:
                self.mtp_label.config(text="MTP: locked" if horizon <= 1 else f"MTP: +{horizon}")

            # Delta history
            current_step = state['global_step']
            if current_step != self._last_step:
                self._last_step = current_step
                self.delta_history.append(f"{delta:+.3f}")
                if len(self.delta_history) > 20:
                    self.delta_history = self.delta_history[-20:]
            self.history_label.config(text=" \u2192 ".join(self.delta_history[-10:]))

            # Gauges
            self._draw_win_gauge(state.get('win_rate', 0))
            self._draw_bpt_comparison(fwd_bpt, corr_bpt)

        except (json.JSONDecodeError, KeyError):
            pass

    def _draw_win_gauge(self, rate: float) -> None:
        self.win_gauge.delete('all')
        width, height = 550, 30
        fill_width = int(width * min(rate, 1.0))
        self.win_gauge.create_rectangle(0, 0, width, height, fill='#663333', outline='')
        if fill_width > 0:
            self.win_gauge.create_rectangle(0, 0, fill_width, height, fill='#4aff9e', outline='')
        self.win_gauge.create_text(width // 2, height // 2, text=f"{rate:.1%}",
                                   fill='white', font=('Consolas', 10, 'bold'))
        marker_x = width * 0.5
        self.win_gauge.create_line(marker_x, 0, marker_x, height, fill='#ffffff', width=2, dash=(4, 2))

    def _draw_bpt_comparison(self, fwd: float, corr: float) -> None:
        self.bpt_bar.delete('all')
        if fwd + corr < 1e-8:
            return
        width, height = 550, 25
        total = fwd + corr
        fwd_width = int(width * (fwd / total))
        self.bpt_bar.create_rectangle(0, 0, fwd_width, height, fill='#4a9eff', outline='')
        self.bpt_bar.create_rectangle(fwd_width, 0, width, height, fill='#4aff9e', outline='')
        if fwd_width > 60:
            self.bpt_bar.create_text(fwd_width // 2, height // 2, text=f"FWD {fwd:.2f}",
                                     fill='white', font=('Consolas', 8))
        corr_width = width - fwd_width
        if corr_width > 60:
            self.bpt_bar.create_text(fwd_width + corr_width // 2, height // 2, text=f"CORR {corr:.2f}",
                                     fill='black', font=('Consolas', 8))

    def run(self) -> None:
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_stop_save(self) -> None:
        request_stop()
        self.stop_btn.config(state='disabled')
        self.status_label.config(text="Stop requested - saving checkpoint...")

    def _on_close(self) -> None:
        self.running = False
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description='Reentrant Transformer training monitor')
    parser.add_argument('--log', default='training_reentrant_log.json', help='Log file path')
    args = parser.parse_args()
    MonitorGUI(args.log).run()


if __name__ == '__main__':
    main()
