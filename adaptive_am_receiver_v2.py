"""
AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation  (v2)
Simulation-only research prototype.

Receive chain proposed in v2:
    received + reference
      -> RLS adaptive noise canceller (uses the reference channel)
      -> band-pass around the carrier (IF filter)
      -> envelope detector + message-band low-pass
      -> neural denoiser (trained on the *actual* chain output)

Install:
    pip install numpy scipy matplotlib torch

Run:
    python adaptive_am_receiver_v2.py                       # 720 Hz out-of-band interferer (original setup)
    python adaptive_am_receiver_v2.py --interferer-hz 2150  # interferer inside the AM band

Outputs:
    results/receiver_comparison_<hz>Hz.png
    results/metrics_<hz>Hz.txt
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, butter, sosfiltfilt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------- Configuration ----------------------------
FS = 20_000                 # Sampling frequency (Hz)
DURATION = 2.0              # Seconds
CARRIER_HZ = 2_000          # AM carrier frequency
MODULATION_INDEX = 0.65
INPUT_SNR_DB = -3.0         # Channel SNR before cancellation
SEED = 7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path("results")
OUT.mkdir(exist_ok=True)

# Interferer frequency is set from the command line in main().
INTERFERER_HZ = 720.0

# RLS canceller settings (used in the main chain)
RLS_TAPS = 16
RLS_FORGETTING = 0.9999

# IF band-pass: carrier +/- (max message freq + guard)
BP_LOW, BP_HIGH = 1450, 2550

# Neural denoiser input: WINDOW samples taken every STRIDE samples (dilated window).
# 129 * 8 samples = ~52 ms of context at 20 kHz, enough to resolve 100-480 Hz tones.
WINDOW = 129
STRIDE = 8

N_EVAL_SEEDS = 5            # noise realisations averaged for the metrics table

rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)


# ---------------------------- Signal generation ------------------------
def make_message(t):
    """Band-limited message signal with normalized peak amplitude."""
    m = (0.60 * np.sin(2 * np.pi * 180 * t)
         + 0.27 * np.sin(2 * np.pi * 310 * t + 0.4)
         + 0.13 * np.sin(2 * np.pi * 430 * t + 1.1))
    return m / np.max(np.abs(m))


def am_modulate(message, t):
    carrier = np.cos(2 * np.pi * CARRIER_HZ * t)
    return (1.0 + MODULATION_INDEX * message) * carrier


def add_channel_noise(clean, generator, snr_db=INPUT_SNR_DB):
    """Add white noise plus a narrowband interferer."""
    signal_power = np.mean(clean ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    white = generator.normal(0, np.sqrt(noise_power * 0.75), clean.size)
    interference = (np.sqrt(noise_power * 0.25) *
                    np.sin(2 * np.pi * INTERFERER_HZ * np.arange(clean.size) / FS + 0.3))
    # A separate reference channel observes correlated interference/noise.
    ref_white = generator.normal(0, np.sqrt(noise_power * 0.75), clean.size)
    reference = interference + ref_white
    received = clean + white + interference
    return received, reference


# ---------------------------- Adaptive filters -------------------------
def lms_cancel(received, reference, taps=32, mu=0.015):
    """LMS adaptive noise canceller. Reference should correlate with noise."""
    w = np.zeros(taps)
    x = np.zeros(taps)
    output = np.zeros_like(received)
    for n in range(len(received)):
        x[1:] = x[:-1]
        x[0] = reference[n]
        estimate = np.dot(w, x)
        error = received[n] - estimate
        w += 2.0 * mu * error * x
        output[n] = error
    return output


def rls_cancel(received, reference, taps=32, forgetting=0.995, delta=0.1):
    """RLS adaptive noise canceller."""
    w = np.zeros(taps)
    P = np.eye(taps) / delta
    x = np.zeros(taps)
    output = np.zeros_like(received)
    for n in range(len(received)):
        x[1:] = x[:-1]
        x[0] = reference[n]
        Px = P @ x
        denominator = forgetting + x @ Px
        gain = Px / denominator
        error = received[n] - w @ x
        w += gain * error
        P = (P - np.outer(gain, x) @ P) / forgetting
        output[n] = error
    return output


# ---------------------------- Demodulation -----------------------------
_BP_SOS = butter(4, [BP_LOW, BP_HIGH], fs=FS, btype="bandpass", output="sos")


def if_bandpass(signal):
    """IF filter around the carrier. Zero-phase (non-causal) - fine for simulation."""
    return sosfiltfilt(_BP_SOS, signal)


def envelope_demodulate(signal):
    """Conventional envelope detector followed by message-band filtering."""
    envelope = np.abs(hilbert(signal))
    baseband = (envelope - np.mean(envelope)) / MODULATION_INDEX
    sos = butter(6, 600, fs=FS, btype="lowpass", output="sos")
    recovered = sosfiltfilt(sos, baseband)
    return recovered


def front_end(received, reference, use_rls=True):
    """RLS canceller -> IF band-pass -> envelope detector. Returns noisy baseband."""
    x = received
    if use_rls:
        x = rls_cancel(x, reference, taps=RLS_TAPS, forgetting=RLS_FORGETTING)
    return envelope_demodulate(if_bandpass(x))


# ---------------------------- Neural denoiser ---------------------------
class DenoisingMLP(nn.Module):
    """Predicts the clean message sample at the window centre from a dilated window."""
    def __init__(self, window=WINDOW):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


def dilated_windows(signal, centers=None):
    """WINDOW samples spaced STRIDE apart, centred on each requested index."""
    pad = (WINDOW // 2) * STRIDE
    padded = np.pad(signal, (pad, pad), mode="reflect")
    if centers is None:
        centers = np.arange(len(signal))
    return np.stack([padded[c:c + WINDOW * STRIDE:STRIDE] for c in centers]).astype(np.float32)


def make_training_data(use_rls, count=400, length=3000, centers_per=250, seed=SEED + 100):
    """Run the REAL receive chain on varied messages / SNRs so the network sees
    the same noise statistics at training and test time."""
    local_rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(count):
        t = np.arange(length) / FS
        freqs = [local_rng.uniform(100, 260), local_rng.uniform(260, 380),
                 local_rng.uniform(380, 480)]
        amps = local_rng.dirichlet([3, 2, 1.5])
        m = sum(a * np.sin(2 * np.pi * f * t + local_rng.uniform(0, 2 * np.pi))
                for a, f in zip(amps, freqs))
        m /= np.max(np.abs(m))
        rx, ref = add_channel_noise(am_modulate(m, t), local_rng,
                                    snr_db=local_rng.uniform(-8, 3))
        baseband = front_end(rx, ref, use_rls)
        centers = local_rng.integers(0, length, size=centers_per)
        X.append(dilated_windows(baseband, centers))
        y.append(m[centers].astype(np.float32))
    return np.concatenate(X), np.concatenate(y)


def train_denoiser(use_rls, epochs=12):
    X, y = make_training_data(use_rls)
    Xv, yv = make_training_data(use_rls, count=60, seed=SEED + 999)   # held-out check
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y[:, None])),
                        batch_size=512, shuffle=True)
    model = DenoisingMLP().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    Xv_t = torch.from_numpy(Xv).to(DEVICE)
    yv_t = torch.from_numpy(yv[:, None]).to(DEVICE)
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xv_t), yv_t).item()
        print(f"  epoch {epoch+1:02d}/{epochs} - train MSE {running/len(X):.5f}  held-out MSE {val:.5f}")
    return model


def neural_denoise(model, baseband, batch_size=4096):
    windows = dilated_windows(baseband)
    result = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[s:s + batch_size]).to(DEVICE)
            result.append(model(batch).squeeze(1).cpu().numpy())
    return np.concatenate(result)


# ---------------------------- Evaluation --------------------------------
def snr_db(reference, estimate):
    error = reference - estimate
    return 10 * np.log10(np.sum(reference**2) / (np.sum(error**2) + 1e-12))


def align_and_normalize(reference, estimate):
    """Remove small DC offset and scale mismatch for fair waveform metrics."""
    ref = reference - np.mean(reference)
    est = estimate - np.mean(estimate)
    scale = np.dot(ref, est) / (np.dot(est, est) + 1e-12)
    return ref, est * scale


def run_all_methods(received, reference, models):
    rls_out = rls_cancel(received, reference, taps=32, forgetting=0.995)   # original v1 RLS
    base_rls = front_end(received, reference, use_rls=True)
    base_nor = front_end(received, reference, use_rls=False)
    return {
        "Envelope detector (v1)":       envelope_demodulate(received),
        "LMS + envelope (v1)":          envelope_demodulate(lms_cancel(received, reference)),
        "RLS + envelope (v1)":          envelope_demodulate(rls_out),
        "Band-pass + envelope":         base_nor,
        "RLS + band-pass + envelope":   base_rls,
        "Band-pass + neural":           neural_denoise(models["plain"], base_nor),
        "RLS + band-pass + neural":     neural_denoise(models["rls"], base_rls),
    }


def main():
    global INTERFERER_HZ
    parser = argparse.ArgumentParser()
    parser.add_argument("--interferer-hz", type=float, default=720.0)
    INTERFERER_HZ = parser.parse_args().interferer_hz
    tag = f"{INTERFERER_HZ:g}Hz"

    print(f"Running on: {DEVICE} | interferer at {INTERFERER_HZ:g} Hz")
    t = np.arange(int(FS * DURATION)) / FS
    message = make_message(t)
    transmitted = am_modulate(message, t)

    models = {}
    for key, use_rls in (("plain", False), ("rls", True)):
        print(f"Training neural denoiser ({'with' if use_rls else 'without'} RLS stage)...")
        models[key] = train_denoiser(use_rls)

    print("Evaluating...")
    all_scores, first_outputs, first_received = {}, None, None
    for k in range(N_EVAL_SEEDS):
        g = np.random.default_rng(1000 + k)
        received, reference = add_channel_noise(transmitted, g)
        outputs = run_all_methods(received, reference, models)
        for name, rec in outputs.items():
            ref, est = align_and_normalize(message, rec)
            all_scores.setdefault(name, []).append((snr_db(ref, est), np.mean((ref - est) ** 2)))
        if k == 0:
            first_outputs, first_received = outputs, received

    summary = {n: (np.mean([s[0] for s in v]), np.std([s[0] for s in v]),
                   np.mean([s[1] for s in v])) for n, v in all_scores.items()}

    header = (f"Receiver performance (after gain/DC alignment) - mean of {N_EVAL_SEEDS} noise seeds\n"
              f"Input channel SNR: {INPUT_SNR_DB:.2f} dB | interferer: {INTERFERER_HZ:g} Hz")
    print("\n" + header)
    print(f"{'Method':30s} {'Output SNR (dB)':>16s} {'+/- std':>8s} {'MSE':>10s}")
    for name, (m, s, mse) in summary.items():
        print(f"{name:30s} {m:16.2f} {s:8.2f} {mse:10.5f}")
    with open(OUT / f"metrics_{tag}.txt", "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for name, (m, s, mse) in summary.items():
            f.write(f"{name}: output SNR={m:.3f} dB (std {s:.3f}), MSE={mse:.6f}\n")

    # Plot a short time segment for readability (seed 0).
    n_show = int(0.035 * FS)
    o = first_outputs
    fig, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True)
    axes[0].plot(t[:n_show], message[:n_show]); axes[0].set_title("Original message signal")
    axes[1].plot(t[:n_show], first_received[:n_show], linewidth=0.7)
    axes[1].set_title(f"Received noisy AM signal (interferer {INTERFERER_HZ:g} Hz)")
    axes[2].plot(t[:n_show], o["Envelope detector (v1)"][:n_show])
    axes[2].set_title("Conventional envelope detector (v1)")
    axes[3].plot(t[:n_show], o["Band-pass + envelope"][:n_show], label="Band-pass + env")
    axes[3].plot(t[:n_show], o["RLS + band-pass + envelope"][:n_show], label="RLS + band-pass + env", alpha=0.8)
    axes[3].set_title("Front-end outputs (before neural stage)"); axes[3].legend()
    # Neural output is a scaled estimate; align for display like the metrics do.
    ref_, est_ = align_and_normalize(message, o["RLS + band-pass + neural"])
    axes[4].plot(t[:n_show], est_[:n_show], label="RLS + band-pass + neural")
    axes[4].plot(t[:n_show], ref_[:n_show], "--", label="Original", alpha=0.7)
    axes[4].set_title("AI-assisted recovered message"); axes[4].legend()
    axes[-1].set_xlabel("Time (seconds)")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / f"receiver_comparison_{tag}.png", dpi=160)
    plt.close(fig)

    print(f"\nSaved graphs and metrics in: {OUT.resolve()}")
    print("Note: simulation prototype; neural stage is trained on 3-tone synthetic messages,")
    print("not validated on speech/music or a real-time radio receiver.")


if __name__ == "__main__":
    main()
