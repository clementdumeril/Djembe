"""Render a cycle grid to audio (never with sounds from the corpus).

Each stroke is placed at ``start of cycle + (pulse + offset) / 12 x cycle duration``,
with the take's real cycle durations.

Two voices:
- ``"samples"`` (default when ``assets/samples`` is present): recorded CC0 one-shots,
  djembe strokes from one session (carlmartin, Freesound pack 9826) and Malian dunun
  (JIMMYJAMES112, pack 10586), see ``assets/samples/CREDITS.md``. A jembe stroke plays
  the sample of its type when ``strokes`` gives one (labels from the audio, or types
  drawn by ``djembe.stroke_types``); otherwise a fixed rule on its intensity decides:
  slap above ``SLAP_Z``, bass below ``BASS_Z``, tone in between. Dundun 1 plays the
  dundunba sound, dundun 2 the sangban;
- ``"synth"``: a pitched decaying sine with a noise attack, higher and shorter for the
  jembes, lower and longer for the dundun (no file needed).

How a stroke sounds (both voices):
- loudness: the intensity is the z-scored log peak of the real stroke, so the gain is
  ``exp(sd x z)`` with ``sd`` the spread of that instrument's log peak in the corpus
  (``LOGPEAK_SD``): a stroke two standard deviations softer is as much softer as in the
  recordings (about 11 dB for the soloist), ghost notes included;
- colour: a soft stroke is also darker, mixed towards a low-passed copy of the sample;
- no two strokes identical: each is pitched up or down by up to ``PITCH_JITTER``;
- damping: a stroke stops the ringing of the previous stroke on the same drum (the hand
  lands on the skin), with a short fade (``CHOKE_S``);
- room: a short synthetic room reverb (``REVERB_MIX``), then the mix is set to a common
  loudness (``TARGET_RMS``) with a soft limiter, so takes sound equally loud and one loud
  slap does not push the rest down.

    python -m djembe.render output/j5_grids/Woloso_5_s0_GNN.npz output/Woloso_5_GNN.wav
    python -m djembe.render output/j5_grids/Woloso_5_s0_GNN.npz output/Woloso_5_GNN_synth.wav --voice synth
    python -m djembe.render output/j5b_grids/Woloso_5_s0_GNN_solo.npz output/Woloso_5_solo.wav --solo-emphasis 1.8
"""
from __future__ import annotations

import argparse
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 44100
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "assets" / "samples"
SLAP_Z, BASS_Z = 0.6, -0.6
PAN = {0: -0.35, 1: 0.35, 2: 0.0, 3: 0.15}
LOGPEAK_SD = {0: 0.64, 1: 0.74, 2: 0.26, 3: 0.58}   # std of ln(peak) per instrument in the corpus (J1, J2, D1, D2)
Z_CLIP = 2.5
PITCH_JITTER = 0.012                                 # +-1.2 % (about a fifth of a semitone)
CHOKE_S = 0.012
DARK_HZ = 1800.0
REVERB_MIX, REVERB_RT60 = 0.10, 0.45
TARGET_RMS, CEILING = 0.08, 0.9
SAMPLE_FILES = {"bass": "djembe_bass_158966.mp3", "tone": "djembe_tone_158968.mp3",
                "slap": "djembe_slap_158969.mp3", "dundunba": "dundunba_170180.mp3", "sangban": "sangban_170177.mp3"}
SYNTH = {  # instrument: (pitch Hz, decay s, noise share)
    0: (420.0, 0.09, 0.45),
    1: (330.0, 0.10, 0.40),
    2: (95.0, 0.32, 0.10),
    3: (150.0, 0.25, 0.12),
}
STROKE_TYPES = ("bass", "tone", "slap")       # index order of djembe.stroke_types.TYPES


def _synth_stroke(inst: int, rng) -> np.ndarray:
    f0, decay, noise = SYNTH[inst]
    t = np.arange(int(SR * decay * 4)) / SR
    env = np.exp(-t / decay)
    pitch = f0 * (1 + 0.6 * np.exp(-t / 0.01))              # short downward chirp on the attack
    tone = np.sin(2 * np.pi * np.cumsum(pitch) / SR)
    burst = rng.standard_normal(t.size) * np.exp(-t / 0.008)
    return env * ((1 - noise) * tone + noise * burst)


def _lowpass(y: np.ndarray, hz: float) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    return sosfilt(butter(2, hz, fs=SR, output="sos"), y)


def _trim(y: np.ndarray, floor_db: float = -60.0) -> np.ndarray:
    """Drop the silent tail (below floor_db of the peak), with a 20 ms fade."""
    env = np.abs(y)
    last = np.flatnonzero(env > env.max() * 10 ** (floor_db / 20))
    y = y[:last[-1] + 1].copy() if last.size else y
    n = min(int(0.02 * SR), y.size)
    y[-n:] *= np.linspace(1, 0, n)
    return y


def samples_available() -> bool:
    try:
        import soundfile  # noqa: F401
    except ImportError:
        return False
    return all((SAMPLES_DIR / f).exists() for f in SAMPLE_FILES.values())


@lru_cache(maxsize=None)
def load_samples(directory: str = str(SAMPLES_DIR)) -> dict:
    """Mono float arrays at SR, peak-normalised, silent tail trimmed, keyed by sound name."""
    try:
        import soundfile as sf
    except ImportError as e:
        raise ImportError("rendering with samples needs soundfile: pip install soundfile (or use --voice synth)") from e
    from scipy.signal import resample_poly

    out = {}
    for name, fname in SAMPLE_FILES.items():
        y, sr = sf.read(Path(directory) / fname, always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            g = np.gcd(sr, SR)
            y = resample_poly(y, SR // g, sr // g)
        out[name] = _trim(y / max(np.abs(y).max(), 1e-9))
    return out


@lru_cache(maxsize=None)
def _dark_samples(directory: str = str(SAMPLES_DIR)) -> dict:
    return {k: _lowpass(v, DARK_HZ) for k, v in load_samples(directory).items()}


def sample_name(inst: int, intensity: float, stroke: int = -1) -> str:
    if inst == 2:
        return "dundunba"
    if inst == 3:
        return "sangban"
    if stroke >= 0:
        return STROKE_TYPES[stroke]
    return "slap" if intensity >= SLAP_Z else "bass" if intensity <= BASS_Z else "tone"


def _pitch(y: np.ndarray, ratio: float) -> np.ndarray:
    """Play y faster (ratio > 1, higher) or slower by linear interpolation."""
    if ratio == 1.0:
        return y
    pos = np.arange(0, y.size - 1, ratio)
    return np.interp(pos, np.arange(y.size), y)


def stroke_sound(inst: int, z: float, name: str | None, rng, bank=None, dark=None) -> np.ndarray:
    """One stroke at its loudness and colour, slightly detuned."""
    zc = float(np.clip(z, -Z_CLIP, Z_CLIP))
    gain = float(np.exp(LOGPEAK_SD[inst] * zc))
    if bank is None:
        s = _synth_stroke(inst, rng)
    else:
        bright = float(np.clip(0.6 + 0.25 * zc, 0.0, 1.0))
        s = bright * bank[name] + (1 - bright) * dark[name]
    return gain * _pitch(s, 1.0 + rng.uniform(-PITCH_JITTER, PITCH_JITTER))


def _room(n_channels: int = 2, seed: int = 7) -> np.ndarray:
    """Synthetic room impulse: decorrelated noise per channel decaying to -60 dB in REVERB_RT60, darkened."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * REVERB_RT60)) / SR
    env = np.exp(-6.9 * t / REVERB_RT60)
    ir = np.stack([_lowpass(rng.standard_normal(t.size) * env, 5000.0) for _ in range(n_channels)], 1)
    ir[: int(0.008 * SR)] = 0.0                                   # 8 ms pre-delay
    return ir / np.sqrt((ir ** 2).sum(0, keepdims=True))


def master(y: np.ndarray, reverb: float = REVERB_MIX) -> np.ndarray:
    """Room reverb, common loudness (TARGET_RMS over the playing part), soft limiter at CEILING."""
    if reverb > 0:
        from scipy.signal import fftconvolve

        ir = _room(y.shape[1])
        wet = np.stack([fftconvolve(y[:, c], ir[:, c])[: y.shape[0]] for c in range(y.shape[1])], 1)
        y = (1 - reverb) * y + reverb * wet
    level = np.abs(y).max(1)
    active = level > level.max() * 1e-3
    rms = np.sqrt((y[active] ** 2).mean()) if active.any() else 0.0
    y = y * (TARGET_RMS / rms) if rms > 0 else y
    knee = 0.6 * CEILING                                           # linear below, smoothly bent up to CEILING
    a = np.abs(y)
    bent = knee + (CEILING - knee) * np.tanh((a - knee) / (CEILING - knee))
    return np.sign(y) * np.where(a > knee, bent, a)


def render(x: np.ndarray, log_T: np.ndarray, present, start_cycle: int = 0, n_cycles: int | None = None,
           seed: int = 0, voice: str | None = None, solo_emphasis: float = 1.0,
           strokes: dict | None = None, reverb: float = REVERB_MIX) -> np.ndarray:
    """Stereo float array (samples, 2) for cycles [start_cycle, start_cycle + n_cycles).

    ``strokes`` maps an instrument index to a ``(n_cycles, 12)`` array of stroke types
    (index into ``STROKE_TYPES``, -1 = use the intensity rule), over the whole grid.

    ``solo_emphasis`` > 1 puts the soloist (jembe 1) forward: that much louder and centred.
    """
    if voice is None:
        voice = "samples" if samples_available() else "synth"
        if voice == "synth":
            print("render: samples or soundfile missing (pip install soundfile), using the synthetic voice")
    bank = load_samples() if voice == "samples" else None
    dark = _dark_samples() if bank else None
    rng = np.random.default_rng(seed)
    stop = x.shape[0] if n_cycles is None else min(x.shape[0], start_cycle + n_cycles)
    T = np.exp(log_T[start_cycle:stop])
    starts = np.concatenate([[0.0], np.cumsum(T)[:-1]])
    n_out = int(SR * (T.sum() + 3.0))
    out = np.zeros((n_out, 2))
    for i in np.flatnonzero(present):
        onsets = []                                                # (sample index, intensity, stroke type)
        for c, (t0, dur) in enumerate(zip(starts, T)):
            for k in range(12):
                hit, inten, delta = x[start_cycle + c, k, i]
                if hit > 0:
                    typ = int(strokes[i][start_cycle + c, k]) if strokes and i in strokes else -1
                    onsets.append((max(int((t0 + (k + delta) / 12 * dur) * SR), 0), float(inten), typ))
        onsets.sort()
        track = np.zeros(n_out)
        fade = int(CHOKE_S * SR)
        for j, (n0, inten, typ) in enumerate(onsets):
            s = stroke_sound(i, inten, sample_name(i, inten, typ) if bank else None, rng, bank, dark)
            if j + 1 < len(onsets):                                # damped by the next stroke on this drum
                cut = onsets[j + 1][0] - n0
                if cut < s.size:
                    s = s[:cut + fade].copy()
                    m = s.size - cut
                    s[cut:] *= np.linspace(1, 0, m) if m > 0 else 1
            n1 = min(n0 + s.size, n_out)
            track[n0:n1] += s[:n1 - n0]
        g = solo_emphasis if i == 0 else 1.0
        pan = 0.0 if (i == 0 and solo_emphasis > 1) else PAN[i]
        out[:, 0] += g * track * np.cos((pan + 1) * np.pi / 4)     # constant-power pan
        out[:, 1] += g * track * np.sin((pan + 1) * np.pi / 4)
    return master(out, reverb)


def write_wav(path, y: np.ndarray) -> None:
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a generated grid (.npz) to a WAV file.")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--voice", choices=("samples", "synth"), default=None)
    ap.add_argument("--cycles", type=int, default=24)
    ap.add_argument("--solo-emphasis", type=float, default=1.0, help="soloist gain factor (>1 also centres it)")
    ap.add_argument("--reverb", type=float, default=REVERB_MIX, help="room reverb mix, 0 for none")
    args = ap.parse_args()
    z = np.load(args.src, allow_pickle=False)
    start = int(z["n_context"]) if "n_context" in z else 0
    strokes = {i: z[f"strokes_{i}"] for i in range(4) if f"strokes_{i}" in z}
    write_wav(args.dst, render(z["x"], z["log_T"], z["present"], start_cycle=start, n_cycles=args.cycles,
                               voice=args.voice, solo_emphasis=args.solo_emphasis, strokes=strokes or None,
                               reverb=args.reverb))
    print("->", args.dst)


if __name__ == "__main__":
    main()
