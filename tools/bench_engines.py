"""Measure the torch and OpenVINO engines on one sentence.

Usage:
    python tools/bench_engines.py ov-igpu
    python tools/bench_engines.py ov-npu
    python tools/bench_engines.py torch

Reports load time, first-audio latency, RTF and the peak sample so an "it works"
claim always comes with the numbers behind it.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'server'))
sys.path.insert(0, os.path.join(ROOT, 'third_party', 'Matcha-TTS'))

import numpy as np
import torch

import engine as eng

MODEL_DIR = os.environ.get('COSYVOICE_MODEL_DIR') or os.path.join(
    ROOT, 'pretrained_models', 'Fun-CosyVoice3-0.5B-2512')
OV_DIR = os.environ.get('COSYVOICE_OV_DIR') or eng.ov_model_dir(MODEL_DIR)
PROMPT_WAV = os.path.join(ROOT, 'asset', 'zero_shot_prompt.wav')
PROMPT_TEXT = 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。'
TEXT = os.environ.get('COSYVOICE_TEXT') or '今天天气很好，适合出去散步。'
FLOW_STEPS = int(os.environ.get('COSYVOICE_FLOW_STEPS', '0'))

kind = sys.argv[1] if len(sys.argv) > 1 else 'ov-igpu'
print('=== {} ==='.format(kind), flush=True)

e = eng.Engine(kind)
t0 = time.time()
if e.is_ov:
    if not OV_DIR:
        sys.exit('no OpenVINO model dir; set COSYVOICE_OV_DIR')
    e.load_ov(OV_DIR, kind)
else:
    e.load_torch(MODEL_DIR, 'auto', lambda p: torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'),
        fp16=os.environ.get('COSYVOICE_FP16') == '1')
print('load={:.1f}s device={}'.format(time.time() - t0, e.device), flush=True)
if FLOW_STEPS:
    e.set_params(flow_steps=FLOW_STEPS)
    print('flow_steps={}'.format(FLOW_STEPS), flush=True)

# First call pays for graph compilation / kernel autotune; keep it separate.
t0 = time.time()
speech = None
for speech in e.synth(TEXT, PROMPT_TEXT, PROMPT_WAV):
    pass
print('first={:.1f}s'.format(time.time() - t0), flush=True)

runs = []
for _ in range(2):
    t0 = time.time()
    for speech in e.synth(TEXT, PROMPT_TEXT, PROMPT_WAV):
        pass
    runs.append(time.time() - t0)

audio_s = speech.shape[-1] / e.sample_rate
best = min(runs)
print('audio={:.2f}s runs={} best={:.2f}s rtf={:.2f}x peak={:.3f}'.format(
    audio_s, [round(r, 2) for r in runs], best, best / audio_s,
    float(np.abs(speech.numpy()).max())), flush=True)

out_dir = os.path.join(ROOT, '..', 'ov-npu-test', 'out')
os.makedirs(out_dir, exist_ok=True)
import torchaudio
torchaudio.save(os.path.join(out_dir, 'engine_{}.wav'.format(kind)), speech, e.sample_rate)
print('saved engine_{}.wav'.format(kind), flush=True)
