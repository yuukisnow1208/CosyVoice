"""Prepare CosyVoice3 training parquet + data lists from a simple manifest list."""
import argparse
import io
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
_mt = os.path.join(ROOT, "third_party", "Matcha-TTS")
if _mt not in sys.path:
    sys.path.insert(0, _mt)


def log(msg: str) -> None:
    print(msg, flush=True)


def marker(kind: str, value: str) -> None:
    print(f"@@{kind}@@ {value}", flush=True)


def read_manifest(list_path: str, wav_dir: str):
    items = []
    errors = []
    with open(list_path, "r", encoding="utf-8-sig") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) != 4:
                errors.append((lineno, "格式应为 文件名|说话人|语种|文本"))
                continue
            name, spk, lang, text = [p.strip() for p in parts]
            if not name or not text:
                errors.append((lineno, "文件名或文本为空"))
                continue
            path = name if os.path.isabs(name) else os.path.join(wav_dir, name)
            if not os.path.isfile(path):
                errors.append((lineno, f"音频不存在：{path}"))
                continue
            items.append({"line": lineno, "path": path, "name": name, "spk": spk or "spk", "lang": lang, "text": text})
    return items, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-seconds", type=float, default=0.2)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    args = ap.parse_args()

    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio
    from pandas import DataFrame
    import whisper
    from torchaudio.compliance import kaldi

    os.makedirs(args.out_dir, exist_ok=True)
    items, errors = read_manifest(args.list, args.wav_dir)
    for ln, msg in errors[:20]:
        log(f"[skip] line {ln}: {msg}")
    if not items:
        raise RuntimeError("训练清单中没有有效样本")

    campplus_path = os.path.join(args.model_dir, "campplus.onnx")
    tokenizer_path = os.path.join(args.model_dir, "speech_tokenizer_v3.onnx")
    if not os.path.isfile(campplus_path) or not os.path.isfile(tokenizer_path):
        raise RuntimeError("模型目录缺少 campplus.onnx 或 speech_tokenizer_v3.onnx")

    emb_sess = ort.InferenceSession(campplus_path, providers=["CPUExecutionProvider"])
    tok_sess = ort.InferenceSession(tokenizer_path, providers=["CPUExecutionProvider"])
    tok_inputs = tok_sess.get_inputs()
    feats_name = tok_inputs[0].name
    feats_len_name = tok_inputs[1].name if len(tok_inputs) > 1 else None

    rows = []
    total = len(items)
    marker("PROGRESS", f"0/{total}")
    seen = set()
    skipped = 0

    for i, it in enumerate(items, 1):
        try:
            with open(it["path"], "rb") as f:
                audio_bytes = f.read()
            data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
            if data.shape[1] > 1:
                data = data.mean(axis=1, keepdims=True)
            wav = torch.from_numpy(data.T.copy())  # [1, T]
            dur = float(wav.shape[1]) / float(sr)
            if dur < args.min_seconds or dur > args.max_seconds:
                log(f"[skip] {it['name']}: duration {dur:.2f}s out of range")
                skipped += 1
                continue
            if sr != 16000:
                wav16 = torchaudio.functional.resample(wav, sr, 16000)
            else:
                wav16 = wav
            wav16 = wav16.float()
            if wav16.shape[1] == 0:
                skipped += 1
                continue

            # speaker embedding (campplus expects 80-dim kaldi fbank on 16k audio)
            fbank = kaldi.fbank(wav16, num_mel_bins=80, dither=0.0, sample_frequency=16000)
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            emb = emb_sess.run(None, {"input": fbank.unsqueeze(0).numpy().astype(np.float32)})[0]
            emb = np.asarray(emb, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(emb))
            if norm > 0:
                emb = emb / norm

            # speech tokens (whisper 128-mel log spectrogram -> tokenizer v3)
            mels = whisper.log_mel_spectrogram(wav16, n_mels=128)
            if mels.dim() == 2:
                mels = mels.unsqueeze(0)
            feats = mels.detach().cpu().numpy().astype(np.float32)
            if feats.ndim == 2:
                feats = feats[None, :, :]

            feed = {feats_name: feats}
            if feats_len_name:
                feed[feats_len_name] = np.array([feats.shape[2]], dtype=np.int32)
            tok_out = tok_sess.run(None, feed)
            tokens = np.asarray(tok_out[0]).reshape(-1).astype(np.int64).tolist()
            if not tokens:
                log(f"[skip] {it['name']}: empty speech tokens")
                skipped += 1
                continue

            stem = os.path.splitext(os.path.basename(it["name"]))[0]
            utt = stem
            n = 1
            while utt in seen:
                n += 1
                utt = f"{stem}_{n}"
            seen.add(utt)

            rows.append(
                {
                    "audio_data": audio_bytes,
                    "wav": it["path"],
                    "text": it["text"],
                    "spk": it["spk"],
                    "utt": utt,
                    "utt_embedding": emb.astype(np.float32).tolist(),
                    "spk_embedding": emb.astype(np.float32).tolist(),
                    "speech_token": tokens,
                }
            )
        except Exception as exc:  # noqa: BLE001
            log(f"[skip] {it['name']}: {exc}")
            skipped += 1
        marker("PROGRESS", f"{i}/{total}")

    if not rows:
        raise RuntimeError("没有可用样本（检查音频时长、格式与模型文件）")

    parquet_path = os.path.join(args.out_dir, "parquet_000000000.parquet")
    DataFrame(rows).to_parquet(parquet_path, index=False)
    list_path = os.path.join(args.out_dir, "data.list")
    with open(list_path, "w", encoding="utf-8") as f:
        f.write(parquet_path + "\n")
    with open(os.path.join(args.out_dir, "data_meta.json"), "w", encoding="utf-8") as f:
        import json

        json.dump({"total": total, "valid": len(rows), "skipped": skipped}, f, ensure_ascii=False)
    marker("PROGRESS", f"{total}/{total}")
    marker("META", f"{len(rows)}/{total}")
    log(f"[done] prepared {len(rows)} samples -> {parquet_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"@@ERROR@@ {exc}", flush=True)
        sys.exit(1)
