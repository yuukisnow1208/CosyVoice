"""VoxCPM2 LoRA fine-tuning runner (standalone, no argbind/datasets needed)."""
import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import traceback

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def log(msg: str) -> None:
    print(msg, flush=True)


def marker(kind: str, value: str) -> None:
    print(f"@@{kind}@@ {value}", flush=True)


def load_packers_module(src: str):
    path = os.path.join(src, "voxcpm", "training", "packers.py")
    spec = importlib.util.spec_from_file_location("voxcpm_packers_standalone", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class VoxManifestDataset(Dataset):
    def __init__(self, rows, manifest_dir, encode_sr, tokenizer, max_audio_sec=30.0):
        import librosa

        self.librosa = librosa
        self.manifest_dir = manifest_dir
        self.encode_sr = encode_sr
        self.tokenizer = tokenizer
        self.items = []
        skipped = 0
        for row in rows:
            text = str(row.get("text") or "").strip()
            audio = str(row.get("audio") or "").strip()
            if not text or not audio:
                skipped += 1
                continue
            audio_path = audio if os.path.isabs(audio) else os.path.join(manifest_dir, audio)
            if not os.path.isfile(audio_path):
                skipped += 1
                continue
            try:
                dur = float(librosa.get_duration(path=audio_path))
            except Exception:
                skipped += 1
                continue
            if dur < 0.3 or dur > max_audio_sec:
                skipped += 1
                continue
            ids = tokenizer(text)
            if not ids:
                skipped += 1
                continue
            ref_audio = None
            ref = row.get("ref_audio")
            if ref:
                rp = str(ref)
                ref_audio = rp if os.path.isabs(rp) else os.path.join(manifest_dir, rp)
                if not os.path.isfile(ref_audio):
                    ref_audio = None
            self.items.append(
                {
                    "text_ids": [int(x) for x in ids],
                    "audio_path": audio_path,
                    "ref_path": ref_audio,
                    "duration": dur,
                }
            )
        if skipped:
            log(f"[data] skipped {skipped} invalid/long samples")
        if not self.items:
            raise RuntimeError("no usable training samples after filtering")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        wav, _ = self.librosa.load(it["audio_path"], sr=self.encode_sr, mono=True)
        sample = {
            "text_ids": it["text_ids"],
            "audio": torch.from_numpy(wav).float(),
        }
        if it["ref_path"]:
            ref, _ = self.librosa.load(it["ref_path"], sr=self.encode_sr, mono=True)
            sample["ref_audio"] = torch.from_numpy(ref).float()
        return sample


def make_collate(has_ref: bool):
    def collate(batch):
        max_t = max(len(x["text_ids"]) for x in batch)
        text = torch.full((len(batch), max_t), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            text[i, : len(x["text_ids"])] = torch.tensor(x["text_ids"], dtype=torch.long)
        max_a = max(x["audio"].numel() for x in batch)
        audio = torch.full((len(batch), max_a), -100.0, dtype=torch.float32)
        for i, x in enumerate(batch):
            audio[i, : x["audio"].numel()] = x["audio"]
        out = {
            "text_tokens": text,
            "audio_tokens": audio,
            "task_ids": torch.ones(len(batch), dtype=torch.long),
            "dataset_ids": torch.zeros(len(batch), dtype=torch.long),
            "is_prompts": [False] * len(batch),
        }
        if has_ref:
            max_r = max((x.get("ref_audio").numel() if "ref_audio" in x else 0) for x in batch)
            ref = torch.full((len(batch), max(max_r, 1)), -100.0, dtype=torch.float32)
            if max_r > 0:
                for i, x in enumerate(batch):
                    if "ref_audio" in x:
                        ref[i, : x["ref_audio"].numel()] = x["ref_audio"]
            out["ref_audio_tokens"] = ref
        return out

    return collate


def lr_lambda_fn(warmup, total):
    def fn(step):
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        denom = max(1, total - warmup)
        p = min(1.0, max(0.0, float(step - warmup) / float(denom)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))

    return fn


def save_lora(model, save_path, base_model, lora_cfg, step, loss_value):
    step_dir = os.path.join(save_path, f"step_{step:07d}")
    os.makedirs(step_dir, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.get_lora_state_dict().items()}
    if not state:
        raise RuntimeError("model produced no LoRA parameters")
    from safetensors.torch import save_file

    save_file(state, os.path.join(step_dir, "lora_weights.safetensors"))
    cfg = json.loads(lora_cfg.model_dump_json())
    with open(os.path.join(step_dir, "lora_config.json"), "w", encoding="utf-8") as f:
        json.dump({"base_model": base_model, "lora_config": cfg}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(step_dir, "training_state.json"), "w", encoding="utf-8") as f:
        json.dump({"step": step, "loss": float(loss_value)}, f, ensure_ascii=False, indent=2)
    latest = os.path.join(save_path, "latest")
    tmp = os.path.join(save_path, "latest.tmp")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(step_dir, tmp)
    if os.path.isdir(latest):
        shutil.rmtree(latest, ignore_errors=True)
    os.replace(tmp, latest)
    log(f"[save] step {step} -> {latest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--val-manifest", default="")
    ap.add_argument("--save-path", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--log-interval", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambda-diff", type=float, default=1.0)
    ap.add_argument("--lambda-stop", type=float, default=1.0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; VoxCPM LoRA training requires an NVIDIA GPU")
    device = "cuda:0"
    torch.cuda.set_device(0)

    src = os.path.abspath(args.src)
    if src not in sys.path:
        sys.path.insert(0, src)

    packers = load_packers_module(src)
    from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

    lora_cfg = LoRAConfig(
        enable_lm=True,
        enable_dit=True,
        enable_proj=False,
        r=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    marker("STAGE", "load_model")
    log(f"[model] loading {args.models} (LoRA r={args.lora_rank} alpha={args.lora_alpha})")
    model = VoxCPM2Model.from_local(
        args.models,
        optimize=False,
        training=True,
        device=device,
        lora_config=lora_cfg,
    )
    model.to(device)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable LoRA parameters were created")
    log(f"[model] trainable tensors: {len(trainable)}")

    manifest_path = os.path.abspath(args.manifest)
    manifest_dir = os.path.dirname(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    encode_sr = int(getattr(model, "_encode_sample_rate", 16000) or 16000)

    if args.val_manifest:
        with open(os.path.abspath(args.val_manifest), "r", encoding="utf-8") as f:
            val_rows = [json.loads(line) for line in f if line.strip()]
    else:
        val_rows = rows
    dataset = VoxManifestDataset(rows, manifest_dir, encode_sr, model.text_tokenizer)
    val_dataset = VoxManifestDataset(val_rows, os.path.dirname(os.path.abspath(args.val_manifest)) if args.val_manifest else manifest_dir, encode_sr, model.text_tokenizer) if args.val_manifest else None
    has_ref = any(it["ref_path"] for it in dataset.items)
    collate = make_collate(has_ref)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate, drop_last=False)
    log(f"[data] samples={len(dataset)} batch={args.batch_size} accum={args.grad_accum} steps={args.steps}")

    packer = packers.AudioFeatureProcessingPacker(
        dataset_cnt=1,
        max_len=int(model.config.max_length),
        patch_size=int(model.config.patch_size),
        feat_dim=int(model.config.feat_dim),
        audio_vae=model.audio_vae,
    )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = args.warmup_steps if args.warmup_steps > 0 else min(50, max(1, args.steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_fn(warmup, args.steps))

    os.makedirs(args.save_path, exist_ok=True)
    marker("STAGE", "train")
    marker("PROGRESS", f"0/{args.steps}")

    step = 0
    micro = 0
    last_loss = 0.0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    while step < args.steps:
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            packed = packer(**batch)
            kwargs = {
                k: packed[k].to(device)
                for k in ("text_tokens", "text_mask", "audio_feats", "audio_mask", "loss_mask", "position_ids", "labels")
            }
            progress = float(step) / float(max(1, args.steps))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(**kwargs, progress=progress)
                diff = out["loss/diff"]
                stop = out["loss/stop"]
                if diff.dim() > 0:
                    diff = diff.float().mean()
                if stop.dim() > 0:
                    stop = stop.float().mean()
                loss = args.lambda_diff * diff + args.lambda_stop * stop
            scaled = loss / float(args.grad_accum)
            scaled.backward()
            micro += 1
            last_loss = float(loss.detach().float().item())
            if micro % args.grad_accum == 0 or step + 1 >= args.steps:
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % max(1, args.log_interval) == 0 or step == 1 or step == args.steps:
                    el = time.time() - t0
                    log(f"[train] step {step}/{args.steps} lr={scheduler.get_last_lr()[0]:.2e} loss={last_loss:.4f} elapsed={el:.1f}s")
                    marker("PROGRESS", f"{step}/{args.steps}")
                if step % max(1, args.save_interval) == 0 or step == args.steps:
                    save_lora(model, args.save_path, args.models, lora_cfg, step, last_loss)
                if step >= args.steps:
                    break
            if micro % args.grad_accum != 0 and step >= args.steps:
                break

    marker("PROGRESS", f"{args.steps}/{args.steps}")
    marker("STAGE", "done")
    log("[done] VoxCPM LoRA training finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"@@ERROR@@ {exc}", flush=True)
        sys.exit(1)
