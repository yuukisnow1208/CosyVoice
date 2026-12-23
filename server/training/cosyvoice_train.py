"""Single-GPU CosyVoice3 fine-tuning runner (LLM / Flow / HiFi-GAN).

Reuses the upstream hyperpyyaml config, dataset pipeline and executor without
requiring deepspeed, NCCL or a distributed process group.
"""
import argparse
import contextlib
import os
import sys
import traceback
import types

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


def install_deepspeed_stub() -> None:
    if "deepspeed" in sys.modules:
        return
    try:
        import deepspeed  # noqa: F401
        return
    except Exception:
        pass
    ds = types.ModuleType("deepspeed")
    runtime = types.ModuleType("deepspeed.runtime")
    zero = types.ModuleType("deepspeed.runtime.zero")
    stage = types.ModuleType("deepspeed.runtime.zero.stage_1_and_2")
    stage.estimate_zero2_model_states_mem_needs_all_live = lambda *a, **k: None
    zero.stage_1_and_2 = stage
    runtime.zero = zero
    ds.runtime = runtime
    sys.modules["deepspeed"] = ds
    sys.modules["deepspeed.runtime"] = runtime
    sys.modules["deepspeed.runtime.zero"] = zero
    sys.modules["deepspeed.runtime.zero.stage_1_and_2"] = stage


def make_single_model(raw, torch_nn):
    class Wrapped(torch_nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        @property
        def module(self):
            return self.model

        def forward(self, batch, device):
            return self.model(batch, device)

        def join(self):
            return contextlib.nullcontext()

        def no_sync(self):
            return contextlib.nullcontext()

    return Wrapped(raw)


class TrackedLoader:
    def __init__(self, loader):
        self.loader = loader
        self.count = 0

    def __iter__(self):
        for batch in self.loader:
            self.count += 1
            yield batch


def build_scheduler(name, optimizer, conf, scheduler_cls):
    WarmupLR, NoamHoldAnnealing, ConstantLR = scheduler_cls
    if name == "warmuplr":
        return WarmupLR(optimizer, **conf)
    if name == "NoamHoldAnnealing":
        return NoamHoldAnnealing(optimizer, **conf)
    if name == "constantlr":
        return ConstantLR(optimizer)
    raise ValueError(f"unknown scheduler: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["llm", "flow", "hifigan"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--cv-data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tb-dir", default="")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--gan-lr", type=float, default=2e-4)
    ap.add_argument("--accum-grad", type=int, default=2)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--use-amp", type=int, default=1)
    args = ap.parse_args()

    if not os.path.isdir(args.model_dir):
        raise RuntimeError(f"CosyVoice3 模型目录不存在：{args.model_dir}")
    config_path = os.path.join(args.model_dir, "cosyvoice3.yaml")
    if not os.path.isfile(config_path):
        raise RuntimeError(f"缺少配置文件：{config_path}")

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")

    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; CosyVoice3 training requires an NVIDIA GPU")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    install_deepspeed_stub()

    from hyperpyyaml import load_hyperpyyaml
    from cosyvoice.dataset.dataset import Dataset
    from cosyvoice.utils.scheduler import WarmupLR, NoamHoldAnnealing, ConstantLR
    import cosyvoice.utils.executor as executor_mod
    from cosyvoice.utils.executor import Executor
    from cosyvoice.utils.train_utils import save_model

    # single-process shims: never touch a real process group
    dist.barrier = lambda *a, **k: None
    dist.monitored_barrier = lambda *a, **k: None
    executor_mod.cosyvoice_join = lambda group_join, info_dict: False

    model_name = args.model
    gan = model_name == "hifigan"
    overrides = {k: None for k in ("llm", "flow", "hift", "hifigan") if k != model_name}
    overrides["qwen_pretrain_path"] = os.path.join(args.model_dir, "CosyVoice-BlankEN")
    marker("STAGE", "load_config")
    log(f"[config] loading {config_path} for {model_name}")
    with open(config_path, "r", encoding="utf-8") as f:
        configs = load_hyperpyyaml(f, overrides=overrides)

    marker("STAGE", "load_model")
    raw = configs[model_name]
    if gan:
        base_ckpt = os.path.join(args.model_dir, "hift.pt")
        if os.path.isfile(base_ckpt):
            sd = torch.load(base_ckpt, map_location="cpu", weights_only=True)
            gen_sd = {}
            for k, v in sd.items():
                if not torch.is_tensor(v):
                    continue
                if not k.startswith("generator."):
                    k = "generator." + k
                gen_sd[k] = v
            raw.load_state_dict(gen_sd, strict=False)
            log(f"[model] loaded generator weights from {base_ckpt} ({len(gen_sd)} tensors)")
    else:
        base_ckpt = os.path.join(args.model_dir, "llm.pt" if model_name == "llm" else "flow.pt")
        if os.path.isfile(base_ckpt):
            sd = torch.load(base_ckpt, map_location="cpu", weights_only=True)
            sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
            raw.load_state_dict(sd, strict=False)
            log(f"[model] loaded base weights from {base_ckpt} ({len(sd)} tensors)")
        else:
            log(f"[warn] base checkpoint not found: {base_ckpt}")

    raw.to(device)
    wrapped = make_single_model(raw, torch.nn)

    tc_key = "train_conf_gan" if gan else "train_conf"
    tc = configs[tc_key]
    tc["max_epoch"] = int(args.epochs)
    tc["accum_grad"] = 1 if gan else max(1, int(args.accum_grad))
    tc["log_interval"] = max(1, int(args.log_interval))
    tc["grad_clip"] = float(args.grad_clip)
    tc["save_per_step"] = -1
    tc["optim_conf"]["lr"] = float(args.gan_lr if gan else args.lr)
    if gan:
        tc["optim_conf_d"]["lr"] = float(args.gan_lr)

    if gan:
        def make_opt(kind, params, conf):
            if kind == "adam":
                return torch.optim.Adam(params, **conf)
            if kind == "adamw":
                return torch.optim.AdamW(params, **conf)
            raise ValueError(f"unknown optimizer: {kind}")

        optimizer = make_opt(tc["optim"], raw.generator.parameters(), tc["optim_conf"])
        scheduler = build_scheduler(tc["scheduler"], optimizer, tc.get("scheduler_conf", {}), (WarmupLR, NoamHoldAnnealing, ConstantLR))
        optimizer_d = make_opt(tc["optim_d"], raw.discriminator.parameters(), tc["optim_conf_d"])
        scheduler_d = build_scheduler(tc["scheduler_d"], optimizer_d, tc.get("scheduler_d_conf", {}), (WarmupLR, NoamHoldAnnealing, ConstantLR))
    else:
        def make_opt(kind, params, conf):
            if kind == "adam":
                return torch.optim.Adam(params, **conf)
            if kind == "adamw":
                return torch.optim.AdamW(params, **conf)
            raise ValueError(f"unknown optimizer: {kind}")

        optimizer = make_opt(tc["optim"], raw.parameters(), tc["optim_conf"])
        scheduler = build_scheduler(tc["scheduler"], optimizer, tc.get("scheduler_conf", {}), (WarmupLR, NoamHoldAnnealing, ConstantLR))
        optimizer_d, scheduler_d = None, None

    pipeline = configs["data_pipeline_gan" if gan else "data_pipeline"]
    marker("STAGE", "load_data")
    train_ds = Dataset(args.train_data, data_pipeline=pipeline, mode="train", gan=gan, dpo=False, shuffle=True, partition=True)
    cv_ds = Dataset(args.cv_data, data_pipeline=pipeline, mode="dev", gan=gan, dpo=False, shuffle=False, partition=False)
    train_loader = TrackedLoader(DataLoader(train_ds, batch_size=None, num_workers=0, pin_memory=False))
    cv_loader = TrackedLoader(DataLoader(cv_ds, batch_size=None, num_workers=0, pin_memory=False))

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.tb_dir, exist_ok=True)
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(args.tb_dir)
    except Exception as exc:  # noqa: BLE001
        log(f"[warn] tensorboard disabled: {exc}")

    info_dict = dict(tc)
    info_dict.update(
        {
            "model_dir": args.out_dir,
            "tensorboard_dir": args.tb_dir,
            "train_engine": "torch_ddp",
            "dtype": "bf16" if args.use_amp else "fp32",
            "step": 0,
            "epoch": 0,
            "batch_idx": 0,
            "tag": "TRAIN",
            "lr": optimizer.param_groups[0]["lr"],
            "grad_norm": 0.0,
        }
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.use_amp))
    executor = Executor(gan=gan)
    executor.epoch = 0

    marker("STAGE", "train")
    marker("PROGRESS", f"0/{args.epochs}")
    log(f"[train] model={model_name} epochs={args.epochs} lr={args.lr} accum={tc['accum_grad']} log_interval={tc['log_interval']}")
    for epoch in range(args.epochs):
        executor.epoch = epoch
        before = train_loader.count
        if gan:
            executor.train_one_epoc_gan(
                wrapped, optimizer, scheduler, optimizer_d, scheduler_d,
                train_loader, cv_loader, writer, info_dict, scaler, None,
            )
        else:
            executor.train_one_epoc(
                wrapped, optimizer, scheduler,
                train_loader, cv_loader, writer, info_dict, scaler, None,
            )
        if train_loader.count == before:
            raise RuntimeError("过滤后没有可用的训练样本（请检查音频时长、文本长度与数据）")
        marker("PROGRESS", f"{epoch + 1}/{args.epochs}")
        log(f"[epoch] {epoch + 1}/{args.epochs} finished, batches={train_loader.count - before}")

    if writer is not None:
        writer.close()
    marker("PROGRESS", f"{args.epochs}/{args.epochs}")
    marker("STAGE", "done")
    log(f"[done] {model_name} training finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"@@ERROR@@ {exc}", flush=True)
        sys.exit(1)
