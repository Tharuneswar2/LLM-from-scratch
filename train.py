import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR

from model.gpt import GPT
from data.dataset import LMDataset

# ---------------- CONFIG ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 4
lr = 3e-4
seq_len = 1024

# max_steps = 200       # short test run
# max_steps = 20_000
# max_steps = 50_000


total_steps = 100_000  # planned long training
warmup_steps = 1000

# ---------------- MODEL ----------------
model = GPT(
    vocab_size=32000,
    d_model=384,
    n_heads=6,
    n_layers=16
).to(device)

max_steps = 25000
resume_ckpt = "checkpoints/gpt_step_14000.pt"
  # set to latest checkpoint or None

# ---------------- DATA ----------------
dataset = LMDataset(
    data_dir="data/processed_en",
    seq_len=seq_len,
    max_files=30
)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    # num_workers=2,
    num_workers=0,

    pin_memory=True
)

# ---------------- OPTIMIZER ----------------
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr,
    weight_decay=0.1
)

def lr_lambda(step):
    if step < warmup_steps:
        return step / warmup_steps
    return max(0.0, (total_steps - step) / (total_steps - warmup_steps))

scheduler = LambdaLR(optimizer, lr_lambda)
scaler = GradScaler()

start_step = 0

if resume_ckpt is not None and os.path.exists(resume_ckpt):
    ckpt = torch.load(resume_ckpt, map_location=device)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    scheduler.load_state_dict(ckpt["scheduler"])

    start_step = ckpt["step"]
    print(f"Resumed training from step {start_step}")


# ---------------- CHECKPOINTS ----------------
os.makedirs("checkpoints", exist_ok=True)

# ---------------- TRAINING LOOP ----------------
model.train()

step = start_step

for x, y in loader:
    if step >= max_steps:
        break

    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)

    with autocast(device_type="cuda"):
        logits = model(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1)
        )

    scaler.scale(loss).backward()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    scaler.step(optimizer)
    scaler.update()
    scheduler.step()   # 🔥 THIS WAS MISSING

    if step % 100 == 0:

        print(f"Step {step:5d} | Loss: {loss.item():.4f}")

    if step > 0 and step % 1000 == 0:
        torch.save({
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, f"checkpoints/gpt_step_{step}.pt")

    step += 1

print("Training run finished.")
