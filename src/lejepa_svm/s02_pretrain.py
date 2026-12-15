"""
Step 2 - LeJEPA self-supervised pre-training (NO labels, training records only).
Loss = (1 - lambda) * JEPA prediction (every view -> mean global-view embedding) + lambda * SIGReg.
Saves models/lejepa_encoder_seed{s}.pt and logs/loss_history.csv.
Skips a seed if its model already exists (set RETRAIN=1 to force). ~6 min per seed on a laptop CPU.
"""
import os, time
import numpy as np, pandas as pd, torch
from .common import (prepare_windows, LeJEPA, sigreg, MODELS, LOGS, SEEDS, EPOCHS, BS, LR, LAMBDA,
                    G_CROP, L_CROP, NG, NL, WIN)

torch.set_num_threads(os.cpu_count())
_, _, W_tr, _, _, _, _, _ = prepare_windows()
Xpre = torch.tensor(W_tr.reshape(-1, WIN), dtype=torch.float32)
print(f"pre-training windows: {len(Xpre)}")

def crops(x, L, n, g):
    idx = torch.randint(0, x.shape[1] - L + 1, (n, x.shape[0]), generator=g); out = []
    for i in range(n):
        v = torch.stack([x[b, idx[i, b]:idx[i, b] + L] for b in range(x.shape[0])])
        out.append(v + 0.05 * torch.randn(v.shape, generator=g))
    return out

hist_rows = []
for seed in SEEDS:
    path = os.path.join(MODELS, f"lejepa_encoder_seed{seed}.pt")
    if os.path.exists(path) and os.environ.get("RETRAIN") != "1":
        print(f"seed {seed}: model exists, skipping (RETRAIN=1 to retrain)"); continue
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); t0 = time.time()
    model = LeJEPA(); opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=0.05)
    steps = EPOCHS * int(np.ceil(len(Xpre) / BS))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps)
    for ep in range(EPOCHS):
        perm = torch.randperm(len(Xpre), generator=g); tot = np.zeros(3); nb = 0; model.train()
        for i in range(0, len(Xpre), BS):
            x = Xpre[perm[i:i + BS]]
            if len(x) < 8: continue
            zg = [model(v) for v in crops(x, G_CROP, NG, g)]; zl = [model(v) for v in crops(x, L_CROP, NL, g)]
            center = torch.stack(zg).mean(0)
            pred = torch.stack([((z - center) ** 2).mean() for z in zg + zl]).mean()
            reg = torch.stack([sigreg(z) for z in zg + zl]).mean()
            loss = (1 - LAMBDA) * pred + LAMBDA * reg
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += [loss.item(), pred.item(), reg.item()]; nb += 1
        h = tot / nb; hist_rows.append(dict(seed=seed, epoch=ep, total=h[0], pred=h[1], sigreg=h[2]))
        if ep % 10 == 0 or ep == EPOCHS - 1:
            print(f"seed {seed} ep {ep:3d} loss {h[0]:.4f} pred {h[1]:.4f} sigreg {h[2]:.4f}", flush=True)
    torch.save(model.state_dict(), path); print(f"seed {seed} saved ({time.time()-t0:.0f}s)")
if hist_rows:
    pd.DataFrame(hist_rows).to_csv(os.path.join(LOGS, "loss_history.csv"), index=False)
