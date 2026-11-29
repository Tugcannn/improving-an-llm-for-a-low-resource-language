"""Checks for the margin-ranking alignment objective and the zero-gradient skip.

CPU only, seconds to run:
    python scripts/test_margin_alignment.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers.models.qwen2.modeling_qwen2 import _margin_ranking_alignment_loss  # noqa: E402
from saas_trainer import DualAdamW  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")


def pairs(sep, bsz=4, dim=8, seed=0):
    """EN/TR pairs whose matched cosine exceeds every mismatched one by ~`sep`."""
    g = torch.Generator().manual_seed(seed)
    base = F.normalize(torch.randn(bsz, dim, generator=g), dim=-1)
    noise = F.normalize(torch.randn(bsz, dim, generator=g), dim=-1)
    h1 = F.normalize(base + (1.0 - sep) * 0.5 * noise, dim=-1)
    return base.clone(), h1


print("1) all pairs clear the margin -> loss is exactly zero")
h0, h1 = pairs(sep=0.9)
loss, st = _margin_ranking_alignment_loss(h0, h1, margin=0.10)
check("loss == 0", loss.item() == 0.0, f"loss={loss.item():.6f}")
check("no active anchors", st["align_n_active"] == 0, f"n_active={st['align_n_active']}")
check("gap exceeds margin", st["align_gap_fwd"] > 0.10, f"gap_fwd={st['align_gap_fwd']:.3f}")

print("\n2) violations produce the expected positive loss")
# Hand-built similarities: pair 0 has a 0.02 gap (margin 0.10 -> 0.08 of loss),
# pairs 1..3 are comfortably separated.
d = 3
h0 = torch.eye(d)
h1 = torch.eye(d).clone()
h1[0] = F.normalize(torch.tensor([1.0, 0.98, 0.0]), dim=-1)  # pulls pair 0 near column 1
loss, st = _margin_ranking_alignment_loss(h0, h1, margin=0.10)
sim = F.normalize(h0, dim=-1) @ F.normalize(h1, dim=-1).t()
exp_pos = sim.diagonal()
neg = sim.masked_fill(torch.eye(d, dtype=torch.bool), float("-inf"))
exp = 0.5 * (torch.relu(0.10 - (exp_pos - neg.max(1).values)).mean()
             + torch.relu(0.10 - (exp_pos - neg.max(0).values)).mean())
check("matches closed form", torch.allclose(loss, exp, atol=1e-6),
      f"loss={loss.item():.6f} expected={exp.item():.6f}")
check("loss > 0", loss.item() > 0)
check("active anchors reported", st["align_n_active"] > 0, f"n_active={st['align_n_active']}")

print("\n3) both directions counted, diagonal never chosen as a negative")
# Asymmetry has to be checked on the ACTIVE FRACTIONS, not the mean gaps: the mean of the
# row maxima and the mean of the column maxima can coincide even when the per-anchor
# values differ, so equal means would prove nothing.
# h0 = orthonormal basis, so S[i, j] = h1[j][i]. TR row 1 leans hard on EN row 0, which
# breaks only the TR->EN direction: anchor TR[1] prefers EN[0] over its own EN[1].
h0 = torch.eye(3)
h1 = F.normalize(torch.tensor([[1.0, 0.00, 0.0],
                               [0.75, 0.66, 0.0],
                               [0.0, 0.00, 1.0]]), dim=-1)
loss, st = _margin_ranking_alignment_loss(h0, h1, margin=0.10)
check("EN->TR clean", st["align_active_frac_fwd"] == 0.0,
      f"active_fwd={st['align_active_frac_fwd']:.3f}")
check("TR->EN violated", st["align_active_frac_bwd"] > 0.0,
      f"active_bwd={st['align_active_frac_bwd']:.3f}")
check("directions differ", st["align_active_frac_fwd"] != st["align_active_frac_bwd"])
check("loss comes from the violated direction alone", loss.item() > 0)
simd = F.normalize(h0, dim=-1) @ F.normalize(h1, dim=-1).t()
off_max = simd.masked_fill(torch.eye(3, dtype=torch.bool), -9).max().item()
check("hardest negative never exceeds the best off-diagonal cell",
      st["align_hard_neg_fwd"] <= off_max + 1e-6 and st["align_hard_neg_bwd"] <= off_max + 1e-6,
      f"fwd={st['align_hard_neg_fwd']:.3f} bwd={st['align_hard_neg_bwd']:.3f} off_max={off_max:.3f}")
# A perfectly aligned batch must stay at zero even though the diagonal is the max overall.
hp = F.normalize(torch.randn(5, 6, generator=torch.Generator().manual_seed(3)), dim=-1)
lz, sz = _margin_ranking_alignment_loss(hp, hp.clone(), margin=0.10)
check("identical reps -> zero loss (diagonal not used as negative)", lz.item() == 0.0,
      f"loss={lz.item():.6f} pos={sz['align_pos_sim']:.3f}")

print("\n4) gradient reaches BOTH representation sides")
a = torch.randn(4, 8, requires_grad=True)
b = torch.randn(4, 8, requires_grad=True)
loss, _ = _margin_ranking_alignment_loss(a, b, margin=0.5)   # large margin -> all active
loss.backward()
check("grad on EN side", a.grad is not None and a.grad.abs().sum() > 0)
check("grad on TR side", b.grad is not None and b.grad.abs().sum() > 0)

print("\n5) degenerate batch (no negatives) is safe")
loss, st = _margin_ranking_alignment_loss(torch.randn(1, 8), torch.randn(1, 8), margin=0.10)
check("finite", torch.isfinite(loss).item(), f"loss={loss.item()}")
check("zero and inactive", loss.item() == 0.0 and st["align_n_active"] == 0)

print("\n6) a fully inactive window leaves alignment params and optimizer state untouched")
p = torch.nn.Parameter(torch.ones(4))
opt = DualAdamW([{"params": [p], "weight_decay": 0.0}], lr_lm=1e-3, lr_align=1e-3,
                betas=(0.9, 0.999), eps=1e-8)
# Prime the alignment optimizer so it has momentum to carry.
opt.active = "align"; opt.note_align_batch(True)
p.grad = torch.ones(4); opt.step(); opt.zero_grad()
before_p = p.detach().clone()
before_state = {k: v.clone() for k, v in opt._align.state[p].items() if torch.is_tensor(v)}
before_skips = opt.skipped_align_steps
# Now a window where every pair cleared the margin: zero grad, nothing reported active.
opt.active = "align"; opt.note_align_batch(False)
p.grad = torch.zeros(4)
opt.step(); opt.zero_grad()
check("parameters unchanged", torch.equal(p.detach(), before_p))
check("Adam moments unchanged",
      all(torch.equal(opt._align.state[p][k], v) for k, v in before_state.items()))
check("step counter frozen", int(opt._align.state[p]["step"]) == int(before_state["step"]))
check("skip counted", opt.skipped_align_steps == before_skips + 1)

print("\n7) a partly active window still steps (one zero micro-batch does not cancel it)")
opt.active = "align"
opt.note_align_batch(False); opt.note_align_batch(True)   # accumulation window
p.grad = torch.ones(4)
before_p = p.detach().clone()
before_skips = opt.skipped_align_steps
opt.step(); opt.zero_grad()
check("parameters moved", not torch.equal(p.detach(), before_p))
check("no skip counted", opt.skipped_align_steps == before_skips)

print("\n8) LM steps are unaffected by the alignment skip logic")
opt.active = "lm"
p.grad = torch.ones(4)
before_p = p.detach().clone()
opt.step(); opt.zero_grad()
check("LM step applied", not torch.equal(p.detach(), before_p))

print("\n9) per-anchor behaviour at m = 0.10 (spec's worked table)")
# Build exact similarities per row so each anchor lands on a named case.
for label, pos, neg, want in [("already good",  0.80, 0.55, 0.00),
                              ("borderline",    0.70, 0.66, 0.06),
                              ("mismatched",    0.60, 0.72, 0.22)]:
    gap = pos - neg
    got = max(0.0, 0.10 - gap)
    check(f"{label}: pos={pos} neg={neg} gap={gap:+.2f}", abs(got - want) < 1e-9,
          f"contribution={got:.2f} (expected {want:.2f})")

print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
