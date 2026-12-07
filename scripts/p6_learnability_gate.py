"""P6 learnability gate (6 Dec). Can the coded glottal-phase mask head (order 2) be PREDICTED from the network's own features?
Frozen published fr5v model, guided by oracle durations/prosody (as step 0), oscillator aligned to the recording's GCIs
(step-0 method). The network's own harmonic/noise controls are kept; only the mask is fitted, loss al_short
(2 stft + 10 mel + 2 log-mag L1 at 128/32, 0.8-4 kHz, voiced frames). Arms on the 2 held-out clips:
  net_al   : no mask (reference, judged buzzing at step 3)
  net_free : free per-frame mask coefficients fitted on the clip itself (oracle upper bound with network controls)
  net_head : Linear(acoustic -> mask coefficients) trained on the TRAIN clips only, applied to the held-out clips
usage: p6learn.py prep|free|head   (run in the kit directory: model.pt, rows.jsonl, feat/, held.txt; SRC or ./src)"""
import sys, os, json, math, time, random, dataclasses, numpy as np, torch, soundfile as sf
sys.path.insert(0, os.environ.get("SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")))
import tiny_voca.model as M
from tiny_voca.infer import load_model
from tiny_voca.data import continuous_pitch
from tiny_voca.losses import SpectralLoss
from scipy.signal import butter, sosfiltfilt
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
mode = sys.argv[1]; OUT = "out"; os.makedirs(OUT, exist_ok=True)
m = load_model("model.pt", "cpu", check_frontend=False).eval(); c = m.config; SR, HOP = c.sample_rate, c.hop
held = open("held.txt").read().split()
rows = [json.loads(l) for l in open("rows.jsonl")]
ORIG = M.pulse_train; THETA = {"th": None}
def train_from(frequency, limit, theta):
    harmonics = (limit * SR / frequency).clamp_min(1.0); whole = torch.floor(harmonics)
    den = 2 * torch.sin(theta / 2); tiny = den.abs() < 1e-7
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(den), den) - 0.5)
    return ((core + (harmonics - whole) * torch.cos((whole + 1) * theta)) * torch.sqrt(2.0 / harmonics)).float()
def patched(f0, sample_rate, hop, limit=0.47, phase=None, return_phase=False):
    if THETA["th"] is None: return ORIG(f0, sample_rate, hop, limit, phase, return_phase)
    un = THETA["th"]
    freq = torch.clamp(torch.diff(un, prepend=un[:, :1] - (un[:, 1:2] - un[:, :1])) * SR / (2 * math.pi), 30, 1000)
    th = torch.remainder(un, 2 * math.pi); p = train_from(freq, limit, th)
    return (p, th.float()) if return_phase else p
M.pulse_train = patched

def prep(r):
    s = torch.load("feat/" + r["path"], map_location="cpu", weights_only=False)
    T = s["prosody"].shape[0]; L = T * HOP; t = s["wave"].numpy()[:L]
    curve, _ = continuous_pitch(s["prosody"][:, 0], s["prosody"][:, 1]); f0 = m.frequency(curve[None])
    voiced = s["prosody"][:, 1].numpy() > 0.5
    knots = torch.log(f0.double()); knots = torch.cat((knots, knots[:, -1:]), 1)
    pos = torch.arange(L, dtype=torch.float64) / HOP; lo = pos.floor().long(); w_ = pos - lo
    fr = torch.exp(knots[:, lo] * (1 - w_) + knots[:, lo + 1] * w_)[0].numpy()
    th0 = 2 * np.pi * np.cumsum(fr / SR)
    pulses = np.searchsorted(th0, 2 * np.pi * np.arange(1, int(th0[-1] / (2 * np.pi)) + 1))
    low = butter(6, [50, 900], "bp", fs=SR, output="sos"); lt = sosfiltfilt(low, t); dl = np.diff(lt, prepend=lt[0]); gci = []
    for p in pulses:
        T0 = SR / fr[min(p, L - 1)]; a, b = max(0, int(p - T0 / 2)), min(L - 1, int(p + T0 / 2))
        if b > a: gci.append(a + int(np.argmin(dl[a:b])))
    gci = np.array(sorted(set(gci))); goodset = []
    for k in range(len(gci) - 1):
        g0, g1 = gci[k], gci[k + 1]; T0 = SR / fr[g0]
        goodset.append((g0, g1, (0.6 * T0 <= g1 - g0 <= 1.5 * T0) and voiced[min(g0 // HOP, T - 1)] and voiced[min(g1 // HOP, T - 1)]))
    inc = 2 * np.pi * fr / SR
    for g0, g1, ok in goodset:
        if ok: inc[g0:g1] = 2 * np.pi / (g1 - g0)
    th = np.cumsum(inc)
    for g0, g1, ok in goodset:
        if ok: th[g0:] += (np.round(th[g0] / (2 * np.pi)) * 2 * np.pi) - th[g0]
    with torch.no_grad():
        tok = torch.tensor(r["tokens"])[None]; st = torch.tensor(r["stress"])[None]; spk = torch.tensor([c.speakers.index(r["speaker"])])
        hidden, mask = m.encode(tok, st, torch.tensor([tok.shape[1]]), spk)
        frames, fmask, _ = m.expand(hidden, torch.tensor(r["durations"])[None], mask, spk)
        ph, _ = m.predict_prosody(frames, fmask)
        pros = torch.stack((curve, s["prosody"][:, 1], (s["prosody"][:, 2] - c.energy_mean) / c.energy_scale), -1)[None]
        acoustic = m.decode(ph, pros, fmask)
    trusted = float(np.mean([ok for _, _, ok in goodset])) if goodset else 0.0
    return {"id": r["id"], "T": T, "target": torch.from_numpy(t).float()[None], "f0": f0, "voiced": torch.from_numpy(voiced),
            "theta": torch.from_numpy(th)[None].double(), "acoustic": acoustic, "trusted": trusted}

if mode == "prep":
    data = {}
    for r in rows:
        d = prep(r); data[r["id"]] = d; print("prep", r["id"], d["T"], "trusted", round(d["trusted"], 2), flush=True)
    torch.save(data, OUT + "/data.pt"); raise SystemExit

data = torch.load(OUT + "/data.pt", weights_only=False)
spec = SpectralLoss(SR); W = 128; win = torch.hann_window(W)
fb = torch.from_numpy((np.fft.rfftfreq(W, 1 / SR) >= 800) & (np.fft.rfftfreq(W, 1 / SR) <= 4000))
def short_loss(w, target, frame_mask):
    A = torch.stft(w[0], W, W // 4, window=win, return_complex=True).abs()[fb]
    B = torch.stft(target[0], W, W // 4, window=win, return_complex=True).abs()[fb]
    n = min(A.shape[1], B.shape[1]); A, B = A[:, :n], B[:, :n]
    keep = frame_mask[torch.clamp(torch.arange(n) * (W // 4) // HOP, max=len(frame_mask) - 1)]
    return (torch.log(A[:, keep] + 1e-5) - torch.log(B[:, keep] + 1e-5)).abs().mean()
voc = M.SourceFilter(dataclasses.replace(c, harmonic_mask_order=2)); voc.load_state_dict(m.vocoder.state_dict(), strict=False)
for p in voc.parameters(): p.requires_grad_(False)
head = voc.mask
class Fixed(torch.nn.Module):
    def __init__(self, v): super().__init__(); self.v = torch.nn.Parameter(v.clone())
    def forward(self, hidden): return self.v[None]
def render(d, noise=None):
    THETA["th"] = d["theta"]; return voc(d["acoustic"], d["f0"], torch.tensor([d["T"]]), noise=noise)
def losses(d, w):
    s, ml = spec(w, d["target"], torch.tensor([d["T"] * HOP])); sl = short_loss(w, d["target"], d["voiced"]); return s, ml, sl
def evaluate(tag, d):
    with torch.no_grad():
        w = render(d, torch.randn(1, d["T"] * HOP, generator=torch.Generator().manual_seed(0)))
        s, ml, sl = losses(d, w)
    sf.write(f"{OUT}/{d['id']}_{tag}.wav", w[0].numpy(), SR, subtype="PCM_16")
    return {"stft": round(float(s), 4), "mel": round(float(ml), 4), "short128": round(float(sl), 4)}
report = {}
if mode == "free":
    for rid in held:
        d = data[rid]; voc.mask = head; report[f"{rid}/net_al"] = evaluate("net_al", d)
        voc.mask = Fixed(torch.zeros(d["T"], head.out_features)); opt = torch.optim.Adam(voc.mask.parameters(), lr=0.02); t0 = time.time()
        for it in range(1500):
            s, ml, sl = losses(d, render(d)); loss = 2 * s + 10 * ml + 2 * sl
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 250 == 0: print(rid, "free", it, round(float(sl), 4), round(time.time() - t0), flush=True)
        report[f"{rid}/net_free"] = evaluate("net_free", d); print(rid, report, flush=True)
        json.dump(report, open(OUT + "/free.json", "w"), indent=1)
if mode == "head":
    train = [k for k in data if k not in held]; rng = random.Random(0)
    head.weight.requires_grad_(True); head.bias.requires_grad_(True); voc.mask = head
    opt = torch.optim.Adam([head.weight, head.bias], lr=float(os.environ.get("LR", "3e-3"))); t0 = time.time(); ITERS = int(os.environ.get("ITERS", "3000"))
    for it in range(ITERS):
        d = data[rng.choice(train)]; s, ml, sl = losses(d, render(d)); loss = 2 * s + 10 * ml + 2 * sl
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 250 == 0 or it == ITERS - 1:
            with torch.no_grad(): hs = [round(float(losses(data[h], render(data[h]))[2]), 4) for h in held]
            print("head", it, "train short", round(float(sl), 4), "held short", hs, round(time.time() - t0), flush=True)
    for rid in held: report[f"{rid}/net_head"] = evaluate("net_head", data[rid])
    for rid in train[:3]:
        report[f"{rid}/train_head"] = evaluate("net_head", data[rid])
    torch.save(head.state_dict(), OUT + "/head.pt"); json.dump(report, open(OUT + "/head.json", "w"), indent=1); print(report, flush=True)
