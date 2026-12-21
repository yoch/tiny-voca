"""P6 learnability gate, second version (7 Dec), after the expert review of the first gate.

Changes from p6_learnability_gate.py:
- GCIs by SEDREAMS: minima of the mean-based signal (Blackman window of 1.75 mean T0) bound the search intervals, and the
  GCI is the largest peak of the order-20 LP residual in each interval; residual polarity chosen once for the voice;
- an interval is trusted if both ends are voiced, its length is within [0.7, 1.4] T0 and the residual peak at each end is
  at least 1.5 times the residual RMS over the surrounding period (threshold set on the 22 clips of the first gate,
  which are excluded from this kit: 0 / 1.5 / 2 / 2.5 gave 89 / 79 / 54 / 32 % trusted);
- the phase theta is continuous: trusted GCIs are anchors at multiples of 2 pi, and between anchors the F0 integral is
  rescaled to a whole number of periods (no jumps);
- the short loss is computed only on 128/32 frames whose centre lies in a trusted interval;
- the head is Conv1d(k=3) -> 128 -> GELU -> Conv1d(k=1) on [acoustic, harmonic and noise controls, log F0, voicing],
  last layer zero (identity at the start), trained on 100 M1 clips.
Pre-registered gates (NOTES.md, 7 Dec): (a) trusted share of voiced intervals >= 80 % pooled over 200 M1 clips;
(b) on each of the 2 held-out clips the head captures >= 60 % of the free mask's short128 gain, and beats the
unmasked network by ear on 2/2.
usage: p6_learnability_gate2.py gci|prep|free|head   (kit directory: model.pt, rows.jsonl, feat/, held.txt; SRC or ./src)"""
import sys, os, json, math, time, random, dataclasses, numpy as np, torch, soundfile as sf
sys.path.insert(0, os.environ.get("SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")))
import tiny_voca.model as M
from tiny_voca.infer import load_model
from tiny_voca.data import continuous_pitch
from tiny_voca.losses import SpectralLoss
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, sosfiltfilt, lfilter, find_peaks
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
mode = sys.argv[1]; OUT = os.environ.get("OUT", "out"); os.makedirs(OUT, exist_ok=True)
m = load_model("model.pt", "cpu", check_frontend=False).eval(); c = m.config; SR, HOP = c.sample_rate, c.hop
held = open("held.txt").read().split()
rows = [json.loads(l) for l in open("rows.jsonl")]
NTRAIN = int(os.environ.get("NTRAIN", "100"))
ORIG = M.pulse_train; THETA = {"th": None}
W = 128; WH = W // 4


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


def load(r):
    s = torch.load("feat/" + r["path"], map_location="cpu", weights_only=False)
    T = s["prosody"].shape[0]; L = T * HOP; t = s["wave"].numpy()[:L].astype(np.float64)
    curve, _ = continuous_pitch(s["prosody"][:, 0], s["prosody"][:, 1]); f0 = m.frequency(curve[None])
    voiced = s["prosody"][:, 1].numpy() > 0.5
    knots = torch.log(f0.double()); knots = torch.cat((knots, knots[:, -1:]), 1)
    pos = torch.arange(L, dtype=torch.float64) / HOP; lo = pos.floor().long(); w_ = pos - lo
    fr = torch.exp(knots[:, lo] * (1 - w_) + knots[:, lo + 1] * w_)[0].numpy()
    return s, T, L, t, curve, f0, voiced, fr


def lp_residual(x, order=20, frame=600, hop=120):
    """Order-20 LP residual, coefficients from a 25 ms Hann frame centred on each 5 ms block."""
    e = np.zeros_like(x); win = np.hanning(frame); pad = np.pad(x, (frame, frame))
    for s0 in range(0, len(x), hop):
        seg = pad[s0 + frame + hop // 2 - frame // 2: s0 + frame + hop // 2 + frame // 2] * win
        r = np.correlate(seg, seg, "full")[frame - 1: frame + order]
        if r[0] <= 1e-12: continue
        r[0] *= 1 + 1e-6
        a = np.concatenate(([1.0], -solve_toeplitz(r[:order], r[1:order + 1])))
        blk = pad[s0 + frame - order: s0 + frame + hop]
        e[s0:s0 + hop] = lfilter(a, [1.0], blk)[order:][:len(e[s0:s0 + hop])]
    return e


def sedreams(t, fr, voiced, res, polarity):
    T0m = SR / np.median(fr[np.repeat(voiced, HOP)[:len(fr)]]) if voiced.any() else SR / 100
    n = int(round(1.75 * T0m)) | 1; w = np.blackman(n)
    y = np.convolve(t, w / n, "same")
    y = y - np.convolve(y, np.ones(n) / n, "same")
    mins, _ = find_peaks(-y, distance=int(0.5 * T0m)); maxs, _ = find_peaks(y, distance=int(0.5 * T0m))
    sr = polarity * res; gci = []
    for a in mins:
        if not voiced[min(a // HOP, len(voiced) - 1)]: continue
        nxt = maxs[maxs > a]; b = nxt[0] if len(nxt) else a + int(0.6 * T0m)
        b = min(b, a + int(0.6 * T0m), len(sr) - 1)
        if b > a + 2: gci.append(a + int(np.argmax(sr[a:b])))
    return np.array(sorted(set(gci)), dtype=np.int64)


def trusted_intervals(gci, fr, voiced, res, polarity, ratio=1.5):
    sr = polarity * res; L = len(fr); out = []
    def strong(g):
        T0 = SR / fr[min(g, L - 1)]; a, b = max(0, int(g - T0 / 2)), min(L, int(g + T0 / 2))
        rms = np.sqrt(np.mean(sr[a:b] ** 2)) + 1e-12
        return sr[g] >= ratio * rms
    ok_end = [strong(g) for g in gci]
    for k in range(len(gci) - 1):
        g0, g1 = gci[k], gci[k + 1]; T0 = SR / fr[g0]
        v = voiced[min(g0 // HOP, len(voiced) - 1)] and voiced[min(g1 // HOP, len(voiced) - 1)]
        out.append((g0, g1, bool(v), bool(v and 0.7 * T0 <= g1 - g0 <= 1.4 * T0 and ok_end[k] and ok_end[k + 1])))
    return out


def old_detector(t, fr, voiced, L, T):
    """The first gate's detector, for comparison on the same definition of trust."""
    th0 = 2 * np.pi * np.cumsum(fr / SR)
    pulses = np.searchsorted(th0, 2 * np.pi * np.arange(1, int(th0[-1] / (2 * np.pi)) + 1))
    low = butter(6, [50, 900], "bp", fs=SR, output="sos"); lt = sosfiltfilt(low, t); dl = np.diff(lt, prepend=lt[0]); gci = []
    for p in pulses:
        T0 = SR / fr[min(p, L - 1)]; a, b = max(0, int(p - T0 / 2)), min(L - 1, int(p + T0 / 2))
        if b > a: gci.append(a + int(np.argmin(dl[a:b])))
    gci = np.array(sorted(set(gci))); n_v = n_ok = 0
    for k in range(len(gci) - 1):
        g0, g1 = gci[k], gci[k + 1]; T0 = SR / fr[g0]
        v = voiced[min(g0 // HOP, T - 1)] and voiced[min(g1 // HOP, T - 1)]
        n_v += v; n_ok += v and (0.6 * T0 <= g1 - g0 <= 1.5 * T0)
    return n_v, n_ok, gci


def continuous_theta(intervals, fr, L):
    """Trusted GCIs are anchors at multiples of 2 pi; between anchors the F0 integral is rescaled to whole periods."""
    anchors = sorted({g for g0, g1, _, ok in intervals if ok for g in (g0, g1)})
    cum = np.concatenate(([0.0], np.cumsum(fr / SR)))          # periods elapsed, cum[i] at sample i
    th = 2 * np.pi * cum[:L].copy()
    if not anchors: return th, np.zeros(L, bool)
    trusted_pair = {(g0, g1) for g0, g1, _, ok in intervals if ok}
    phase_at = {anchors[0]: 0.0}
    for a, b in zip(anchors, anchors[1:]):
        k = 1 if (a, b) in trusted_pair else max(1, int(round(cum[b] - cum[a])))
        phase_at[b] = phase_at[a] + k
        span = cum[a:b + 1] - cum[a]; span = span / max(span[-1], 1e-9) * k
        th[a:b + 1] = 2 * np.pi * (phase_at[a] + span)
    a0, a1 = anchors[0], anchors[-1]
    th[:a0] = 2 * np.pi * (cum[:a0] - cum[a0])                  # back from the first anchor
    th[a1:] = 2 * np.pi * (phase_at[a1] + cum[a1:L] - cum[a1])  # on from the last anchor
    inside = np.zeros(L, bool)
    for g0, g1, _, ok in intervals:
        if ok: inside[g0:g1] = True
    return th, inside


def polarity_for_voice(sample_rows):
    """+1 or -1: the residual sign that gives more trusted intervals on a few clips."""
    score = {1: 0, -1: 0}
    for r in sample_rows:
        s, T, L, t, curve, f0, voiced, fr = load(r); res = lp_residual(t)
        for p in (1, -1):
            iv = trusted_intervals(sedreams(t, fr, voiced, res, p), fr, voiced, res, p)
            score[p] += sum(ok for *_, ok in iv)
    return max(score, key=score.get), score


if mode == "gci":
    pol, score = polarity_for_voice(rows[:10]); print("polarity", pol, score, flush=True)
    stats = []
    for r in rows:
        s, T, L, t, curve, f0, voiced, fr = load(r); res = lp_residual(t)
        iv = trusted_intervals(sedreams(t, fr, voiced, res, pol), fr, voiced, res, pol)
        n_v, n_ok = sum(v for _, _, v, _ in iv), sum(ok for *_, ok in iv)
        o_v, o_ok, og = old_detector(t, fr, voiced, L, T)
        new_t = np.array(sorted({g for g0, g1, _, ok in iv if ok for g in (g0, g1)}), dtype=np.int64)
        dist = np.abs(og[np.clip(np.searchsorted(og, new_t), 0, len(og) - 1)] - new_t) if len(og) and len(new_t) else np.array([])
        if len(og) and len(new_t):
            dist = np.minimum(dist, np.abs(og[np.clip(np.searchsorted(og, new_t) - 1, 0, len(og) - 1)] - new_t))
        stats.append({"id": r["id"], "voiced_intervals": int(n_v), "trusted": int(n_ok), "old_voiced": int(o_v), "old_trusted": int(o_ok),
                      "agree_dist": dist.tolist()})
    tot = {k: sum(x[k] for x in stats) for k in ("voiced_intervals", "trusted", "old_voiced", "old_trusted")}
    summary = {"polarity": pol, "clips": len(stats), **tot, "share_new": tot["trusted"] / max(tot["voiced_intervals"], 1),
               "share_old": tot["old_trusted"] / max(tot["old_voiced"], 1),
               "old_vs_new_gci_distance_samples_p25_p50_p75": [float(np.percentile(sum((x["agree_dist"] for x in stats), []), q)) for q in (25, 50, 75)],
               "clip_share_new_p10_p50_p90": [float(np.percentile([x["trusted"] / max(x["voiced_intervals"], 1) for x in stats], q)) for q in (10, 50, 90)]}
    print(json.dumps(summary), flush=True)
    for x in stats: x.pop("agree_dist")
    json.dump({"summary": summary, "clips": stats}, open(OUT + "/gci.json", "w"), indent=1)
    raise SystemExit

if mode == "prep":
    pol = json.load(open(OUT + "/gci.json"))["summary"]["polarity"]
    use = held + [r["id"] for r in rows if r["id"] not in held][:NTRAIN]
    data = {}
    for r in rows:
        if r["id"] not in use: continue
        s, T, L, t, curve, f0, voiced, fr = load(r); res = lp_residual(t)
        iv = trusted_intervals(sedreams(t, fr, voiced, res, pol), fr, voiced, res, pol)
        th, inside = continuous_theta(iv, fr, L)
        n = L // WH + 1
        keep = torch.from_numpy(inside[np.minimum(np.arange(n) * WH, L - 1)])
        with torch.no_grad():
            tok = torch.tensor(r["tokens"])[None]; st = torch.tensor(r["stress"])[None]; spk = torch.tensor([c.speakers.index(r["speaker"])])
            hidden, mask = m.encode(tok, st, torch.tensor([tok.shape[1]]), spk)
            frames, fmask, _ = m.expand(hidden, torch.tensor(r["durations"])[None], mask, spk)
            ph, _ = m.predict_prosody(frames, fmask)
            pros = torch.stack((curve, s["prosody"][:, 1], (s["prosody"][:, 2] - c.energy_mean) / c.energy_scale), -1)[None]
            acoustic = m.decode(ph, pros, fmask)
        data[r["id"]] = {"id": r["id"], "T": T, "target": torch.from_numpy(t).float()[None], "f0": f0,
                         "voiced": torch.from_numpy(voiced), "theta": torch.from_numpy(th)[None].double(), "keep": keep,
                         "acoustic": acoustic, "trusted_share": float(keep.float().mean())}
        print("prep", r["id"], T, "frames kept", round(float(keep.float().mean()), 3), flush=True)
        if r["id"] not in held and float(keep.float().mean()) < 0.05: del data[r["id"]]   # nothing to learn from
    torch.save(data, OUT + "/data.pt"); raise SystemExit

data = torch.load(OUT + "/data.pt", weights_only=False)
spec = SpectralLoss(SR); win = torch.hann_window(W)
fb = torch.from_numpy((np.fft.rfftfreq(W, 1 / SR) >= 800) & (np.fft.rfftfreq(W, 1 / SR) <= 4000))


def short_loss(w, target, keep):
    A = torch.stft(w[0], W, WH, window=win, return_complex=True).abs()[fb]
    B = torch.stft(target[0], W, WH, window=win, return_complex=True).abs()[fb]
    n = min(A.shape[1], B.shape[1], len(keep)); k = keep[:n]
    if not bool(k.any()): return w.sum() * 0
    return (torch.log(A[:, :n][:, k] + 1e-5) - torch.log(B[:, :n][:, k] + 1e-5)).abs().mean()


voc = M.SourceFilter(dataclasses.replace(c, harmonic_mask_order=2)); voc.load_state_dict(m.vocoder.state_dict(), strict=False)
for p in voc.parameters(): p.requires_grad_(False)
LINEAR = voc.mask; OUTS = LINEAR.out_features; EXTRA = {}


class Fixed(torch.nn.Module):
    def __init__(self, v): super().__init__(); self.v = torch.nn.Parameter(v.clone())
    def forward(self, hidden): return self.v[None]


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        fc = c.effective_frame_channels; ins = fc + voc.harmonic.out_features + voc.noise.out_features + 2
        self.norm = torch.nn.LayerNorm(ins)
        self.a = torch.nn.Conv1d(ins, 128, 3, padding=1); self.b = torch.nn.Conv1d(128, OUTS, 1)
        torch.nn.init.zeros_(self.b.weight); torch.nn.init.zeros_(self.b.bias)

    def forward(self, hidden):
        x = torch.cat((hidden, voc.harmonic(hidden), voc.noise(hidden), EXTRA["lf0"], EXTRA["v"]), -1)
        return self.b(torch.nn.functional.gelu(self.a(self.norm(x).transpose(1, 2)))).transpose(1, 2)


def render(d, noise=None):
    THETA["th"] = d["theta"]
    EXTRA["lf0"] = (torch.log(d["f0"].float()) - math.log(100.0))[..., None]
    EXTRA["v"] = d["voiced"].float()[None, :, None]
    return voc(d["acoustic"], d["f0"], torch.tensor([d["T"]]), noise=noise)


def losses(d, w):
    s, ml = spec(w, d["target"], torch.tensor([d["T"] * HOP])); sl = short_loss(w, d["target"], d["keep"]); return s, ml, sl


def evaluate(tag, d):
    with torch.no_grad():
        w = render(d, torch.randn(1, d["T"] * HOP, generator=torch.Generator().manual_seed(0)))
        s, ml, sl = losses(d, w)
    sf.write(f"{OUT}/{d['id']}_{tag}.wav", w[0].numpy(), SR, subtype="PCM_16")
    return {"stft": round(float(s), 4), "mel": round(float(ml), 4), "short128": round(float(sl), 4)}


report = {}
if mode == "free":
    for rid in held:
        d = data[rid]; voc.mask = LINEAR; report[f"{rid}/net_al"] = evaluate("net_al", d)
        voc.mask = Fixed(torch.zeros(d["T"], OUTS)); opt = torch.optim.Adam(voc.mask.parameters(), lr=0.02); t0 = time.time()
        for it in range(1500):
            s, ml, sl = losses(d, render(d)); loss = 2 * s + 10 * ml + 2 * sl
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 250 == 0: print(rid, "free", it, round(float(sl), 4), round(time.time() - t0), flush=True)
        report[f"{rid}/net_free"] = evaluate("net_free", d); print(rid, report, flush=True)
        json.dump(report, open(OUT + "/free.json", "w"), indent=1)
if mode == "head":
    torch.manual_seed(0)
    train = [k for k in data if k not in held]; rng = random.Random(0)
    head = Head(); voc.mask = head
    opt = torch.optim.AdamW(head.parameters(), lr=float(os.environ.get("LR", "1e-3")), weight_decay=1e-4); t0 = time.time()
    ITERS = int(os.environ.get("ITERS", "8000"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    for it in range(ITERS):
        d = data[rng.choice(train)]; s, ml, sl = losses(d, render(d)); loss = 2 * s + 10 * ml + 2 * sl
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == ITERS - 1:
            with torch.no_grad(): hs = [round(float(losses(data[h], render(data[h]))[2]), 4) for h in held]
            print("head", it, "train short", round(float(sl), 4), "held short", hs, round(time.time() - t0), flush=True)
    for rid in held: report[f"{rid}/net_head"] = evaluate("net_head", data[rid])
    for rid in train[:5]:
        voc.mask = LINEAR; report[f"{rid}/train_al"] = evaluate("net_al", data[rid])
        voc.mask = head; report[f"{rid}/train_head"] = evaluate("net_head", data[rid])
    torch.save(head.state_dict(), OUT + "/head.pt"); json.dump(report, open(OUT + "/head.json", "w"), indent=1); print(report, flush=True)
