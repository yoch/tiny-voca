"""Offline phoneme-level forced alignment. Annotation time only.

A pretrained multilingual phoneme recogniser (wav2vec 2.0 fine-tuned with CTC on
eSpeak phoneme labels, ``facebook/wav2vec2-lv-60-espeak-cv-ft``) labels the
existing recordings. It is used ONLY to annotate training data: none of its
weights, features or outputs enter the TTS model, which never sees it.

Why this replaces the learned Gaussian aligner: that objective normalised scores
over the token positions of one utterance, so a frequent token whose key matched
the average spectrum (first BOS, later the word spaces) won the softmax on most
frames and every other token was left with single frames. Here each frame is
scored against phoneme classes shared by the whole language, and the transcript
only constrains their order.

Per utterance:
1. CTC Viterbi alignment of the eSpeak phoneme sequence (20 ms frames).
2. This recogniser emits a label once, at the START of the phone (measured on
   our recordings against pitch-tracker voicing flips: a phone begins about
   19 ms before the start of its first emission frame, for both voices; see
   ``scripts/calibrate_aligner_timing.py``). A phone therefore lasts from its
   own onset to the next phone's onset.
3. Silence is found from signal energy at acoustic resolution and given to the
   explicit pause-capable token at that position (BOS, EOS, punctuation, word
   boundary). Tokens without a pause get zero frames.
4. Durations are counted on the acoustic frame grid, so they sum to the frame
   count exactly and every phoneme has at least one frame.

``refine.py`` can then sharpen the boundaries with a classifier trained from
scratch on these labels.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import re
import unicodedata
import numpy as np

from .text import PHONE_SET, PUNCTUATION, SP, SYMBOL_TO_ID, UNK, VOICELESS, VOWEL_SET, Phonemized

ALIGNER_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
ALIGNER_RATE = 16000
ALIGNER_STRIDE = 320          # samples at 16 kHz: 20 ms
ALIGNER_CENTER = 200          # a frame's centre: 12.5 ms after its start
ALIGNMENT_VERSION = 8
PAUSING = (",", ".", "?", "!", ";", ":", "—", "…")
# Every inventory phone is a label of the recogniser (checked when it loads);
# only the unknown-phone token needs a stand-in.
ALIGNER_LABEL_FALLBACK = {UNK: "<unk>"}

# French silent-liaison orthographic endings for acoustic optional-liaison verification (B3).
_LIAISON_ORTH_ENDINGS = {
    "z": ("s", "x", "z"),
    "t": ("t", "d"),
    "n": ("n",),
    "ʁ": ("er",),
    "p": ("p",),
}
# Mandatory French liaison triggers (determiners, subject clitics, short prepositions,
# small numerals) that must NEVER be pruned even if a single clip is noisy.
_OBLIGATORY_LIAISON_WORDS = frozenset({
    "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "aux",
    "un", "aucun", "mon", "ton", "son", "en", "on", "nous", "vous", "ils", "elles",
    "dans", "chez", "sans", "sous", "quand", "deux", "trois", "six", "dix",
    "petit", "grand", "bon", "tout", "très", "quelques", "plusieurs",
})
_NASAL_VOWELS = frozenset({"ɑ̃", "ɛ̃", "ɔ̃", "œ̃"})
_ORTH_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ]+(?:['’-][A-Za-zÀ-ÖØ-öø-ÿŒœ]+)*")


_STOP_PHONES = frozenset(("p", "t", "k", "b", "d", "ɡ", "tʃ", "dʒ"))
_H00_RE = re.compile(r"\b\d+\s*(?:h\s*00(?:\s*min)?|:00)\b", re.IGNORECASE)
_DEC_NUM_RE = re.compile(r"(?<!\d)\d+[.,]\d+(?![.,]\d)")


@dataclass(frozen=True)
class AlignmentSettings:
    onset_offset_seconds: float = -0.019   # phone onset relative to the start of its first emission frame
    min_pause_frames: int = 7              # ~75 ms of silence: less stays with the neighbouring phones (stop closures)
    min_punct_pause_frames: int = 4        # ~43 ms on explicit punctuation (unless followed by voiceless stop p/t/k)
    silence_below_peak_db: float = 35.0
    silence_above_floor_db: float = 8.0
    silence_ceiling_below_peak_db: float = 30.0
    energy_window: int = 512
    verify_optional_liaisons: bool = False
    liaison_max_prob: float = 0.05
    liaison_min_delta: float = 1.0
    bidirectional_liaisons: bool = False
    detect_divergences: bool = False
    check_numeric_mismatch: bool = False

    def to_dict(self):
        d = {"alignment_version": ALIGNMENT_VERSION, "aligner": ALIGNER_MODEL, **self.__dict__}
        if self.bidirectional_liaisons or self.detect_divergences:
            from .align_lattice import LATTICE_RULES_VERSION, rules_fingerprint
            d["lattice_rules_version"] = LATTICE_RULES_VERSION
            d["lattice_rules_fingerprint"] = rules_fingerprint()
        return d


def ctc_viterbi(log_probs, labels, blank=0):
    """Best CTC path. Returns per-frame extended-state indices (token k is state 2k+1).

    Plain numpy reference, also used when torchaudio's implementation is absent.
    """
    frames, count = log_probs.shape[0], len(labels)
    if count < 1:
        raise ValueError("no labels to align")
    states = 2 * count + 1
    extended = np.full(states, blank, dtype=np.int64)
    extended[1::2] = labels
    skip = np.zeros(states, dtype=bool)
    skip[3::2] = extended[3::2] != extended[1:-2:2]
    score = np.full(states, -np.inf)
    score[0] = log_probs[0, blank]
    score[1] = log_probs[0, extended[1]]
    back = np.zeros((frames, states), dtype=np.int8)
    for t in range(1, frames):
        one = np.concatenate(([-np.inf], score[:-1]))
        two = np.concatenate(([-np.inf, -np.inf], score[:-2]))
        two[~skip] = -np.inf
        options = np.stack((score, one, two))
        choice = options.argmax(0)
        score = options[choice, np.arange(states)] + log_probs[t, extended]
        back[t] = choice
    state = states - 1 if score[states - 1] >= score[states - 2] else states - 2
    if not np.isfinite(score[state]):
        raise ValueError("audio is too short for this phoneme sequence")
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    return path


def spans_from_states(states, count):
    spans = []
    for index in range(count):
        where = np.flatnonzero(states == 2 * index + 1)
        if not where.size:
            raise ValueError("forced alignment did not visit every phoneme")
        spans.append((int(where[0]), int(where[-1])))
    return spans


def token_spans(log_probs, labels, blank=0):
    """Inclusive ``(first, last)`` emission frames of every label on the best CTC path."""
    count = len(labels)
    repeats = sum(1 for a, b in zip(labels[:-1], labels[1:]) if a == b)
    if log_probs.shape[0] < count + repeats:
        raise ValueError("audio is too short for this phoneme sequence")
    try:
        import torch
        from torchaudio.functional import forced_align
    except ImportError:
        return spans_from_states(ctc_viterbi(log_probs, np.asarray(labels), blank), count)
    path, _ = forced_align(torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))[None],
                           torch.tensor([list(labels)], dtype=torch.long), blank=blank)
    spans, previous = [], blank
    for frame, label in enumerate(path[0].tolist()):
        if label != blank and (previous == blank or label != previous):
            spans.append([frame, frame])
        elif label != blank:
            spans[-1][1] = frame
        previous = label
    if len(spans) != count:
        raise ValueError("forced alignment did not visit every phoneme")
    return [(a, b) for a, b in spans]


def frame_energy_db(wave, hop, window=512):
    """RMS level per acoustic frame, window centred on the frame centre i*hop."""
    frames = len(wave) // hop
    padded = np.pad(np.asarray(wave, dtype=np.float64), (window // 2, window // 2))
    squares = np.concatenate(([0.0], np.cumsum(padded ** 2)))
    starts = np.arange(frames) * hop
    mean = (squares[starts + window] - squares[starts]) / window
    return 10 * np.log10(np.maximum(mean, 1e-12))


def silence_mask(level_db, settings):
    loud, floor = np.percentile(level_db, 95), np.percentile(level_db, 2)
    threshold = min(loud - settings.silence_ceiling_below_peak_db,
                    max(loud - settings.silence_below_peak_db, floor + settings.silence_above_floor_db))
    return level_db < threshold, float(threshold)


def pause_carrier(symbols, group):
    """Index of the token that receives a pause inside a run of non-phone tokens."""
    for wanted in (PAUSING, PUNCTUATION, (SP,)):
        for index in group:
            if symbols[index] in wanted:
                return index
    return group[0]


def _best_pause_span(silent_mask, min_pause_frames, level_db=None, breath_ceiling_db=None,
                     inhale_ceiling_db=None, max_bridge=2, max_quiet_bridge=8, max_inhale_bridge=48):
    """Find the best pause span ``(start, end_exclusive)`` inside a gap between two phones.

    Requires at least one INDIVIDUAL contiguous silent run of ``>= min_pause_frames``
    (so separate short dips like 2+2 or 3+3 can never sum into a fake pause), OR a
    genuine inhale-bridged pause (two silent dips bridged strictly below ``inhale_ceiling_db``
    with ``>= 4`` total silent frames and span ``>= max(12, min_pause_frames)``). Adjacent
    silent runs are merged across a brief blip (``<= max_bridge``), bounded quiet breath
    (``<= max_quiet_bridge`` below ``breath_ceiling_db``), or deep quiet inhale
    (``<= max_inhale_bridge`` strictly below ``inhale_ceiling_db``), never loud speech or
    continuous weak fricatives (which lack flanking silence dips).
    """
    n = len(silent_mask)
    if n == 0 or not silent_mask.any():
        return None
    runs = []
    i = 0
    while i < n:
        if silent_mask[i]:
            j = i + 1
            while j < n and silent_mask[j]:
                j += 1
            runs.append([i, j, j - i, j - i, False])  # [start, end, sil_total, max_single_run, used_inhale]
            i = j
        else:
            i += 1
    # Merge runs only across quiet non-speech frames (< breath_ceiling_db / < inhale_ceiling_db)
    merged = [runs[0]]
    for r in runs[1:]:
        prev = merged[-1]
        gap = r[0] - prev[1]
        gap_quiet = (True if (level_db is None or breath_ceiling_db is None)
                     else bool(np.all(level_db[prev[1]:r[0]] < breath_ceiling_db)))
        gap_inhale = (False if (level_db is None or inhale_ceiling_db is None)
                      else bool(np.all(level_db[prev[1]:r[0]] < inhale_ceiling_db)))
        can_std = (gap <= max_bridge and gap_quiet) or (
            level_db is not None and breath_ceiling_db is not None
            and gap <= max_quiet_bridge
            and prev[2] >= 3 and r[2] >= 3 and gap_quiet
        )
        can_inhale = (
            not can_std
            and gap <= max_inhale_bridge
            and (prev[2] >= 2 or r[2] >= 2)
            and gap_inhale
        )
        if can_std or can_inhale:
            prev[1] = r[1]
            prev[2] += r[2]
            prev[3] = max(prev[3], r[3])
            prev[4] = prev[4] or can_inhale
        else:
            merged.append(r)
    valid = [
        r for r in merged
        if r[3] >= min_pause_frames
        or (r[4] and r[2] >= 4 and (r[1] - r[0]) >= max(12, min_pause_frames))
    ]
    if not valid:
        return None
    best = max(valid, key=lambda r: (r[1] - r[0] if r[4] else r[2], r[2], r[1] - r[0]))
    return best[0], best[1]


def _edge_silent_length(silent_mask, min_pause_frames, from_end=False, level_db=None, breath_ceiling_db=None,
                        inhale_ceiling_db=None, max_bridge=2, max_quiet_bridge=8, max_inhale_bridge=45):
    """Leading (or trailing if ``from_end``) silence length for BOS/EOS.

    Walks from the clip boundary bridging brief quiet blips (``<= max_bridge``) or bounded
    quiet exhales (``<= max_quiet_bridge``) strictly below ``breath_ceiling_db``, and also
    captures a genuine ``>= min_pause_frames`` silent run separated from the clip boundary
    by at most ``max_quiet_bridge`` quiet frames (never swallowing loud bursts or long speech).
    When ``inhale_ceiling_db`` is provided, additionally extends across deeper quiet breaths
    (``< inhale_ceiling_db``, ``<= max_inhale_bridge``) stopping strictly at the last genuinely
    silent frame so trailing/leading consonants on the speech side are never consumed.
    """
    seq = silent_mask[::-1] if from_end else silent_mask
    lvl = level_db[::-1] if (level_db is not None and from_end) else level_db
    n = len(seq)
    if n == 0 or not seq.any():
        return 0
    base = 0
    # Start walking from frame 0 if frame 0 is silent, or if the FIRST valid silent run
    # (>= min_pause_frames, bridged across quiet dips) starts within max_quiet_bridge of edge.
    if not seq[0]:
        if lvl is not None and breath_ceiling_db is not None:
            first_sil = None
            for idx in range(min(n, max_quiet_bridge + 1)):
                if seq[idx]:
                    first_sil = idx
                    break
                if lvl[idx] >= breath_ceiling_db:
                    first_sil = None
                    break
            if first_sil is not None:
                end_pos = first_sil
                max_run = 0
                while end_pos < n:
                    run_start = end_pos
                    while end_pos < n and seq[end_pos]:
                        end_pos += 1
                    max_run = max(max_run, end_pos - run_start)
                    if end_pos >= n:
                        break
                    nxt = end_pos
                    while nxt < n and not seq[nxt]:
                        nxt += 1
                    if nxt >= n:
                        break
                    gap = nxt - end_pos
                    run_end = nxt
                    while run_end < n and seq[run_end]:
                        run_end += 1
                    gap_quiet = bool(np.all(lvl[end_pos:nxt] < breath_ceiling_db))
                    if (gap <= max_bridge and gap_quiet) or (gap <= max_quiet_bridge and (run_end - nxt) >= 3 and gap_quiet):
                        end_pos = nxt
                    else:
                        break
                base = end_pos if max_run >= min_pause_frames else 0
    else:
        pos = 0
        while pos < n:
            while pos < n and seq[pos]:
                pos += 1
            if pos >= n:
                break
            nxt = pos
            while nxt < n and not seq[nxt]:
                nxt += 1
            if nxt >= n:
                break
            gap = nxt - pos
            run_end = nxt
            while run_end < n and seq[run_end]:
                run_end += 1
            gap_quiet = (True if (lvl is None or breath_ceiling_db is None)
                         else bool(np.all(lvl[pos:nxt] < breath_ceiling_db)))
            if gap <= max_bridge and gap_quiet:
                pos = run_end
            elif (lvl is not None and breath_ceiling_db is not None
                  and gap <= max_quiet_bridge
                  and (run_end - nxt) >= 3
                  and gap_quiet):
                pos = run_end
            else:
                break
        base = pos

    if lvl is None or inhale_ceiling_db is None:
        return base
    # Strictly additive quiet-breath bridging up to the last genuinely silent frame
    if not seq[0]:
        first_sil = None
        for idx in range(min(n, max_quiet_bridge + 1)):
            if seq[idx]:
                first_sil = idx
                break
            if lvl[idx] >= inhale_ceiling_db:
                return base
        if first_sil is None:
            return base
    last_sil = -1
    sil_total = 0
    max_run = 0
    cur_sil = 0
    cur_nonsil = 0
    for idx in range(n):
        if seq[idx]:
            cur_sil += 1
            cur_nonsil = 0
            sil_total += 1
            if cur_sil > max_run:
                max_run = cur_sil
            last_sil = idx
        else:
            cur_sil = 0
            cur_nonsil += 1
            if cur_nonsil > max_inhale_bridge or lvl[idx] >= inhale_ceiling_db:
                break
    cand = last_sil + 1
    if cand > base and (max_run >= min_pause_frames or (sil_total >= max(5, min_pause_frames - 1) and cand >= max(12, min_pause_frames))):
        return cand
    return base


def _phone_onsets_and_keeps(spans, frames, hop, sample_rate, settings):
    """Shared onset & protected-center frame calculation used by both assemble() and QC."""
    count = len(spans)
    stride = ALIGNER_STRIDE / ALIGNER_RATE
    emission = np.array([first for first, _ in spans], dtype=np.float64) * stride
    seconds = np.arange(frames) * hop / sample_rate
    keep = np.clip(np.round((emission + ALIGNER_CENTER / ALIGNER_RATE) * sample_rate / hop).astype(np.int64), 0, frames - 1)
    for k in range(1, count):
        keep[k] = max(keep[k], keep[k - 1] + 1)
    if keep[-1] > frames - 1:
        raise ValueError("audio is too short for this phoneme sequence")
    starts = np.minimum(np.searchsorted(seconds, emission + settings.onset_offset_seconds, side="left"), keep)
    starts[0] = 0
    for k in range(1, count):
        starts[k] = max(starts[k], keep[k - 1] + 1)
    return starts, keep


def _first_phone_onset(spans, frames, hop, sample_rate, settings, first_keep):
    """True acoustic onset frame of the first phoneme (before ``starts[0] = 0`` clamping)."""
    stride = ALIGNER_STRIDE / ALIGNER_RATE
    first_em = float(spans[0][0]) * stride
    seconds = np.arange(frames) * hop / sample_rate
    return min(int(np.searchsorted(seconds, first_em + settings.onset_offset_seconds, side="left")), int(first_keep))


def assemble(symbols, spans, frames, silent, hop, sample_rate, settings, level_db=None):
    """Durations in acoustic frames for every token (sums to ``frames``).

    Acoustic frame i is centred on sample ``i * hop`` (the convention of the
    stored mel/pitch features and of the synthesis frames).
    """
    phones = [i for i, s in enumerate(symbols) if s in PHONE_SET or s == UNK]
    count = len(phones)
    if count != len(spans) or count < 1:
        raise ValueError("phoneme count differs from alignment")
    starts, keep = _phone_onsets_and_keeps(spans, frames, hop, sample_rate, settings)
    token = np.empty(frames, dtype=np.int64)
    bounds = np.append(starts, frames)
    for k in range(count):
        token[bounds[k]:bounds[k + 1]] = phones[k]
    breath_ceiling = float(np.percentile(level_db, 95)) - 18.0 if level_db is not None else None
    inhale_ceiling = float(np.percentile(level_db, 95)) - 22.0 if level_db is not None else None
    # Leading/trailing silence -> BOS / EOS (bridges quiet breaths, never swallows loud speech).
    lead = _edge_silent_length(
        silent[:keep[0]], settings.min_pause_frames, from_end=False,
        level_db=level_db[:keep[0]] if level_db is not None else None,
        breath_ceiling_db=breath_ceiling, inhale_ceiling_db=inhale_ceiling,
    )
    # v1.2d: Progressively extend leading BOS across contiguous quiet inhale (< p95 - 22 dB)
    # up to first phone's wav2vec2 onset (protecting stop closures and never cancelling the
    # whole extension on a single speech-onset frame right before first_onset).
    if level_db is not None and inhale_ceiling is not None:
        first_onset = _first_phone_onset(spans, frames, hop, sample_rate, settings, keep[0])
        bos_cap = max(lead, first_onset - (4 if symbols[phones[0]] in _STOP_PHONES else 0))
        if lead > 0 and bos_cap > lead:
            ext = lead
            while ext < bos_cap and (silent[ext] or level_db[ext] < inhale_ceiling):
                ext += 1
            lead = ext
        elif lead == 0 and bos_cap >= settings.min_pause_frames:
            ext = 0
            while ext < bos_cap and (silent[ext] or level_db[ext] < inhale_ceiling):
                ext += 1
            if ext >= settings.min_pause_frames and int(silent[:ext].sum()) >= 2:
                lead = ext
    if lead:
        token[:lead] = 0
    trail = _edge_silent_length(
        silent[keep[-1] + 1:], settings.min_pause_frames, from_end=True,
        level_db=level_db[keep[-1] + 1:] if level_db is not None else None,
        breath_ceiling_db=breath_ceiling, inhale_ceiling_db=inhale_ceiling,
    )
    if trail:
        token[frames - trail:] = len(symbols) - 1
    # Interior pauses: contiguous silent run >= min_pause (merging across bounded quiet inhales).
    # Explicit punctuation (, . ? ! ; : — …) allows a shorter micro-pause (min_punct_pause_frames)
    # EXCEPT when EITHER side (left or right) is a stop consonant (p/t/k/b/d/ɡ), whose closure
    # can last 4-6 frames (e.g. "huit, alors" or "la, table").
    for k in range(count - 1):
        left, right = phones[k], phones[k + 1]
        if right == left + 1:
            continue
        carrier = pause_carrier(symbols, range(left + 1, right))
        min_req = (settings.min_punct_pause_frames
                   if (symbols[carrier] in PAUSING
                       and symbols[left] not in _STOP_PHONES
                       and symbols[right] not in _STOP_PHONES)
                   else settings.min_pause_frames)
        region = silent[keep[k] + 1:keep[k + 1]]
        reg_lvl = level_db[keep[k] + 1:keep[k + 1]] if level_db is not None else None
        span = _best_pause_span(
            region, min_req, level_db=reg_lvl,
            breath_ceiling_db=breath_ceiling, inhale_ceiling_db=inhale_ceiling,
        )
        if span is None:
            continue
        p_start = keep[k] + 1 + span[0]
        p_end = keep[k] + 1 + span[1]
        # Extend interior pause rightward across contiguous quiet inhale (< p95 - 22 dB) up to
        # the next phone's wav2vec2 onset (protecting stop closures), and leftward across quiet
        # breath BEFORE p_start only when it bridges back to genuine silence (>= 2 silent frames),
        # stopping strictly at the left edge of that silence so trailing consonants are protected.
        if level_db is not None and inhale_ceiling is not None:
            target_end = int(starts[k + 1]) - (4 if symbols[right] in _STOP_PHONES else 0)
            target_end = min(target_end, int(keep[k + 1]))
            if target_end > p_end:
                ext = p_end
                while ext < target_end and (silent[ext] or level_db[ext] < inhale_ceiling):
                    ext += 1
                p_end = ext
            left_floor = int(keep[k]) + 1 + (3 if symbols[left] in _STOP_PHONES else 1)
            if p_start > left_floor:
                ext = p_start
                while ext > left_floor and (silent[ext - 1] or level_db[ext - 1] < inhale_ceiling):
                    ext -= 1
                while ext < p_start and not silent[ext]:
                    ext += 1
                if p_start - ext >= 4 and int(silent[ext:p_start].sum()) >= 2:
                    p_start = ext
        token[keep[k] + 1:p_start] = left
        token[p_start:p_end] = carrier
        token[p_end:keep[k + 1]] = right
    if np.any(np.diff(token) < 0):
        raise ValueError("alignment is not monotonic")
    durations = np.bincount(token, minlength=len(symbols)).astype(np.int64)
    if durations.sum() != frames or np.any(durations[phones] < 1):
        raise ValueError("durations do not cover the acoustic frames")
    return durations


def ctc_alignment_score(log_probs, labels, blank=0):
    """Best CTC Viterbi path log-likelihood score for ``labels``."""
    count = len(labels)
    if count < 1:
        raise ValueError("no labels to align")
    repeats = sum(1 for a, b in zip(labels[:-1], labels[1:]) if a == b)
    if log_probs.shape[0] < count + repeats:
        raise ValueError("audio is too short for this phoneme sequence")
    try:
        import torch
        from torchaudio.functional import forced_align
        _, scores = forced_align(
            torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))[None],
            torch.tensor([list(labels)], dtype=torch.long),
            blank=blank,
        )
        return float(scores.sum().item())
    except ImportError:
        states = ctc_viterbi(log_probs, np.asarray(labels), blank)
        ext = np.full(2 * count + 1, blank, dtype=np.int64)
        ext[1::2] = labels
        return float(log_probs[np.arange(len(states)), ext[states]].sum())


def prune_unpronounced_optional_liaisons(phonemized, norm_text, log_probs, recognizer, isolated_phones_fn,
                                         max_prob=0.05, min_delta=1.0):
    """Drop optional liaison consonants that lack acoustic evidence in ``log_probs``.

    Four-layer fail-closed safety guard guarantees zero lexical consonants and zero
    mandatory liaisons (e.g. ``phrase``, ``douze``, ``gaz``, ``les amis``) can ever drop:
      1. Phonotactic boundary: ``c in {z,t,n,ʁ,p}`` at end of a multi-phone word
         immediately before ``<sp>`` + vowel, with stress 0.
      2. Lexical & grammatical guard: exact 1-to-1 word count match, word not in
         ``_OBLIGATORY_LIAISON_WORDS``, word ends in a French silent liaison spelling.
      3. Isolated-G2P phone-stem verification (fail-closed): ``isolated_phones_fn(word)``
         must return a non-empty phone tuple NOT ending in ``c`` whose stem matches the
         candidate phone-word without ``c`` (preventing equal-length boundary shifts).
      4. Acoustic CTC proof: aligned posterior ``p_tok < max_prob`` AND dropping
         ``c`` improves best CTC Viterbi score by ``> min_delta`` nats.
    """
    symbols = list(phonemized.symbols)
    ids = list(phonemized.ids)
    stress = list(phonemized.stress)

    # Map each phone-word to its symbol index range (contiguous PHONE_SET / UNK runs).
    pwords = []
    start = None
    for idx, sym in enumerate(symbols):
        if sym in PHONE_SET or sym == UNK:
            if start is None:
                start = idx
        else:
            if start is not None:
                pwords.append((start, idx))  # [start, end)
                start = None
    if start is not None:
        pwords.append((start, len(symbols)))

    orth_words = _ORTH_WORD_RE.findall(norm_text or "")
    if len(orth_words) != len(pwords):
        return phonemized, []

    # Collect candidate symbol indices (from right to left so popping preserves earlier indices).
    candidates = []
    for w_idx, (w_start, w_end) in enumerate(pwords):
        if w_end - w_start < 2:
            continue
        last_idx = w_end - 1
        c = symbols[last_idx]
        if c not in _LIAISON_ORTH_ENDINGS:
            continue
        if stress[last_idx] != 0:
            continue
        if last_idx + 2 >= len(symbols) or symbols[last_idx + 1] != SP or symbols[last_idx + 2] not in VOWEL_SET:
            continue
        orth = orth_words[w_idx].lower()
        if orth in _OBLIGATORY_LIAISON_WORDS:
            continue
        if not orth.endswith(_LIAISON_ORTH_ENDINGS[c]):
            continue
        iso = isolated_phones_fn(orth)
        if not iso:
            continue  # Fail closed if isolated G2P errored or produced no phones
        if isinstance(iso, str):
            iso = (iso,)
        if iso[-1] == c:
            continue  # Lexical final consonant -> protected
        w_stem = tuple(symbols[w_start:last_idx])
        # Verify the phone-word stem matches isolated pronunciation (guards against misaligned word boundaries)
        stem_ok = (w_stem == tuple(iso))
        restore_nasal = None
        if not stem_ok and c == "n" and len(w_stem) == len(iso) and w_stem[:-1] == tuple(iso[:-1]) and iso[-1] in _NASAL_VOWELS:
            stem_ok = True  # Denasalization before n-liaison (e.g. bon -> b ɔ n vs b ɔ̃)
            restore_nasal = iso[-1]
        if not stem_ok:
            continue
        candidates.append((last_idx, orth, c, restore_nasal))

    if not candidates:
        return phonemized, []

    dropped = []
    for sym_idx, orth, c, restore_nasal in reversed(candidates):
        phone_positions = [i for i, s in enumerate(symbols) if s in PHONE_SET or s == UNK]
        labels = [recognizer.label(symbols[i]) for i in phone_positions]
        try:
            k = phone_positions.index(sym_idx)
            spans = token_spans(log_probs, labels, recognizer.blank)
            a, b = spans[k]
            p_tok = float(np.exp(log_probs[a:b + 1, labels[k]]).mean())
            if p_tok >= max_prob:
                continue
            base_score = ctc_alignment_score(log_probs, labels, recognizer.blank)
            alt_labels = labels[:k] + labels[k + 1:]
            if restore_nasal is not None and k >= 1:
                alt_labels[k - 1] = recognizer.label(restore_nasal)
            no_score = ctc_alignment_score(log_probs, alt_labels, recognizer.blank)
            delta = no_score - base_score
        except ValueError:
            continue
        if delta > min_delta:
            symbols.pop(sym_idx)
            ids.pop(sym_idx)
            stress.pop(sym_idx)
            if restore_nasal is not None and sym_idx >= 1:
                symbols[sym_idx - 1] = restore_nasal
                ids[sym_idx - 1] = SYMBOL_TO_ID[restore_nasal]
            dropped.append({"word": orth, "phone": c, "p_tok": round(p_tok, 4), "delta": round(delta, 2)})

    if not dropped:
        return phonemized, []
    dropped.reverse()
    updated = Phonemized(tuple(symbols), tuple(ids), tuple(stress), phonemized.unknown)
    return updated, dropped


def detect_numeric_audio_mismatch(raw_text, symbols, log_probs, recognizer, min_delta=5.0, min_mean_prob=0.50):
    """Detect known teacher-TTS vs French Micro-TN pronunciation mismatches (B7) using
    the already-computed CTC ``log_probs``:
      - ``XXh00`` / ``XX:00`` spoken as ``... heures zéro`` while Micro-TN emits ``... heures``
      - decimal ``X,Y`` / ``X.Y`` spoken as ``... point ...`` while Micro-TN emits ``... virgule ...``
    Requires BOTH a strong CTC gain (``> min_delta`` nats) AND positive acoustic posterior
    evidence (``mean_prob >= min_mean_prob``, ``min_prob >= 0.10``) on the substituted phones,
    and restricts ``œ ʁ`` to standalone word boundaries so words like ``cœur``/``fleur`` never match.
    """
    if not raw_text:
        return None
    norm_raw = unicodedata.normalize("NFKC", raw_text)
    check_h00 = bool(_H00_RE.search(norm_raw))
    check_dec = bool(_DEC_NUM_RE.search(norm_raw))
    if not (check_h00 or check_dec):
        return None
    phone_pos = [idx for idx, s in enumerate(symbols) if s in PHONE_SET or s == UNK]
    ph = [symbols[idx] for idx in phone_pos]
    base_labels = [recognizer.label(s) for s in ph]
    try:
        base_score = ctc_alignment_score(log_probs, base_labels, recognizer.blank)
    except ValueError:
        return None

    def _has_strong_evidence(alt_labels, insert_start, insert_len):
        if ctc_alignment_score(log_probs, alt_labels, recognizer.blank) - base_score <= min_delta:
            return False
        spans = token_spans(log_probs, alt_labels, recognizer.blank)
        probs = [float(np.exp(log_probs[a:b + 1, lbl]).mean())
                 for (a, b), lbl in zip(spans[insert_start:insert_start + insert_len],
                                        alt_labels[insert_start:insert_start + insert_len])]
        return bool(probs) and float(np.mean(probs)) >= min_mean_prob and min(probs) >= 0.10

    if check_h00:
        zero_lbls = [recognizer.label(x) for x in ("z", "e", "ʁ", "o")]
        for i in range(len(ph) - 1, 0, -1):
            if ph[i - 1] == "œ" and ph[i] == "ʁ":
                # Standalone word "heure(s)" only: non-phone (and non-<unk>) boundary on both sides
                s_start, s_end = phone_pos[i - 1], phone_pos[i]
                left_is_bound = (s_start == 0 or (symbols[s_start - 1] not in PHONE_SET and symbols[s_start - 1] != UNK))
                right_is_bound = (s_end + 1 >= len(symbols) or (symbols[s_end + 1] not in PHONE_SET and symbols[s_end + 1] != UNK))
                if not (left_is_bound and right_is_bound and s_end == s_start + 1):
                    continue
                alt = base_labels[:i + 1] + zero_lbls + base_labels[i + 1:]
                try:
                    if _has_strong_evidence(alt, i + 1, len(zero_lbls)):
                        return "h00_zero"
                except ValueError:
                    pass
    if check_dec:
        virg = ["v", "i", "ʁ", "ɡ", "y", "l"]
        point_lbls = [recognizer.label(x) for x in ("p", "w", "ɛ̃")]
        lv = len(virg)
        for i in range(len(ph) - lv, -1, -1):
            if ph[i:i + lv] == virg:
                s_start, s_end = phone_pos[i], phone_pos[i + lv - 1]
                left_is_bound = (s_start == 0 or (symbols[s_start - 1] not in PHONE_SET and symbols[s_start - 1] != UNK))
                right_is_bound = (s_end + 1 >= len(symbols) or (symbols[s_end + 1] not in PHONE_SET and symbols[s_end + 1] != UNK))
                if not (left_is_bound and right_is_bound and s_end - s_start + 1 == lv):
                    continue
                alt = base_labels[:i] + point_lbls + base_labels[i + lv:]
                try:
                    if _has_strong_evidence(alt, i, len(point_lbls)):
                        return "decimal_point"
                except ValueError:
                    pass
    return None


def quality(symbols, durations, spans, log_probs, labels, voiced, level_db, hop, sample_rate,
            wave=None, silent=None):
    """Label-free checks of one alignment against the recording itself."""
    durations = np.asarray(durations)
    ends = np.cumsum(durations)
    starts = ends - durations
    token_probability = np.array([float(np.exp(log_probs[a:b + 1, label]).mean()) for (a, b), label in zip(spans, labels)])
    phone_frames = np.array([d for s, d in zip(symbols, durations) if s in PHONE_SET or s == UNK])

    def voiced_share(wanted):
        total = hits = 0
        for symbol, start, end in zip(symbols, starts, ends):
            if wanted(symbol) and end - start >= 3:      # interior frames only
                total += end - start - 2
                hits += float(voiced[start + 1:end - 1].sum())
        return round(hits / total, 4) if total else None

    pause = np.zeros(len(voiced), dtype=bool)
    for symbol, start, end in zip(symbols, starts, ends):
        if symbol not in PHONE_SET and symbol != UNK:
            pause[start:end] = True
    speech_seconds = float((~pause).sum() * hop / sample_rate)
    tail_bunched = int(sum(int(d) <= 2 for d in phone_frames[-5:])) if len(phone_frames) >= 5 else 0
    max_sp_pause = int(max((int(d) for s, d in zip(symbols, durations) if s == SP), default=0))
    overlong_silent = 0
    if silent is not None:
        for symbol, start, end in zip(symbols, starts, ends):
            if (symbol in PHONE_SET or symbol == UNK) and (end - start) >= 42:
                if int(silent[start:end].sum()) >= 12:
                    overlong_silent += 1
    out = {
        "token_probability_mean": round(float(token_probability.mean()), 4),
        "weak_phone_fraction": round(float((token_probability < 0.1).mean()), 4),
        "max_phone_frames": int(phone_frames.max()),
        "one_frame_phone_fraction": round(float((phone_frames == 1).mean()), 4),
        "phones_per_second": round(len(phone_frames) / max(speech_seconds, 1e-6), 2),
        "pause_frames": int(pause.sum()),
        "leading_frames": int(durations[0]),
        "trailing_frames": int(durations[-1]),
        "max_sp_pause_frames": max_sp_pause,
        "vowel_voiced": voiced_share(lambda s: s in VOWEL_SET),
        "voiceless_voiced": voiced_share(lambda s: s in VOICELESS),
        "pause_voiced": round(float(voiced[pause].mean()), 4) if pause.any() else None,
        "pause_level_db": round(float(level_db[pause].mean()), 1) if pause.any() else None,
        "speech_level_db": round(float(np.percentile(level_db[~pause], 95)), 1) if (~pause).any() else None,
        "tail_bunched_phones": tail_bunched,
        "overlong_silent_phones": overlong_silent,
    }
    if wave is not None and len(wave):
        arr = np.asarray(wave, dtype=np.float64)
        n50 = min(len(arr), max(1, int(round(0.050 * sample_rate))))
        n20 = min(len(arr), max(1, int(round(0.020 * sample_rate))))
        n10 = min(len(arr), max(1, int(round(0.010 * sample_rate))))
        out["tail_rms_50ms"] = round(float(np.sqrt(np.mean(arr[-n50:] ** 2))), 5)
        out["tail_rms_20ms"] = round(float(np.sqrt(np.mean(arr[-n20:] ** 2))), 5)
        out["tail_rms_10ms"] = round(float(np.sqrt(np.mean(arr[-n10:] ** 2))), 5)
    return out


class PhoneRecognizer:
    """The pretrained annotation model. Loaded from the local HF cache only."""

    def __init__(self, device="cuda", name=ALIGNER_MODEL, local_files_only=True):
        import json
        from pathlib import Path
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        self.torch, self.device = torch, torch.device(device)
        self.model = Wav2Vec2ForCTC.from_pretrained(name, local_files_only=local_files_only).to(self.device).eval()
        if self.device.type in ("cuda", "mps"):
            self.model = self.model.half()
        vocabulary = Path(hf_hub_download(name, "vocab.json", local_files_only=local_files_only))
        self.vocabulary = json.loads(vocabulary.read_text(encoding="utf-8"))
        self.blank = int(self.model.config.pad_token_id)
        self.name = name
        self.revision = vocabulary.parent.name   # snapshot directory = commit hash
        missing = [p for p in sorted(PHONE_SET) if p not in self.vocabulary and p not in ALIGNER_LABEL_FALLBACK]
        if missing:
            raise ValueError(f"recogniser has no label for inventory phones {missing}")

    def label(self, symbol):
        symbol = symbol if symbol in self.vocabulary else ALIGNER_LABEL_FALLBACK[symbol]
        return int(self.vocabulary[symbol])

    def log_probs(self, wave, sample_rate):
        from scipy.signal import resample_poly
        torch = self.torch
        factor = math.gcd(sample_rate, ALIGNER_RATE)
        audio = resample_poly(np.asarray(wave, dtype=np.float64), ALIGNER_RATE // factor, sample_rate // factor)
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        with torch.inference_mode():
            values = torch.from_numpy(audio.astype(np.float32))[None].to(self.device, self.model.dtype)
            return self.model(values).logits[0].float().log_softmax(-1).cpu().numpy()


def max_pause_onset_gap(symbols, durations, phone_onsets):
    """Maximum positive gap (frames) from an interior non-zero pause end to the next phone onset."""
    phones_idx = [i for i, s in enumerate(symbols) if s in PHONE_SET or s == UNK]
    if not isinstance(phone_onsets, (list, tuple, np.ndarray)) or isinstance(phone_onsets, (str, bytes)):
        raise ValueError(f"invalid phone_onsets type: {type(phone_onsets).__name__}")
    if len(phones_idx) != len(phone_onsets):
        raise ValueError(f"phone_onsets length mismatch: expected {len(phones_idx)}, got {len(phone_onsets)}")
    onsets = []
    for val in phone_onsets:
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)) or int(val) < 0:
            raise ValueError(f"invalid phone onset value: {val!r}")
        onsets.append(int(val))
    dur_arr = np.asarray(durations, dtype=np.int64)
    dur_ends = np.cumsum(dur_arr)
    max_gap = 0
    for k in range(len(phones_idx) - 1):
        left_i, right_i = phones_idx[k], phones_idx[k + 1]
        if right_i == left_i + 1:
            continue
        if int(dur_arr[left_i + 1:right_i].sum()) > 0:
            gap = onsets[k + 1] - int(dur_ends[right_i - 1])
            if gap > max_gap:
                max_gap = gap
    return int(max_gap)


def _load_cached_log_probs(cache_dir, revision, cache_key, expected_wave_len):
    if not cache_dir or not cache_key:
        return None
    sub = cache_key[:2] if len(cache_key) >= 2 else "00"
    path = Path(cache_dir) / revision / sub / f"{cache_key}.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        if int(data["wave_len"]) != int(expected_wave_len):
            return None
        return data["log_probs"].astype(np.float32)


def _save_cached_log_probs(cache_dir, revision, cache_key, wave_len, log_probs):
    if not cache_dir or not cache_key:
        return
    sub = cache_key[:2] if len(cache_key) >= 2 else "00"
    path = Path(cache_dir) / revision / sub / f"{cache_key}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, log_probs=np.asarray(log_probs, dtype=np.float16), wave_len=np.int64(wave_len))
    tmp.replace(path)


def align_utterance(recognizer, phonemized, wave, voiced, config, settings,
                    norm_text=None, raw_text=None, isolated_ends_with=None, return_phonemized=False,
                    ctc_cache_dir=None, cache_key=None):
    """Return ``(durations, qc)`` (or ``(durations, qc, phonemized, dropped)``) for one recording."""
    frames = len(wave) // config.hop
    if len(wave) != frames * config.hop or len(voiced) != frames:
        raise ValueError("waveform length must be frames * hop")
    rev = getattr(recognizer, "revision", "unknown")
    log_probs = _load_cached_log_probs(ctc_cache_dir, rev, cache_key, len(wave))
    if log_probs is None:
        log_probs = recognizer.log_probs(wave, config.sample_rate)
        _save_cached_log_probs(ctc_cache_dir, rev, cache_key, len(wave), log_probs)

    # 1. Run numeric mismatch check FIRST on original symbols (e.g. "8h00 à" read as
    # "heures zéro" must be caught before any liaison lattice could absorb [z]).
    numeric_mismatch = None
    if settings.check_numeric_mismatch and raw_text:
        numeric_mismatch = detect_numeric_audio_mismatch(raw_text, phonemized.symbols, log_probs, recognizer)

    # 2. Optional pronunciation alignment: v1.1 bidirectional lattice OR legacy v1.0 pruner.
    dropped = []
    lattice_info = None
    if settings.bidirectional_liaisons and numeric_mismatch is None:
        if not (norm_text and norm_text.strip()):
            lattice_info = {"acoustic_edits": [], "reject_reasons": ["missing_norm_text"], "sites": [], "mapping_ok": False}
        else:
            from .align_lattice import resolve_pronunciation_lattice
            phonemized, lattice_info = resolve_pronunciation_lattice(
                phonemized, norm_text, log_probs, recognizer,
                isolated_phones_fn=isolated_ends_with,
            )
            dropped = lattice_info.get("acoustic_edits", [])
    elif settings.verify_optional_liaisons and norm_text and isolated_ends_with is not None:
        phonemized, dropped = prune_unpronounced_optional_liaisons(
            phonemized, norm_text, log_probs, recognizer, isolated_ends_with,
            max_prob=settings.liaison_max_prob, min_delta=settings.liaison_min_delta,
        )

    symbols = phonemized.symbols
    labels = [recognizer.label(s) for s in symbols if s in PHONE_SET or s == UNK]
    spans = token_spans(log_probs, labels, recognizer.blank)
    level = frame_energy_db(wave, config.hop, settings.energy_window)
    silent, threshold = silence_mask(level, settings)
    durations = assemble(symbols, spans, frames, silent, config.hop, config.sample_rate, settings, level_db=level)
    qc = quality(symbols, durations, spans, log_probs, labels, np.asarray(voiced) > 0.5, level, config.hop,
                 config.sample_rate, wave=wave, silent=silent)
    qc["silence_threshold_db"] = round(threshold, 1)

    # Flag pause-to-onset gap and leading-BOS onset gap using the exact same onset calculation as assemble().
    phones_idx = [i for i, s in enumerate(symbols) if s in PHONE_SET or s == UNK]
    if len(phones_idx) == len(spans):
        starts_f, keep_f = _phone_onsets_and_keeps(spans, frames, config.hop, config.sample_rate, settings)
        first_ons = _first_phone_onset(spans, frames, config.hop, config.sample_rate, settings, keep_f[0])
        qc["max_pause_onset_gap_frames"] = max_pause_onset_gap(symbols, durations, starts_f)
        qc["leading_onset_gap_frames"] = max(0, first_ons - int(durations[0]))
        qc["_phone_onsets"] = [int(x) for x in starts_f]
        qc["_first_phone_onset"] = int(first_ons)
        qc["_ctc_spans"] = [[int(a), int(b)] for a, b in spans]

    if lattice_info is not None:
        if lattice_info.get("acoustic_edits"):
            qc["acoustic_edits"] = lattice_info["acoustic_edits"]
        if lattice_info.get("reject_reasons"):
            qc["lattice_reject_reasons"] = lattice_info["reject_reasons"]
        if lattice_info.get("sites"):
            qc["lattice_sites"] = lattice_info["sites"]
    elif dropped:
        qc["dropped_ghost_liaisons"] = dropped

    if settings.check_numeric_mismatch:
        qc["numeric_mismatch_checked"] = True
    if numeric_mismatch:
        qc["text_audio_mismatch"] = numeric_mismatch

    # 3. Generic 1-pass Forward-Backward unexplained-consonant / divergence QC gate.
    if settings.detect_divergences:
        from .align_lattice import detect_unexplained_divergences
        qc["divergences_checked"] = True
        div = detect_unexplained_divergences(
            symbols, log_probs, recognizer, spans=spans, durations=durations,
            hop=config.hop, sample_rate=config.sample_rate,
        )
        if div["reject_reasons"]:
            qc["divergence_reject_reasons"] = div["reject_reasons"]
        if div["insertions"]:
            qc["unexplained_insertions"] = div["insertions"][:10]
        if div["unsupported_phones"]:
            qc["unsupported_phones"] = div["unsupported_phones"][:10]
        if div["speech_in_pause"]:
            qc["speech_in_pause"] = div["speech_in_pause"][:10]
        if div["text_glitches"]:
            qc["text_glitches"] = div["text_glitches"][:10]
        if "cons_hit_frames" in div:
            qc["_ctc_cons_hit_frames"] = div["cons_hit_frames"]

    if return_phonemized:
        return durations.tolist(), qc, phonemized, dropped
    return durations.tolist(), qc
