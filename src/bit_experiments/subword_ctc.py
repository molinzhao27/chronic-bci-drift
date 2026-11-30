"""Stage-1 CTC tokenizers and Stage-2 auxiliary supervision.

The char and BPE paths use only raw sentence text (zero phoneme labels,
zero phonetic dictionaries, zero G2P), with NO discrete bottleneck at Stage 2 inference (the CTC head is a
training-time supervision branch only; continuous neural embeddings always flow directly to the LLM).

- `CharTokenizer`: vocab 28 (0=<blank>, 1=' ', 2..27=a..z) on `textmetrics.normalize(text)`.
- `CompactBPETokenizer`: deterministic self-contained BPE over normalized text (e.g., 129 or 257 tokens incl. <blank>),
  JSON-serializable with zero external binary dependencies.
- `AuxCTCHead` + `install_aux_ctc`: attaches a lightweight linear CTC branch to a Stage 2 BCI_* model so Stage 2
  optimizes `L_main + lambda_ctc * L_ctc` during training and incurs zero overhead during generation.
"""

from __future__ import annotations

import json
import types
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from bit_experiments.textmetrics import normalize, word_errors

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "encoder_upgrades.yaml"

BLANK_ID = 0
BASE_CHARS = [" "] + [chr(ord("a") + i) for i in range(26)]  # 27 symbols -> ids 1..27


def ctc_entry(name: str) -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())["subword_ctc"]
    if name not in cfg:
        raise KeyError(f"unknown subword_ctc preset {name!r} (have: {', '.join(cfg)})")
    return dict(cfg[name]) | {"name": name}


def clean_for_ctc(sentence: str) -> str:
    """Normalize identically to WER scoring and keep only [a-z ] with collapsed spaces."""
    norm = normalize(sentence)
    kept = "".join(ch if (ch == " " or ("a" <= ch <= "z")) else " " for ch in norm)
    return " ".join(kept.split())


class CharTokenizer:
    """28-symbol character tokenizer: 0=<blank>, 1=' ', 2..27=a..z."""

    kind = "char"

    def __init__(self):
        self.id_to_piece = ["<blank>", *BASE_CHARS]
        self.piece_to_id = {p: i for i, p in enumerate(self.id_to_piece)}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_piece)

    def encode(self, sentence: str) -> list[int]:
        text = clean_for_ctc(sentence)
        return [self.piece_to_id[ch] for ch in text if ch in self.piece_to_id]

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if 0 < i < len(self.id_to_piece):
                out.append(self.id_to_piece[i])
        return " ".join("".join(out).split())

    def to_dict(self) -> dict:
        return {"kind": self.kind, "vocab_size": self.vocab_size, "id_to_piece": self.id_to_piece}

    @classmethod
    def from_dict(cls, d: dict) -> CharTokenizer:
        if d.get("kind") != "char":
            raise ValueError(f"expected char tokenizer dict, got {d.get('kind')!r}")
        return cls()


class PhonemeTokenizer:
    """Arm A labels, including word-final SIL, in external BIT vocabulary order."""

    kind = "phoneme"
    vocab_path = ROOT / "external/bit/vocab.json"

    def __init__(self):
        self.id_to_piece = json.loads(self.vocab_path.read_text())
        self.vocab_size = len(self.id_to_piece)
        self._labels = {}

    def prepare(self, sentences):
        from bit_experiments.phoneme_frames import bit_phoneme_sequences

        missing = list(dict.fromkeys(s for s in sentences if s not in self._labels))
        if missing:
            labels = bit_phoneme_sequences(missing, self.vocab_path)
            self._labels.update(zip(missing, labels, strict=True))

    def encode(self, sentence):
        if sentence not in self._labels:
            self.prepare([sentence])
        return self._labels[sentence]

    def decode(self, ids):
        return " ".join(self.id_to_piece[i] for i in ids if i != BLANK_ID)

    def to_dict(self):
        return {"kind": self.kind, "vocab_size": self.vocab_size, "id_to_piece": self.id_to_piece}

    @classmethod
    def from_dict(cls, data):
        tok = cls()
        if data != tok.to_dict():
            raise ValueError("saved phoneme vocabulary differs from BIT")
        return tok


class CompactBPETokenizer:
    """Self-contained deterministic BPE over normalized sentences (0=<blank>, 1..27=base chars, 28..=merges).

    Merges never cross word boundaries (spaces stay standalone tokens) so word boundaries remain crisp under CTC.
    """

    kind = "bpe"

    def __init__(self, merges: list[tuple[str, str]]):
        self.merges = [tuple(m) for m in merges]
        self.id_to_piece = ["<blank>", *BASE_CHARS] + [a + b for a, b in self.merges]
        self.piece_to_id = {p: i for i, p in enumerate(self.id_to_piece)}
        self._merge_rank = {pair: idx for idx, pair in enumerate(self.merges)}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_piece)

    @classmethod
    def fit(cls, sentences: Iterable[str], vocab_size: int = 257) -> CompactBPETokenizer:
        base_n = 1 + len(BASE_CHARS)  # 28
        if vocab_size < base_n:
            raise ValueError(f"vocab_size {vocab_size} < base char vocab {base_n}")
        n_merges = vocab_size - base_n
        word_counts: Counter[tuple[str, ...]] = Counter()
        for s in sentences:
            for w in clean_for_ctc(s).split():
                word_counts[tuple(w)] += 1

        merges: list[tuple[str, str]] = []
        for _ in range(n_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, freq in word_counts.items():
                if len(word) < 2:
                    continue
                for a, b in zip(word, word[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            # deterministic tie-break: highest count, then lexicographically smallest pair
            best_pair, best_cnt = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_cnt < 2:
                break
            merges.append(best_pair)
            a_b = best_pair[0] + best_pair[1]
            new_counts: Counter[tuple[str, ...]] = Counter()
            for word, freq in word_counts.items():
                merged = []
                i = 0
                n = len(word)
                while i < n:
                    if i + 1 < n and word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                        merged.append(a_b)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                new_counts[tuple(merged)] += freq
            word_counts = new_counts
        return cls(merges)

    def _encode_word(self, word: str) -> list[int]:
        syms = list(word)
        while len(syms) >= 2:
            pairs = [(syms[i], syms[i + 1]) for i in range(len(syms) - 1)]
            best = min(pairs, key=lambda p: self._merge_rank.get(p, 10**9))
            if best not in self._merge_rank:
                break
            ab = best[0] + best[1]
            out = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == best[0] and syms[i + 1] == best[1]:
                    out.append(ab)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            syms = out
        return [self.piece_to_id[s] for s in syms]

    def encode(self, sentence: str) -> list[int]:
        words = clean_for_ctc(sentence).split()
        if not words:
            return []
        space_id = self.piece_to_id[" "]
        ids: list[int] = []
        for idx, w in enumerate(words):
            if idx > 0:
                ids.append(space_id)
            ids.extend(self._encode_word(w))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if 0 < i < len(self.id_to_piece):
                out.append(self.id_to_piece[i])
        return " ".join("".join(out).split())

    def to_dict(self) -> dict:
        return {"kind": self.kind, "vocab_size": self.vocab_size, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, d: dict) -> CompactBPETokenizer:
        if d.get("kind") != "bpe":
            raise ValueError(f"expected bpe tokenizer dict, got {d.get('kind')!r}")
        return cls([tuple(m) for m in d["merges"]])


def build_tokenizer(kind: str, vocab_size: int = 28, train_sentences: Iterable[str] | None = None):
    if kind == "phoneme":
        return PhonemeTokenizer()
    if kind == "char":
        return CharTokenizer()
    if kind == "bpe":
        if train_sentences is None:
            raise ValueError("CompactBPETokenizer requires train_sentences to fit")
        return CompactBPETokenizer.fit(train_sentences, vocab_size=vocab_size)
    raise ValueError(f"unknown tokenizer kind {kind!r}")


def save_tokenizer(tok, path: Path) -> None:
    path.write_text(json.dumps(tok.to_dict(), indent=1))


def load_tokenizer(path: Path):
    d = json.loads(path.read_text())
    cls = {"char": CharTokenizer, "bpe": CompactBPETokenizer, "phoneme": PhonemeTokenizer}[d["kind"]]
    return cls.from_dict(d)


# ---------------------------------------------------------------- CTC decoding & metrics

def greedy_ctc_decode(log_probs: torch.Tensor, lengths: torch.Tensor, tok) -> list[str]:
    """Greedy collapse (remove consecutive repeats and BLANK_ID=0) on (B, T, V) log-probs."""
    best = log_probs.argmax(dim=-1).detach().cpu().tolist()
    lens = lengths.detach().cpu().tolist()
    hyps = []
    for seq, length in zip(best, lens):
        collapsed = []
        prev = BLANK_ID
        for token in seq[: int(length)]:
            if token != BLANK_ID and token != prev:
                collapsed.append(token)
            prev = token
        hyps.append(tok.decode(collapsed))
    return hyps


def _edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def char_errors(ref: str, hyp: str) -> tuple[int, int]:
    r = list(clean_for_ctc(ref))
    h = list(clean_for_ctc(hyp))
    return _edit_distance(r, h), len(r)


def ctc_word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """Vocab-consistent word errors on `clean_for_ctc` ([a-z ] only, eliminating the apostrophe floor)."""
    r = clean_for_ctc(ref).split()
    h = clean_for_ctc(hyp).split()
    return _edit_distance(r, h), len(r)


def score_phonemes(refs, hyps, seen):
    """Pool token edits and reference lengths, including SIL, in each stratum."""
    pairs = [(r.split(), h.split()) for r, h in zip(refs, hyps, strict=True)]
    edits = np.array([_edit_distance(r, h) for r, h in pairs])
    lengths = np.array([len(r) for r, _ in pairs])
    result = {}
    for suffix, mask in (("", np.ones(len(refs), dtype=bool)), ("_seen", seen), ("_unseen", ~seen)):
        result["per" + suffix] = float(edits[mask].sum() / max(1, lengths[mask].sum())) if mask.any() else float("nan")
        result["n" + suffix] = int(mask.sum())
    return result


def score_ctc_predictions(refs: list[str], hyps: list[str], seen: np.ndarray | None = None) -> dict:
    """Corpus CER, raw WER, vocab-consistent `ctc_wer`, and exact match."""
    c_errs = np.array([char_errors(r, h) for r, h in zip(refs, hyps, strict=True)])
    w_errs = np.array([word_errors(r, h) for r, h in zip(refs, hyps, strict=True)])
    cw_errs = np.array([ctc_word_errors(r, h) for r, h in zip(refs, hyps, strict=True)])
    res = {
        "cer": float(c_errs[:, 0].sum() / max(1, c_errs[:, 1].sum())),
        "wer": float(w_errs[:, 0].sum() / max(1, w_errs[:, 1].sum())),
        "ctc_wer": float(cw_errs[:, 0].sum() / max(1, cw_errs[:, 1].sum())),
        "exact": float((w_errs[:, 0] == 0).mean()) if len(refs) else float("nan"),
        "ctc_exact": float((cw_errs[:, 0] == 0).mean()) if len(refs) else float("nan"),
        "n": len(refs),
    }
    if seen is not None:
        for name, m in (("seen", seen), ("unseen", ~seen)):
            if m.any():
                res[f"cer_{name}"] = float(c_errs[m, 0].sum() / max(1, c_errs[m, 1].sum()))
                res[f"wer_{name}"] = float(w_errs[m, 0].sum() / max(1, w_errs[m, 1].sum()))
            else:
                res[f"cer_{name}"] = float("nan")
                res[f"wer_{name}"] = float("nan")
            res[f"n_{name}"] = int(m.sum())
    return res


# ---------------------------------------------------------------- Stage 2 joint auxiliary CTC

class AuxCTCHead(nn.Module):
    """Training-only linear CTC branch on encoder hidden states (384 -> V); discarded at inference."""

    def __init__(self, hidden_size: int, vocab_size: int, lambda_ctc: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, vocab_size))
        self.vocab_size = int(vocab_size)
        self.lambda_ctc = float(lambda_ctc)
        self.loss_fn = nn.CTCLoss(blank=BLANK_ID, reduction="sum", zero_infinity=True)

    def forward(
        self,
        enc_hidden: torch.Tensor,
        spikes_mask: torch.Tensor,
        ctc_targets: torch.Tensor,
        ctc_lengths: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(self.proj(enc_hidden).float(), dim=-1)
        input_lengths = spikes_mask.sum(dim=1).to(torch.long)
        # Filter to valid rows (target_len > 0 and target_len <= input_len)
        valid = (ctc_lengths > 0) & (ctc_lengths <= input_lengths)
        if not bool(valid.any()):
            return enc_hidden.new_zeros(())
        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        lp = log_probs.index_select(0, idx).transpose(0, 1)  # (T, Bv, V)
        in_len = input_lengths.index_select(0, idx)
        tgt_len = ctc_lengths.index_select(0, idx)
        tgt_rows = [ctc_targets[int(i), : int(ctc_lengths[int(i)].item())] for i in idx]
        flat_targets = torch.cat(tgt_rows).to(torch.long)
        tok_sum = tgt_len.sum().clamp_min(1)
        return self.loss_fn(lp, flat_targets, in_len, tgt_len) / tok_sum


def install_aux_ctc(model: nn.Module, spec: str | dict, tokenizer) -> dict:
    """Attach a training-only auxiliary CTC branch to a Stage 2 BCI_* model.

    Expects `dataset["train"]` rows to carry `ctc_targets` (1D int64) and `ctc_lengths` (scalar int64) — attached via
    `attach_ctc_targets` — or computes them on the fly from `input_ids`/`targets` via the sentence lookup.
    Wait: since BIT's `SpikingDatasetForDecoding` only passes fixed keys, we compute CTC targets directly from the
    batch's decoded target tokens using the LLM tokenizer (passed in `install_aux_ctc`), so zero collator changes
    are needed!
    """
    raise NotImplementedError("use install_aux_ctc_with_llm_tokenizer")


def install_aux_ctc_with_llm_tokenizer(
    model: nn.Module,
    spec: str | dict,
    subword_tok,
    llm_tokenizer,
    init_head_path: Path | None = None,
) -> dict:
    """Attach a training-only auxiliary CTC branch to a Stage 2 BCI_* model without modifying BIT's collator.

    During `model.forward` in training mode, decodes each trial's supervised `targets` token ids with `llm_tokenizer`,
    encodes the resulting sentence with `subword_tok`, and adds `loss_scale * lambda_ctc * L_ctc` to `out.loss`
    (where `loss_scale = out.n_examples` matches Stage 2's batch-summed main loss).
    If `init_head_path` (`ctc_head.bin` from Stage 1) exists, loads its pretrained weights strictly into `head.proj`.
    Completely inactive in eval mode / `generate`.
    """
    cfg = ctc_entry(spec) if isinstance(spec, str) else dict(spec)
    hidden_size = int(model.neural_encoder.encoder.hidden_size)
    head = AuxCTCHead(hidden_size=hidden_size, vocab_size=subword_tok.vocab_size,
                      lambda_ctc=float(cfg.get("lambda_ctc", 0.3)))
    head_loaded = False
    if init_head_path is not None and Path(init_head_path).exists():
        st = torch.load(Path(init_head_path), map_location="cpu", weights_only=True)
        own = head.proj.state_dict()
        if set(st.keys()) != set(own.keys()) or any(st[k].shape != own[k].shape for k in own):
            raise RuntimeError(
                f"{init_head_path}: ctc_head state mismatch: got { {k: tuple(v.shape) for k, v in st.items()} }, "
                f"expected { {k: tuple(v.shape) for k, v in own.items()} }"
            )
        head.proj.load_state_dict(st, strict=True)
        head_loaded = True
    model.aux_ctc_head = head

    cache: dict[tuple[int, ...], list[int]] = {}
    last_enc: list[tuple[torch.Tensor, torch.Tensor] | None] = [None]

    orig_prep = model.prepare_neural_embeds

    def _wrapped_prep(self, spikes, spikes_mask, spikes_timestamp, dataset_name=None, day_idx=None):
        h, m = orig_prep(spikes, spikes_mask, spikes_timestamp, dataset_name, day_idx)
        last_enc[0] = (h, m) if self.training else None
        return h, m

    model.prepare_neural_embeds = types.MethodType(_wrapped_prep, model)

    orig_fwd = model.forward

    def _wrapped_fwd(self, input_ids, attention_mask, input_split, spikes, spikes_mask, spikes_timestamp,
                     spikes_lengths, targets=None, dataset_name=None, day_idx=None):
        last_enc[0] = None
        out = orig_fwd(input_ids, attention_mask, input_split, spikes, spikes_mask, spikes_timestamp,
                       spikes_lengths, targets, dataset_name, day_idx)
        if self.training and out.loss is not None and targets is not None and last_enc[0] is not None:
            h, m = last_enc[0]
            last_enc[0] = None
            seqs = []
            for row in targets.detach().cpu().tolist():
                toks = tuple(t for t in row if t != -100)
                if toks not in cache:
                    text = llm_tokenizer.decode(list(toks), skip_special_tokens=True)
                    cache[toks] = subword_tok.encode(text)
                seqs.append(cache[toks])
            max_l = max((len(s) for s in seqs), default=0)
            if max_l > 0:
                tgt = torch.zeros((len(seqs), max_l), dtype=torch.long, device=h.device)
                lens = torch.tensor([len(s) for s in seqs], dtype=torch.long, device=h.device)
                for i, s in enumerate(seqs):
                    if s:
                        tgt[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=h.device)
                ctc_loss = self.aux_ctc_head(h, m, tgt, lens)
                loss_scale = float(getattr(out, "n_examples", 1) or 1)
                out.loss = out.loss + loss_scale * self.aux_ctc_head.lambda_ctc * ctc_loss
        return out

    model.forward = types.MethodType(_wrapped_fwd, model)
    return {
        "preset": cfg.get("name", "custom"),
        "tokenizer": subword_tok.kind,
        "vocab_size": subword_tok.vocab_size,
        "lambda_ctc": head.lambda_ctc,
        "head_loaded_from_init": head_loaded,
    }
