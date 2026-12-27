"""Split-locked neural cache access, chronological manifests, and Whisper training batches."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from contextlib import closing, contextmanager, nullcontext
from datetime import date
from functools import lru_cache, partial
from itertools import islice
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast, __version__ as transformers_version

from .fettuccine_whisper import FettuccineWhisper
from .textmetrics import cer, wer

PAPER_DATES = ("2024.05.10", "2024.06.14", "2024.07.19", "2024.07.21", "2024.07.28")


@lru_cache(maxsize=1)
def phoneme_ctc_encoder():
    """Reuse one G2P engine with per-word caching for cropped and spliced targets."""
    from g2p_en import G2p
    from .subword_ctc import PhonemeTokenizer

    vocab = {symbol: i for i, symbol in enumerate(PhonemeTokenizer().id_to_piece)}
    sil_id = vocab["SIL"]
    g2p = G2p()
    cmu = getattr(g2p, "cmu", None)

    if isinstance(cmu, dict):
        @lru_cache(maxsize=65536)
        def encode_word(word: str) -> tuple[int, ...]:
            prons = cmu.get(word)
            if prons:
                cleaned = [re.sub(r"[0-9]", "", p) for p in prons[0]]
                if cleaned and all(p in vocab for p in cleaned):
                    return tuple(vocab[p] for p in cleaned)
            phones = [re.sub(r"[0-9]", "", p) for p in g2p(word) if re.match(r"[A-Z]+", p)]
            return tuple(vocab[p] for p in phones if p in vocab)

        @lru_cache(maxsize=16384)
        def encode(text: str) -> list[int]:
            out: list[int] = []
            for word in re.findall(r"[a-z0-9']+", text.lower()):
                ids = encode_word(word)
                if not ids:
                    continue
                if out:
                    out.append(sil_id)
                out.extend(ids)
            out.append(sil_id)
            return out

        return encode

    @lru_cache(maxsize=16384)
    def encode(text):
        phones = ["SIL" if p == " " else re.sub(r"[0-9]", "", p)
                  for p in g2p(text) if p == " " or re.match(r"[A-Z]+", p)]
        return [vocab[p] for p in (*phones, "SIL")]

    return encode


def split_arguments(parser, *, select_days=False):
    lock = parser.add_mutually_exclusive_group()
    lock.add_argument("--val-only", dest="allow_test", action="store_false")
    lock.add_argument("--allow-test", action="store_true")
    parser.set_defaults(allow_test=False)
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="Select a scoring split. Checkpoint selection always uses historical val.")
    if select_days:
        days = parser.add_mutually_exclusive_group()
        days.add_argument("--pretrain-max-day", type=int, help="Inclusive last historical day")
        days.add_argument("--heldout-dates", help="Comma-separated future YYYY.MM.DD dates")
        days.add_argument("--all-days", action="store_true",
                          help="Train on /train and validate on /val across every recorded day")


def day_options(model, days):
    return {"day_ids": list(days)} if getattr(model, "day_input", None) is not None else {}


class CacheSplit:
    """Metadata and spike access never load transcripts. Only reference() reads one label."""

    def __init__(self, cache, split, *, allow_test=False):
        if split not in ("train", "val", "test") or (split == "test" and not allow_test):
            raise ValueError("Test scoring requires explicit --allow-test")
        self.dataset = str(cache.attrs.get("dataset"))
        if self.dataset not in ("brandman_2024_text", "willett_2023_text"):
            raise ValueError(f"Expected a T15 or T12 text cache, got {self.dataset}")
        self.group = cache[split]
        self.in_channels = int(self.group["spikes"].shape[1])
        self.days = self.group["day_idx"][:]
        self.blocks = self.group["block"][:]
        # The v1 train cache retains native zero-padded trial-group order within blocks.
        # Prefer explicit physical IDs whenever a cache supplies them.
        self.trials = next((self.group[key][:] for key in ("trial_num", "trial") if key in self.group),
                           np.arange(len(self.days)))
        self.offsets = self.group["offsets"][:]
        self.dates = {}
        raw_dates = self.group["day"].asstr()[:]
        for day_idx, raw in set(zip(self.days.tolist(), raw_dates, strict=True)):
            day = date(*map(int, json.loads(raw))).isoformat().replace("-", ".")
            if self.dates.setdefault(day_idx, day) != day:
                raise ValueError(f"Conflicting cache dates for day {day_idx}")
        if len(self.offsets) != len(self.days) + 1 or np.any(np.diff(self.offsets) <= 0):
            raise ValueError("Invalid neural frame offsets")
        self._spikes = None

    def preload(self):
        if self._spikes is None:
            self._spikes = self.group["spikes"][:]
        return self

    def spikes(self, i):
        lo, hi = self.offsets[i:i + 2]
        src = self._spikes if self._spikes is not None else self.group["spikes"]
        return torch.from_numpy(src[lo:hi])

    def reference(self, i):
        return self.group["sentence"].asstr()[i]

    def indices(self, days):
        return np.flatnonzero(np.isin(self.days, days)).tolist()

    def signature(self):
        h = hashlib.sha256()
        for array in (self.days, self.blocks, self.offsets):
            h.update(array.astype("<i8").tobytes())
        return h.hexdigest()


def verified_t15_val_trials(val, wave):
    """Use explicit native IDs or bind Wave-4 IDs to the complete official validation index."""
    if val.dataset != "brandman_2024_text" or val.group.name != "/val":
        raise ValueError("Expected T15 validation trials")
    # Native exports store physical IDs on the H5 rows themselves. Never
    # consult CacheSplit.trials, which also synthesizes indices for v1 caches.
    if "trial_num" in val.group:
        native = val.group["trial_num"][:]
        if (native.shape != val.days.shape or not np.issubdtype(native.dtype, np.integer)
                or np.any(native < 0) or len(set(zip(val.days, val.blocks, native, strict=True))) != len(native)):
            raise ValueError("Invalid or duplicate native physical trial numbers")
        if len(native) != 713:
            return native
    root = Path(__file__).resolve().parents[2]
    try:
        if isinstance(wave, (str, Path)):
            wave = json.loads(Path(wave).read_text())
        cohort = wave["cohort"]
        rows = wave["ledger"]["trials"]
        signature = val.signature()  # SHA-256 over days, blocks and every frame offset.
        recorded = json.loads((root / "configs/paper1_recorded_val_order.json").read_text())[signature]
        if (wave.get("val_only") is not True or cohort["participant"] != "T15" or cohort["split"] != "val"
                or signature != cohort["val_index_sha256"] or val.in_channels != 512
                or not len(rows) == len(val.days) == len(recorded) == 713):
            raise ValueError("Wave-4 validation cohort differs from the official T15 cache")
        physical = []
        seen = set()
        for i, row in enumerate(rows):
            day, block, trial = row["day"], row["block"], row["physical_trial"]
            key = day, block, trial
            if (any(type(v) is not int for v in (*key, row["id"], row["bins"])) or trial < 0
                    or row["id"] != i or day != val.days[i] or block != val.blocks[i]
                    or row["bins"] != val.offsets[i + 1] - val.offsets[i]
                    or recorded[str(i)] != [block, trial] or key in seen):
                raise ValueError(f"Invalid Wave-4 physical trial identity at validation index {i}")
            physical.append(trial)
            seen.add(key)
        for name in ("trial_num", "trial"):
            if name in val.group and not np.array_equal(val.group[name][:], physical):
                raise ValueError("Native physical trial numbers disagree with Wave-4")
        return np.asarray(physical, dtype=np.int64)
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError("Missing verified Wave-4 physical trial metadata") from exc


def _feature_hash(frames):
    """Canonical little-endian float32 in native T15 channel order, before augmentation."""
    data = np.array(frames, dtype="<f4", order="C", copy=True)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite feature in leakage audit")
    data[data == 0] = 0  # canonicalize negative zero
    digest = hashlib.sha256(np.asarray(data.shape, dtype="<i8").tobytes())
    digest.update(memoryview(data).cast("B"))
    return digest.digest()


def _trial_hashes(group, channels):
    spikes, offsets = group["spikes"], group["offsets"][:]
    if (spikes.ndim != 2 or spikes.shape[1] != channels or offsets.ndim != 1
            or offsets.dtype.kind not in "iu" or len(offsets) != len(group["day_idx"]) + 1
            or offsets[0] != 0 or offsets[-1] != len(spikes) or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError(f"Incomplete trial coverage in {group.name}")
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        yield _feature_hash(spikes[lo:hi])


class WairagkarTrials:
    """Read native converter trial groups, or a packed /train cache retaining source IDs."""

    def __init__(self, files, channels):
        self.rows = []
        self.ids = []
        self.dates = []
        self.blocks = []
        self.lengths = []
        for file in files:
            if "train" in file:
                split = CacheSplit(file, "train")
                group = split.group
                if split.dataset != "brandman_2024_text" or split.in_channels != channels:
                    raise ValueError("Extra training needs matching T15 features")
                if split.offsets[0] != 0 or split.offsets[-1] != len(group["spikes"]):
                    raise ValueError("Incomplete Wairagkar feature offsets")
                sessions = group["w_session"].asstr()[:]
                indices = group["w_index"][:]
                for i, (session, index, day, block, length) in enumerate(zip(
                        sessions, indices, split.days, split.blocks, np.diff(split.offsets), strict=True)):
                    self.rows.append((split, i))
                    self.ids.append(self.source_id(session, index))
                    self.dates.append(split.dates[day])
                    self.blocks.append(block)
                    self.lengths.append(length)
            else:
                if file.attrs.get("source") not in ("wairagkar2025", b"wairagkar2025"):
                    raise ValueError("Expected a Wairagkar converter export")
                for key, group in file.items():
                    dataset = group["input_features"]
                    source = self.source_id(group.attrs["session"], group.attrs["w_index"])
                    _, index = source
                    if (dataset.ndim != 2 or dataset.shape[1] != channels or not len(dataset)
                            or key != f"trial_{index:04d}" or group.attrs["n_time_steps"] != len(dataset)):
                        raise ValueError("Invalid Wairagkar trial geometry or source ID")
                    self.rows.append((group, None))
                    self.ids.append(source)
                    self.dates.append(None)
                    self.blocks.append(-1)
                    self.lengths.append(len(dataset))
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate Wairagkar source trial IDs")

    @staticmethod
    def source_id(session, trial):
        # Native HDF5 attributes can be fixed-length bytes or variable-length UTF-8.
        if isinstance(session, bytes):
            session = session.decode("ascii")
        match = re.fullmatch(r"t15_day([0-9]+)", str(session).strip(), flags=re.IGNORECASE)
        if not match or isinstance(trial, (bool, np.bool_)) or not isinstance(trial, (int, np.integer)) or trial < 0:
            raise ValueError("Invalid Wairagkar source trial identity")
        return f"t15_day{int(match[1]):03d}", int(trial)

    def spikes(self, i):
        group, index = self.rows[i]
        features = torch.from_numpy(group["input_features"][:]) if index is None else group.spikes(index)
        return features.float()

    def reference(self, i):
        group, index = self.rows[i]
        if index is not None:
            return group.reference(index)
        label = group.attrs["sentence_label"]
        return label.decode("utf-8") if isinstance(label, bytes) else str(label)


class ExtraTrainSplit:
    """Append disjoint train rows while preserving official alignment/validation indices."""

    def __init__(self, official, train, extra_files, *, latest_date=None):
        if train.dataset != "brandman_2024_text" or train.group.name != "/train":
            raise ValueError("Extra training needs an official T15 train cache")
        extra = WairagkarTrials(extra_files, train.in_channels)
        self.base, self.extra = train, extra
        self.group, self.dataset, self.in_channels = train.group, train.dataset, train.in_channels
        # Source IDs catch re-zscored / truncated copies whose feature digests differ.
        table = Path(__file__).resolve().parents[2] / "results/mechinterp/phase0/wairagkar_overlap_trials.csv"
        known, session_dates = set(), {}
        with table.open(newline="") as stream:
            for row in csv.DictReader(stream):
                session = row["w_session"]
                known.add((session, int(row["w_index"])))
                day = row["b2t_session"].removeprefix("t15.")
                if session_dates.setdefault(session, day) != day:
                    raise ValueError("Inconsistent recording dates in Wairagkar overlap table")
        if len(known) != 5617:
            raise ValueError("Incomplete Wairagkar overlap table")
        # Hash feature tensors only. Held-out labels are never opened or decoded.
        heldout = set()
        counts = {}
        for name in ("val", "test"):
            hashes = list(_trial_hashes(official[name], self.in_channels))
            counts[name] = len(hashes)
            if not hashes:
                raise ValueError(f"Missing official {name} fingerprints")
            heldout.update(hashes)
        seen = set(_trial_hashes(train.group, self.in_channels))
        reserved = set(train.dates) | set(official["val/day_idx"][:]) | set(official["test/day_idx"][:])
        first_day = max(100, 1 + max(reserved))
        mapping = {s: first_day + j for j, s in enumerate(sorted({s for s, _ in extra.ids}))}
        accepted, days = [], []
        rejected = dict(heldout=0, known_overlap=0, duplicate=0, unverified_chronology=0)
        digest = hashlib.sha256()
        for i, source in enumerate(extra.ids):
            h = _feature_hash(extra.spikes(i).numpy())
            date = extra.dates[i] or session_dates.get(source[0])
            if source[0] in session_dates and session_dates[source[0]] != date:
                raise ValueError("Wairagkar date conflicts with official source session")
            if h in heldout:
                rejected["heldout"] += 1
            elif source in known:
                rejected["known_overlap"] += 1
            elif h in seen:
                rejected["duplicate"] += 1
            elif latest_date and (date is None or date > latest_date):
                rejected["unverified_chronology"] += 1
            else:
                seen.add(h)
                accepted.append(i)
                days.append(mapping[source[0]])
                digest.update(h)
                digest.update(json.dumps([source, days[-1], date, extra.reference(i)]).encode())
        self.rows = np.asarray(accepted, dtype=np.int64)
        self.days = np.concatenate((train.days, np.asarray(days, dtype=np.int64)))
        self.blocks = np.concatenate((train.blocks, np.asarray(extra.blocks, dtype=np.int64)[self.rows]))
        lengths = np.asarray(extra.lengths, dtype=np.int64)[self.rows]
        self.offsets = np.r_[train.offsets, train.offsets[-1] + lengths.cumsum()]
        self.extra_days = sorted(set(days))
        self.audit = dict(official_trials=counts, known_overlap_ids=len(known), candidates=len(extra.ids),
                          admitted=len(accepted), excluded=rejected, day_ids=self.extra_days,
                          admitted_sha256=digest.hexdigest())

    def spikes(self, i):
        return self.base.spikes(i) if i < len(self.base.days) else self.extra.spikes(self.rows[i - len(self.base.days)])

    def reference(self, i):
        if i < len(self.base.days):
            return self.base.reference(i)
        return self.extra.reference(self.rows[i - len(self.base.days)])


def manifest(train, val, pretrain_max_day=None, heldout_dates=None, *, all_days: bool = False):
    if (train.dataset, train.in_channels) != (val.dataset, val.in_channels):
        raise ValueError("Train/val dataset or channel count mismatch")
    dates = dict(train.dates)
    for i, day in val.dates.items():
        if all_days:
            dates.setdefault(i, day)
        if dates.get(i) != day:
            raise ValueError("Train/val session mapping mismatch")
    dates = dict(sorted(dates.items()))
    if list(dates.values()) != sorted(set(dates.values())):
        raise ValueError("Day indices must follow unique chronological dates")
    if all_days:
        if pretrain_max_day is not None or heldout_dates is not None:
            raise ValueError("--all-days cannot be combined with a chronological split")
        future = []
    elif pretrain_max_day is not None:
        if heldout_dates or pretrain_max_day not in dates:
            raise ValueError("Expected one valid chronological cutoff")
        future = [i for i in dates if i > pretrain_max_day]
    else:
        if train.dataset == "willett_2023_text" and heldout_dates is None:
            raise ValueError("T12 requires an explicit --pretrain-max-day or --heldout-dates")
        targets = tuple(heldout_dates if heldout_dates is not None else PAPER_DATES)
        if not targets or len(set(targets)) != len(targets) or set(targets) - set(dates.values()):
            raise ValueError(f"Held-out dates must be unique dates present in cache: {targets}")
        future = [i for i in dates if dates[i] in targets]
    past = list(dates) if all_days else [i for i in dates if future and i < min(future)]
    if all_days and (not train.indices(past) or not val.indices(past)):
        raise ValueError("All-days training requires non-empty training and validation splits")
    if not all_days and (not past or not future or not val.indices(past)):
        raise ValueError("Need historical training and validation trials and at least one future day")
    return dict(past=past, future=future, dates={str(i): d for i, d in dates.items()},
                train_index_sha256=train.signature(), val_index_sha256=val.signature())


def calibration_pool(train, evaluation, day):
    score = evaluation.indices([day])
    if not score:
        return [], []
    first = min(evaluation.blocks[score])
    earlier = [i for i in train.indices([day]) if train.blocks[i] < first]
    return sorted(earlier, key=lambda i: (train.blocks[i], train.trials[i], i)), score


def select_budget(pool, budget, seed, day, selection_mode="prefix"):
    if selection_mode not in ("prefix", "random"):
        raise ValueError("Unknown selection mode")
    if budget == "all":
        return list(pool)
    k = int(budget)
    if k < 0:
        raise ValueError("Negative trial budget")
    if k > len(pool):
        return None  # insufficient labeled sentences; never report an underfilled budget
    if selection_mode == "prefix":
        return list(pool[:k])
    order = np.random.default_rng([seed, day]).permutation(len(pool))[:k]
    return [pool[i] for i in sorted(order)]


def verify_manifest(train, val, split):
    if split["future"] == []:
        expected = manifest(train, val, all_days=True)
    else:
        expected = manifest(train, val, heldout_dates=[split["dates"][str(i)] for i in split["future"]])
    if expected != split:
        raise ValueError("Cache does not match checkpoint chronological manifest")


def verify_training_days(trained, expected):
    """Historical runs may name different future cohorts after the same training cutoff."""
    if trained.get("future") == [] or expected.get("future") == []:
        matches = trained == expected
    else:
        matches = all(trained.get(k) == expected[k] for k in ("past", "train_index_sha256", "val_index_sha256"))
    if not matches:
        raise ValueError("Teacher must be trained on the same verified historical days")


def cohort_days(split, name):
    if name == "checkpoint":
        return split["future"]
    paper, tail = list(range(34, 39)), list(range(39, 45))
    days = {"fettuccine5": paper, "tail2025": tail, "all_future": paper + tail}[name]
    dates = split["dates"]
    if (any(d <= max(split["past"]) or str(d) not in dates for d in days)
            or any(d in days and dates[str(d)] != date for d, date in zip(paper, PAPER_DATES))
            or any(d in days and not dates[str(d)].startswith("2025.") for d in tail)):
        raise ValueError(f"{name} requires the corresponding post-pretraining T15 sessions")
    return days


def channel_moments(train, ids):
    """Population moments, weighted by the number of actual 20 ms frames."""
    total = torch.zeros(train.in_channels, dtype=torch.float64)
    squared = torch.zeros_like(total)
    frames = 0
    for i in ids:
        x = train.spikes(i).double()
        total += x.sum(0)
        squared += x.square().sum(0)
        frames += len(x)
    if not frames:
        raise ValueError("No calibration frames")
    mean = total / frames
    return mean.float(), (squared / frames - mean.square()).clamp_min(0).sqrt().float()


def autocast(device):
    if device.type != "cuda":
        return nullcontext()
    # The capability query uses the current device, even on heterogeneous hosts.
    with torch.cuda.device(device) if device.index is not None else nullcontext():
        try:
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # Older PyTorch lacks the emulation switch.
            native = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    return torch.autocast("cuda", dtype=torch.bfloat16) if native else nullcontext()


@contextmanager
def prefetch_iter(producer_fn, maxsize=2):
    """Own an epoch's iterator until the consumer leaves the with block, including on break."""
    def batches():
        yield from producer_fn()

    if maxsize <= 0:
        with closing(batches()) as source:
            yield source
        return

    queue = Queue(maxsize=maxsize)
    stopped = Event()
    end = object()
    error = None

    def put(item):
        while not stopped.is_set():
            try:
                queue.put(item, timeout=0.05)
                return
            except Full:
                continue

    def produce():
        nonlocal error
        try:
            with closing(batches()) as source:
                for item in source:
                    put(item)
                    if stopped.is_set():
                        break
        except BaseException as exc:
            error = exc
        finally:
            put(end)

    def consume():
        nonlocal error
        while True:
            item = queue.get()
            if error is not None:
                exc, error = error, None
                raise exc
            if item is end:
                return
            yield item

    worker = Thread(target=produce, name="fettuccine-prefetch")
    try:
        worker.start()
        with closing(consume()) as stream:
            yield stream
    finally:
        stopped.set()
        if worker.ident is not None:
            worker.join()
        while not queue.empty():
            queue.get_nowait()
    # A clean break can coincide with a producer failure before the next get().
    if error is not None:
        raise error


def pin_for_training(tensor, device):
    """Only CUDA training benefits from page-locked host storage."""
    return tensor.pin_memory() if device.type == "cuda" else tensor


FINITE_CHECK_EVERY = 50


def clean_param_name(name: str) -> str:
    """Strip any torch.compile OptimizedModule '_orig_mod' segments from parameter keys."""
    if "_orig_mod" not in name:
        return name
    return ".".join(part for part in name.split(".") if part != "_orig_mod")


def compile_for_training(model, *, backend=None):
    """Compile neural U-Net adapter, Whisper encoder, and hook-free SDPA decoder while keeping clean state_dict keys."""
    dynamo_cfg = getattr(torch, "_dynamo", None)
    if dynamo_cfg is not None and hasattr(dynamo_cfg, "config"):
        dynamo_cfg.config.cache_size_limit = max(int(getattr(dynamo_cfg.config, "cache_size_limit", 8)), 64)
        if hasattr(dynamo_cfg.config, "recompile_limit"):
            dynamo_cfg.config.recompile_limit = max(int(getattr(dynamo_cfg.config, "recompile_limit", 8)), 64)
    raw = getattr(model, "_orig_mod", model)
    kw = dict(dynamic=True) if backend is None else dict(backend=backend, dynamic=True)
    if hasattr(raw, "compile_hot_modules"):
        raw.compile_hot_modules(**kw)
        return model
    # Offline FettuccineWhisper pads every batch to static T=1500; compile adapter & encoder with dynamic=False.
    enc_kw = dict(dynamic=False) if backend is None else dict(backend=backend, dynamic=False)
    if hasattr(raw, "adapter"):
        raw.__dict__["_compiled_adapter_fn"] = torch.compile(raw.adapter.forward, **enc_kw)
    raw.whisper.model.encoder.compile(**enc_kw)
    from .fettuccine_whisper import (
        _forward_fast_whisper_decoder,
        _forward_fast_whisper_encoder,
        can_use_fast_whisper_decoder,
        can_use_fast_whisper_encoder,
    )

    if can_use_fast_whisper_encoder(raw.whisper):
        raw.__dict__["_compiled_fast_encoder"] = torch.compile(
            partial(_forward_fast_whisper_encoder, raw.whisper.model.encoder), **enc_kw
        )
    if can_use_fast_whisper_decoder(raw.whisper):
        raw.__dict__["_compiled_fast_decoder"] = torch.compile(
            partial(_forward_fast_whisper_decoder, raw.whisper.model.decoder), **kw
        )
    return model


def iter_length_bucketed_batches(items, batch_size: int, mult: int, bucket_rng, key_fn):
    """Yield slices of batch_size; when mult > 0, sort mega-buckets of batch_size*mult by key_fn and shuffle batches."""
    if mult <= 0:
        batch = []
        for item in items:
            batch.append(item)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
        return
    mega_size = batch_size * mult
    it = iter(items)
    while True:
        mega = list(islice(it, mega_size))
        if not mega:
            return
        mega.sort(key=key_fn)
        batches = [mega[i : i + batch_size] for i in range(0, len(mega), batch_size)]
        if len(batches) > 1:
            has_tail = len(batches[-1]) < batch_size
            full = batches[:-1] if has_tail else batches
            if len(full) > 1:
                order = bucket_rng.permutation(len(full)).tolist()
                full = [full[idx] for idx in order]
            batches = [*full, batches[-1]] if has_tail else full
        yield from batches


def prepare_teacher_decoder_batches(targets, micro_batch: int, prompt, pad_id: int, max_positions: int, device):
    """Pre-collate and pin [decoder_ids, labels] pairs per micro-batch on CPU worker thread."""
    batches = []
    for lo in range(0, len(targets), micro_batch):
        ys = targets[lo : lo + micro_batch]
        width = len(prompt) + max(map(len, ys)) - 1
        if width > max_positions:
            raise ValueError("Transcription exceeds Whisper decoder context")
        ids, labels = [], []
        for y in ys:
            pad = width - (len(prompt) + len(y) - 1)
            ids.append(list(prompt) + list(y[:-1]) + [pad_id] * pad)
            labels.append([-100] * (len(prompt) - 1) + list(y) + [-100] * pad)
        batches.append(pin_for_training(torch.tensor([ids, labels], dtype=torch.long, device="cpu"), device))
    return batches


def prepare_teacher_ctc_batches(ctc_targets, micro_batch: int, device):
    """Pre-flatten and pin auxiliary CTC target tensors per micro-batch on CPU worker thread."""
    if ctc_targets is None:
        return None
    batches = []
    for lo in range(0, len(ctc_targets), micro_batch):
        ys = ctc_targets[lo : lo + micro_batch]
        flat = pin_for_training(
            torch.tensor([v for y in ys for v in y], dtype=torch.long, device="cpu"), device
        )
        batches.append((flat, [len(y) for y in ys]))
    return batches


def train_batch(model, optimizer, trials, targets, prompt, micro_batch, device, *, day_ids=None, ctc_targets=None,
                decoder_batches=None, ctc_batches=None, async_metrics: bool = False):
    """One effective batch; weight unequal microbatches by their actual target-token counts."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    raw_model = getattr(model, "_orig_mod", model)
    has_dict = hasattr(raw_model, "__dict__")
    total = sum(map(len, targets))
    losses = []
    metric_rows = []
    for lo in range(0, len(trials), micro_batch):
        ys = targets[lo:lo + micro_batch]
        xs = [x.to(device, non_blocking=True) for x in trials[lo:lo + micro_batch]]
        mb_idx = lo // micro_batch
        staged = None if decoder_batches is None else decoder_batches[mb_idx]
        staged_ctc = None if ctc_batches is None else ctc_batches[mb_idx]
        fraction = sum(map(len, ys)) / total
        if has_dict:
            raw_model.__dict__.pop("_last_loss_parts", None)
        with autocast(device):
            if day_ids is None and ctc_targets is None and staged is None and staged_ctc is None:
                loss = model.loss(xs, ys, prompt) * fraction
                loss_d = loss.detach()
                ce_part, ctc_part = loss_d, loss_d.new_zeros(())
            else:
                extra_kw = {}
                if staged is not None:
                    extra_kw["staged_decoder"] = staged
                if staged_ctc is not None:
                    extra_kw["staged_ctc"] = staged_ctc
                loss = model.loss(xs, ys, prompt, ce_fraction=fraction, ctc_fraction=len(ys) / len(trials),
                                  ctc_targets=None if ctc_targets is None else ctc_targets[lo:lo + len(ys)],
                                  day_ids=None if day_ids is None else day_ids[lo:lo + len(ys)],
                                  **extra_kw)
                loss_d = loss.detach()
                parts = raw_model.__dict__.get("_last_loss_parts") if has_dict else None
                if parts is not None:
                    ce_part, ctc_part = parts[0].to(dtype=loss_d.dtype), parts[1].to(dtype=loss_d.dtype)
                else:
                    ce_part, ctc_part = loss_d, loss_d.new_zeros(())
        loss.backward()
        losses.append(loss_d)
        if async_metrics:
            metric_rows.append(torch.stack((loss_d, ce_part, ctc_part)))
    grad_norm = torch.nn.utils.clip_grad_norm_(
        (p for p in model.parameters() if p.requires_grad), 5., error_if_nonfinite=not async_metrics
    )
    if async_metrics:
        optimizer.step()
        return torch.stack(metric_rows), grad_norm.detach()
    mean = 0.
    for value in torch.stack(losses).tolist():
        mean += value
    optimizer.step()
    return mean


def check_async_losses_finite(raw_outputs) -> None:
    """Verify finiteness of a window of async (loss_vec, grad_norm) tuples in one combined host read."""
    tuples = [item for item in raw_outputs if isinstance(item, tuple)]
    if not tuples:
        return
    combined = torch.cat([
        torch.stack([g.float() for _, g in tuples]),
        *(losses.reshape(-1).float() for losses, _ in tuples),
    ])
    if not bool(torch.isfinite(combined).all().item()):
        raise RuntimeError("The total norm of order 2.0 for gradients or step loss is non-finite")


def resolve_async_loss_parts(raw_outputs) -> tuple[list[float], list[float], list[float]]:
    """Transfer an epoch's async (loss, ce_loss, ctc_loss) & grad-norm tensors in one host sync."""
    if not raw_outputs:
        return [], [], []
    tensor_entries = [i for i, item in enumerate(raw_outputs) if isinstance(item, tuple)]
    if not tensor_entries:
        vals = [float(item) for item in raw_outputs]
        if not all(math.isfinite(v) for v in vals):
            raise RuntimeError("Non-finite step loss encountered")
        return vals, list(vals), [0.0] * len(vals)
    grad_norms = torch.stack([raw_outputs[i][1].float() for i in tensor_entries])
    if not bool(torch.isfinite(grad_norms).all().item()):
        raise RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite")
    step_tensors = [
        t if t.ndim == 2 and t.size(1) == 3
        else torch.stack((t.reshape(-1), t.reshape(-1), torch.zeros_like(t.reshape(-1))), dim=-1)
        for t in (raw_outputs[i][0] for i in tensor_entries)
    ]
    counts = [int(t.size(0)) for t in step_tensors]
    flat_vals = torch.cat([t.reshape(-1) for t in step_tensors]).cpu().tolist()
    if not all(math.isfinite(v) for v in flat_vals):
        raise RuntimeError("Non-finite microbatch loss encountered")
    res_total, res_ce, res_ctc = {}, {}, {}
    pos = 0
    for idx, count in zip(tensor_entries, counts, strict=True):
        tot = ce = ctc = 0.0
        for _ in range(count):
            tot += flat_vals[pos]
            ce += flat_vals[pos + 1]
            ctc += flat_vals[pos + 2]
            pos += 3
        res_total[idx], res_ce[idx], res_ctc[idx] = tot, ce, ctc
    totals = [res_total[i] if i in res_total else float(item) for i, item in enumerate(raw_outputs)]
    ces = [res_ce[i] if i in res_ce else float(item) for i, item in enumerate(raw_outputs)]
    ctcs = [res_ctc[i] if i in res_ctc else 0.0 for i, item in enumerate(raw_outputs)]
    return totals, ces, ctcs


def resolve_async_losses(raw_outputs) -> list[float]:
    """Transfer an epoch's async microbatch loss & grad-norm tensors in one host sync, preserving float sum order."""
    return resolve_async_loss_parts(raw_outputs)[0]


def tokenize(texts, tokenizer):
    return [tokens + [tokenizer.eos_token_id] for tokens in tokenizer(texts, add_special_tokens=False).input_ids]


def predictions(model, tokenizer, split, indices, micro_batch, device, max_tokens):
    if not indices:
        return []
    offsets = getattr(split, "offsets", None)
    if offsets is not None and len(indices) > 1:
        order = sorted(range(len(indices)), key=lambda pos: int(offsets[indices[pos] + 1] - offsets[indices[pos]]))
    else:
        order = list(range(len(indices)))
    rows = [None] * len(indices)
    for start in range(0, len(order), micro_batch):
        pos_batch = order[start : start + micro_batch]
        batch = [indices[p] for p in pos_batch]
        options = dict(day_ids=split.days[batch].tolist()) if getattr(model, "day_input", None) is not None else {}
        with autocast(device):
            decoded = model.greedy([split.spikes(i).to(device) for i in batch], tokenizer.prefix_tokens, max_tokens,
                                   **options)
        for p, i, result in zip(pos_batch, batch, decoded, strict=True):
            rows[p] = dict(trial_id=i, ref=split.reference(i), hyp=tokenizer.decode(result.tokens),
                           day=int(split.days[i]))
    return rows


def metrics(rows):
    if not rows:
        raise ValueError("Empty scoring cohort")
    refs, hyps = [r["ref"] for r in rows], [r["hyp"] for r in rows]
    return dict(trials=len(rows), wer=wer(refs, hyps), cer=cer(refs, hyps))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_checkpoint(path):
    """Read and fingerprint one inode even if the pretrainer atomically replaces BEST."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True), digest.hexdigest()


def save_checkpoint(path, data):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def learned_parameters(model):
    raw = getattr(model, "_orig_mod", model)
    anchor = getattr(getattr(raw, "adapter", None), "project", None)
    anchor_w = getattr(anchor, "weight", None)
    cached = getattr(raw, "__dict__", {}).get("_learned_parameters_cache")
    if cached is not None and cached[0] is anchor_w:
        return dict(cached[1])
    out = {}
    for raw_name, p in raw.named_parameters():
        n = clean_param_name(raw_name)
        if n.startswith(("adapter.", "aux_ctc.", "day_input.")) or n.endswith((".a.weight", ".b.weight")):
            out[n] = p
    if hasattr(raw, "__dict__"):
        raw.__dict__["_learned_parameters_cache"] = (anchor_w, tuple(out.items()))
    return out


def learned_state(model):
    return {n: p.detach().cpu().clone() for n, p in learned_parameters(model).items()}


def restore(model, state):
    params = learned_parameters(model)
    clean_state = {clean_param_name(k): v for k, v in state.items()}
    if params.keys() != clean_state.keys():
        raise ValueError("Checkpoint adapter/LoRA keys do not match the backbone")
    for k, p in params.items():
        if p.shape != clean_state[k].shape:
            raise ValueError(
                f"Checkpoint tensor shape mismatch for {k!r}: expected {tuple(p.shape)}, got {tuple(clean_state[k].shape)}"
            )
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(clean_state[k])


class TeacherEMA:
    """Shadow only the learned parameters, including LoRA once it unfreezes."""

    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError("EMA decay must be strictly between zero and one")
        self.decay = decay
        self.params = learned_parameters(model)
        self.shadow = {k: p.detach().clone() for k, p in self.params.items()}

    @torch.no_grad()
    def update(self):
        for k, p in self.params.items():
            if p.requires_grad:
                self.shadow[k].lerp_(p, 1 - self.decay)

    @torch.no_grad()
    def load_state_dict(self, state):
        clean_state = {clean_param_name(k): v for k, v in state.items()}
        if clean_state.keys() != self.shadow.keys():
            raise ValueError("EMA checkpoint keys differ from teacher")
        for k, value in clean_state.items():
            if self.shadow[k].shape != value.shape:
                raise ValueError(
                    f"EMA tensor shape mismatch for {k!r}: expected {tuple(self.shadow[k].shape)}, got {tuple(value.shape)}"
                )
        for k, value in clean_state.items():
            self.shadow[k].copy_(value)

    @contextmanager
    def evaluating(self):
        with torch.no_grad():
            raw = {k: p.detach().clone() for k, p in self.params.items()}
            try:
                for k, p in self.params.items():
                    p.copy_(self.shadow[k])
                yield
            finally:
                for k, p in self.params.items():
                    p.copy_(raw[k])


def read_run_info(directory: Path):
    """Pre-channel-metadata runs used the 512-channel T15 model exclusively."""
    path = directory / "run.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    info.setdefault("dataset", "brandman_2024_text")
    info.setdefault("in_channels", 512)
    return info


def teacher_from_metadata(backbone, info):
    options = dict(info.get("architecture", {}))
    options.pop("ema_decay", None)
    if "adapter_widths" in options:
        options["widths"] = options.pop("adapter_widths")
    return FettuccineWhisper(backbone, in_channels=int(info.get("in_channels", 512)), **options)


def load_teacher(path, backbone_path, split, device, in_channels=512):
    """Load a verified offline BEST for distillation, including a different-size teacher."""
    path = Path(path)
    checkpoint, digest = load_checkpoint(path)
    trained = checkpoint.get("manifest") or {}
    verify_training_days(trained, split)
    run = read_run_info(path.parent) if (path.parent / "run.json").exists() else {}
    info = {**run, **{k: checkpoint[k] for k in ("in_channels", "architecture") if k in checkpoint}}
    if info.setdefault("in_channels", in_channels) != in_channels:
        raise ValueError("Teacher and student cache channel counts differ")
    own_backbone = path.parent / "backbone"
    source = own_backbone if own_backbone.is_dir() else backbone_path
    backbone = WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True)
    teacher = teacher_from_metadata(backbone, info)
    restore(teacher, checkpoint["model"])
    teacher.configure("zero_shot", "off")
    return teacher.to(device).eval().requires_grad_(False), digest


def load_tokenizer(source):
    """Read locally saved Whisper control tokens across Transformers 4 and 5."""
    options = {}
    config = Path(source) / "tokenizer_config.json"
    if transformers_version.startswith("4.") and config.is_file():
        extra = json.loads(config.read_text()).get("extra_special_tokens")
        if isinstance(extra, list):
            options.update(extra_special_tokens={}, additional_special_tokens=extra)
    return WhisperTokenizerFast.from_pretrained(source, local_files_only=True, **options)


def configure_whisper_tokenizer(tokenizer, backbone):
    """Ensure multilingual Whisper backbones use English no-timestamps prefix tokens."""
    cfg = getattr(backbone, "config", backbone)
    gen_cfg = getattr(backbone, "generation_config", None)
    if (getattr(cfg, "is_multilingual", False)
            or getattr(gen_cfg, "is_multilingual", False)
            or getattr(cfg, "eos_token_id", None) == 50257):
        tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
    return tokenizer


def load_model(directory: Path):
    info = read_run_info(directory)
    backbone = WhisperForConditionalGeneration.from_pretrained(directory / "backbone", local_files_only=True)
    tokenizer = load_tokenizer(directory / "backbone")
    configure_whisper_tokenizer(tokenizer, backbone)
    model = teacher_from_metadata(backbone, info)
    model.dataset = info["dataset"]
    return model, tokenizer
