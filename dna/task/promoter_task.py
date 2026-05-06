from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pybigtools
import pyfaidx
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.utils.data import Dataset

DNA_ALPHABET = "ACGT"
DNA_TO_INDEX = {b: i for i, b in enumerate(DNA_ALPHABET)}


@dataclass
class PromoterPaths:
    data_dir: str | Path
    genome_fasta: str = "Homo_sapiens.GRCh38.dna.primary_assembly.fa"
    tss_table: str = "FANTOM_CAT.lv3_robust.tss.sortedby_fantomcage.hg38.v4.tsv"
    plus_bw: str = "agg.plus.bw.bedgraph.bw"
    minus_bw: str = "agg.minus.bw.bedgraph.bw"

    def resolve(self) -> "PromoterPaths":
        base = Path(self.data_dir)
        return PromoterPaths(
            data_dir=base,
            genome_fasta=str(base / self.genome_fasta),
            tss_table=str(base / self.tss_table),
            plus_bw=str(base / self.plus_bw),
            minus_bw=str(base / self.minus_bw),
        )


def one_hot_encode_dna(seq: str) -> np.ndarray:
    seq = seq.upper()
    out = np.full((len(seq), 4), 0.25, dtype=np.float32)
    for i, ch in enumerate(seq):
        idx = DNA_TO_INDEX.get(ch)
        if idx is not None:
            out[i] = 0.0
            out[i, idx] = 1.0
    return out


def reverse_complement_one_hot(x: np.ndarray) -> np.ndarray:
    return x[::-1, ::-1].copy()


def reverse_strand_signal(x: np.ndarray) -> np.ndarray:
    return x[::-1, ::-1].copy()


class PromoterDataset(Dataset):
    """
    Exact data semantics of the uploaded DNA promoter task.

    Each item is a dict with:
      - sequence: (L, 4) one-hot target DNA
      - signal:   (L, 2) conditioning tracks [plus, minus] after strand normalization
      - signal_1c:(L, 1) first channel only;
      - metadata: chromosome / TSS / strand / window coordinates
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        seqlength: int = 1024,
        n_tsses: int = 100000,
        rand_offset: int = 0,
        return_torch: bool = True,
    ):
        self.paths = PromoterPaths(data_dir).resolve()
        self.split = split
        self.seqlength = int(seqlength)
        self.n_tsses = int(n_tsses)
        self.rand_offset = int(rand_offset)
        self.return_torch = return_torch

        self.tss_df = (
            pd.read_table(self.paths.tss_table, sep="\t").iloc[: self.n_tsses].copy()
        )
        self.tss_df = self._apply_split(self.tss_df, split)

        self.genome = pyfaidx.Fasta(
            self.paths.genome_fasta,
            as_raw=True,
            sequence_always_upper=True,
        )
        self.plus_bw = pybigtools.open(self.paths.plus_bw)
        self.minus_bw = pybigtools.open(self.paths.minus_bw)

    @staticmethod
    def _apply_split(df: pd.DataFrame, split: str) -> pd.DataFrame:
        if split == "train":
            return df.loc[~df["chr"].isin(["chr8", "chr9", "chr10"])].reset_index(
                drop=True
            )
        if split == "valid":
            return df.loc[df["chr"].isin(["chr10"])].reset_index(drop=True)
        if split == "test":
            return df.loc[df["chr"].isin(["chr8", "chr9"])].reset_index(drop=True)
        raise ValueError(f"Unknown split: {split}")

    def __len__(self) -> int:
        return len(self.tss_df)

    def _sample_window(self, row: pd.Series) -> Tuple[int, int, int]:
        pos = int(row["TSS"])
        strand = row["strand"]

        offset = 1 if strand == "-" else 0
        if self.rand_offset > 0:
            offset += np.random.randint(-self.rand_offset, self.rand_offset + 1)

        half = self.seqlength // 2
        start = pos - half + offset
        end = pos + half + offset
        return pos, start, end

    def _fetch_sequence(
        self, chrom: str, start: int, end: int, strand: str
    ) -> np.ndarray:
        chrom_len = len(self.genome[chrom])

        left_pad = max(0, -start)
        right_pad = max(0, end - chrom_len)
        qstart = max(0, start)
        qend = min(chrom_len, end)

        seq = self.genome[chrom][qstart:qend]
        x = one_hot_encode_dna(seq)

        if left_pad or right_pad:
            x = np.concatenate(
                [
                    np.full((left_pad, 4), 0.25, dtype=np.float32),
                    x,
                    np.full((right_pad, 4), 0.25, dtype=np.float32),
                ],
                axis=0,
            )

        if x.shape[0] != self.seqlength:
            raise RuntimeError(
                f"Expected sequence length {self.seqlength}, got {x.shape[0]}"
            )

        if strand == "-":
            x = reverse_complement_one_hot(x)
        return x

    @staticmethod
    def _bw_values_to_numpy(
        bw, chrom: str, start: int, end: int, length: int
    ) -> np.ndarray:
        qstart = max(0, start)
        qend = max(qstart, end)

        left_pad = max(0, -start)
        right_pad = max(0, end - qend)

        if qend > qstart:
            vals = np.asarray(
                bw.values(chrom, qstart, qend, missing=0.0, oob=0.0),
                dtype=np.float32,
            )
        else:
            vals = np.zeros((0,), dtype=np.float32)

        if left_pad or right_pad:
            vals = np.concatenate(
                [
                    np.zeros((left_pad,), dtype=np.float32),
                    vals,
                    np.zeros((right_pad,), dtype=np.float32),
                ],
                axis=0,
            )

        if vals.shape[0] != length:
            if vals.shape[0] < length:
                vals = np.pad(vals, (0, length - vals.shape[0]), constant_values=0.0)
            else:
                vals = vals[:length]

        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        return vals

    def _fetch_signal(
        self, chrom: str, start: int, end: int, strand: str
    ) -> np.ndarray:
        plus = self._bw_values_to_numpy(self.plus_bw, chrom, start, end, self.seqlength)
        minus = self._bw_values_to_numpy(
            self.minus_bw, chrom, start, end, self.seqlength
        )

        signal = np.stack([plus, minus], axis=-1)
        if strand == "-":
            signal = reverse_strand_signal(signal)
        return signal

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.tss_df.iloc[idx]
        chrom = row["chr"]
        strand = row["strand"]
        tss, start, end = self._sample_window(row)

        sequence = self._fetch_sequence(chrom, start, end, strand)
        signal = self._fetch_signal(chrom, start, end, strand)
        signal_1c = signal[:, :1].copy()

        out = {
            "sequence": sequence,
            "signal": signal,
            "signal_1c": signal_1c,
            "metadata": {
                "chrom": chrom,
                "tss": int(tss),
                "strand": strand,
                "start": int(start),
                "end": int(end),
            },
        }
        if self.return_torch:
            out["sequence"] = torch.from_numpy(out["sequence"])
            out["signal"] = torch.from_numpy(out["signal"])
            out["signal_1c"] = torch.from_numpy(out["signal_1c"])
        return out


def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


def logits_to_onehot(logits: torch.Tensor) -> torch.Tensor:
    idx = logits.argmax(dim=-1)
    return F.one_hot(idx, num_classes=4).float()


def tensor_to_labels(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if x.ndim == 3:
        return x.argmax(axis=-1)
    if x.ndim == 2:
        return x
    raise ValueError(f"Expected (B,L,4) or (B,L), got {x.shape}")


def compute_kmer_freq(seq: np.ndarray | torch.Tensor, k: int = 6) -> np.ndarray:
    seq = tensor_to_labels(seq)
    windows = np.lib.stride_tricks.sliding_window_view(seq, window_shape=k, axis=-1)
    windows = windows.reshape(-1, k)
    powers = 4 ** np.arange(k - 1, -1, -1)
    kmer_ids = windows @ powers
    return np.bincount(kmer_ids, minlength=4**k)


def kmer_correlation(
    true_seq: np.ndarray | torch.Tensor, pred_seq: np.ndarray | torch.Tensor, k: int = 6
) -> float:
    true_counts = compute_kmer_freq(true_seq, k=k)
    pred_counts = compute_kmer_freq(pred_seq, k=k)

    true_total = true_counts.sum()
    pred_total = pred_counts.sum()
    if true_total == 0 or pred_total == 0:
        return 0.0

    true_freq = true_counts / true_total
    pred_freq = pred_counts / pred_total
    mask = (true_counts > 0) | (pred_counts > 0)
    if mask.sum() < 2:
        return 0.0
    return float(pearsonr(true_freq[mask], pred_freq[mask])[0])


@torch.no_grad()
def evaluate_promoter_model(
    model: torch.nn.Module,
    dataloader,
    device: str = "cpu",
    signal_key: str = "signal_1c",
    sequence_key: str = "sequence",
    forward_fn: Optional[
        Callable[[torch.nn.Module, Dict[str, torch.Tensor]], torch.Tensor]
    ] = None,
    k: int = 6,
) -> Dict[str, float]:
    model.eval()
    model.to(device)

    true_counts_total = np.zeros(4**k, dtype=np.int64)
    pred_counts_total = np.zeros(4**k, dtype=np.int64)

    for batch in dataloader:
        batch_t = {}
        for k_, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_t[k_] = v.to(device).float()
            else:
                batch_t[k_] = v

        true_seq = batch_t[sequence_key]

        if forward_fn is None:
            pred_logits = model(batch_t[signal_key])
        else:
            pred_logits = forward_fn(model, batch_t)

        pred_onehot = logits_to_onehot(pred_logits)

        true_counts_total += compute_kmer_freq(true_seq, k=k)
        pred_counts_total += compute_kmer_freq(pred_onehot, k=k)

    true_total = true_counts_total.sum()
    pred_total = pred_counts_total.sum()

    if true_total == 0 or pred_total == 0:
        kmer_corr = 0.0
    else:
        true_freq = true_counts_total / true_total
        pred_freq = pred_counts_total / pred_total
        mask = (true_counts_total > 0) | (pred_counts_total > 0)
        if mask.sum() < 2:
            kmer_corr = 0.0
        else:
            kmer_corr = float(pearsonr(true_freq[mask], pred_freq[mask])[0])

    return {"kmer_corr_k6": kmer_corr}
