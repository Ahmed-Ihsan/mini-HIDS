"""Deep sequence models: supervised torch classifiers and next-call anomaly detectors.

All models consume int32 windows right-padded with PAD = 0; ids above the training
vocabulary map to UNK = 1 at score time. torch.cuda.OutOfMemoryError propagates to
the caller (the runner retries with a smaller batch).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0
UNK = 1

_CLASSIFIER_ARCHS = ("cnn1d", "lstm", "gru", "bilstm", "tcn", "transformer")
_NEXTCALL_ARCHS = ("lstm", "transformer")


def _seed_torch(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _CnnBody(nn.Module):
    """Two Conv1d(k=5) layers; PAD positions re-zeroed after every conv; masked mean-pool."""

    def __init__(self, embed_dim: int, hidden: int):
        super().__init__()
        self.conv1 = nn.Conv1d(embed_dim, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.feat = hidden

    def forward(self, emb, pad_mask):
        m = (~pad_mask).float().unsqueeze(1)                     # (n, 1, W)
        x = F.relu(self.conv1(emb.transpose(1, 2))) * m
        x = F.relu(self.conv2(x)) * m
        return (x * m).sum(dim=2) / m.sum(dim=2)


class _RnnBody(nn.Module):
    """One recurrent layer (bilstm bidirectional) over packed non-PAD tokens; last hidden state."""

    def __init__(self, arch: str, embed_dim: int, hidden: int):
        super().__init__()
        self.bidir = arch == "bilstm"
        rnn = nn.LSTM if arch in ("lstm", "bilstm") else nn.GRU
        self.rnn = rnn(embed_dim, hidden, batch_first=True, bidirectional=self.bidir)
        self.is_lstm = arch != "gru"
        self.feat = hidden * (2 if self.bidir else 1)

    def forward(self, emb, pad_mask):
        lengths = (~pad_mask).sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if self.is_lstm:
            h = h[0]
        if self.bidir:
            return torch.cat([h[0], h[1]], dim=1)
        return h[0]


class _TcnBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)

    def forward(self, x, m):
        return x + F.relu(self.conv(x)) * m


class _TcnBody(nn.Module):
    """Pointwise stem, then three residual Conv1d(k=3) blocks with dilations 1, 2, 4."""

    def __init__(self, embed_dim: int, hidden: int):
        super().__init__()
        self.proj = nn.Conv1d(embed_dim, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(_TcnBlock(hidden, d) for d in (1, 2, 4))
        self.feat = hidden

    def forward(self, emb, pad_mask):
        m = (~pad_mask).float().unsqueeze(1)
        x = F.relu(self.proj(emb.transpose(1, 2))) * m
        for block in self.blocks:
            x = block(x, m)
        return (x * m).sum(dim=2) / m.sum(dim=2)


class _TransformerBody(nn.Module):
    """Two encoder layers (4 heads) with learned positions and key-padding mask; masked mean-pool."""

    def __init__(self, embed_dim: int, hidden: int, max_len: int):
        super().__init__()
        self.pos = nn.Embedding(max_len, embed_dim)
        layer = nn.TransformerEncoderLayer(embed_dim, nhead=4, dim_feedforward=hidden,
                                           batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.feat = embed_dim

    def forward(self, emb, pad_mask):
        w = emb.shape[1]
        pos = torch.arange(w, device=emb.device)
        x = self.enc(emb + self.pos(pos), src_key_padding_mask=pad_mask)
        m = (~pad_mask).float().unsqueeze(2)
        return (x * m).sum(dim=1) / m.sum(dim=1)


class _SeqNet(nn.Module):
    def __init__(self, arch: str, vocab: int, embed_dim: int, hidden: int, max_len: int):
        super().__init__()
        self.arch = arch
        self.embed = nn.Embedding(vocab, embed_dim, padding_idx=PAD)
        if arch == "cnn1d":
            self.body: nn.Module = _CnnBody(embed_dim, hidden)
        elif arch in ("lstm", "gru", "bilstm"):
            self.body = _RnnBody(arch, embed_dim, hidden)
        elif arch == "tcn":
            self.body = _TcnBody(embed_dim, hidden)
        else:
            self.body = _TransformerBody(embed_dim, hidden, max_len)
        self.head = nn.Linear(self.body.feat, 1)

    def forward(self, x):
        pad_mask = x == PAD
        return self.head(self.body(self.embed(x), pad_mask)).squeeze(-1)


class _NextCallNet(nn.Module):
    """Causal next-token model: logits at position t-1 predict the token at position t."""

    def __init__(self, arch: str, vocab: int, embed_dim: int, hidden: int, max_len: int):
        super().__init__()
        self.arch = arch
        self.embed = nn.Embedding(vocab, embed_dim, padding_idx=PAD)
        if arch == "lstm":
            self.rnn = nn.LSTM(embed_dim, hidden, num_layers=2, batch_first=True)
            self.head = nn.Linear(hidden, vocab)
        else:
            self.pos = nn.Embedding(max_len, embed_dim)
            layer = nn.TransformerEncoderLayer(embed_dim, nhead=4, dim_feedforward=hidden,
                                               batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.head = nn.Linear(embed_dim, vocab)

    def forward(self, x):
        w = x.shape[1]
        emb = self.embed(x)
        if self.arch == "lstm":
            return self.head(self.rnn(emb)[0])
        pos = torch.arange(w, device=x.device)
        causal = torch.triu(torch.ones(w, w, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.enc(emb + self.pos(pos), mask=causal, src_key_padding_mask=x == PAD)
        return self.head(h)


class SeqClassifier:
    """Supervised sequence classifier; score = sigmoid of the window logit."""

    def __init__(self, arch: str, n_epochs: int, batch_size: int, lr: float, embed_dim: int,
                 hidden: int, seed: int, device: str, max_len: int = 1000):
        if arch not in _CLASSIFIER_ARCHS:
            raise ValueError(f"unknown arch: {arch}")
        self.arch = arch
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.embed_dim = embed_dim
        self.hidden = hidden
        self.seed = seed
        self.device = device
        self.max_len = max_len
        self._dev = torch.device(device)
        self._V = 2
        self.net: _SeqNet | None = None

    def _tokens(self, X: np.ndarray) -> torch.Tensor:
        # int32 on the host; batches are cast to int64 on the device
        a = np.array(X, dtype=np.int32)
        a[a >= self._V] = UNK
        return torch.from_numpy(a)

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("SeqClassifier requires labels")
        _seed_torch(self.seed)
        Xa = np.asarray(X)
        self._V = max(2, int(Xa.max()) + 1 if Xa.size else 2)
        xt = self._tokens(Xa)
        yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
        self.net = _SeqNet(self.arch, self._V, self.embed_dim, self.hidden,
                           self.max_len).to(self._dev)
        n_pos = float((yt > 0).sum())
        n_neg = float((yt == 0).sum())
        pos_w = n_neg / n_pos if n_pos > 0 and n_neg > 0 else 1.0
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=self._dev))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        n = len(xt)
        self.net.train()
        for _ in range(self.n_epochs):
            perm = torch.randperm(n, generator=gen)
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                xb, yb = xt[idx].to(self._dev).long(), yt[idx].to(self._dev)
                opt.zero_grad()
                loss = criterion(self.net(xb), yb)
                loss.backward()
                opt.step()
        return self

    def score(self, X) -> np.ndarray:
        assert self.net is not None
        xt = self._tokens(X)
        out = np.empty(len(xt), dtype=np.float64)
        self.net.eval()
        with torch.no_grad():
            for s in range(0, len(xt), self.batch_size):
                xb = xt[s:s + self.batch_size].to(self._dev).long()
                out[s:s + self.batch_size] = torch.sigmoid(self.net(xb)).cpu().numpy()
        return out


class NextCallDetector:
    """DeepLog-style next-call anomaly detector; score = fraction of calls outside the
    model's top-g predictions given the preceding window prefix."""

    def __init__(self, arch: str, top_g: int, n_epochs: int, batch_size: int, lr: float,
                 embed_dim: int, hidden: int, seed: int, device: str, max_len: int = 1000):
        if arch not in _NEXTCALL_ARCHS:
            raise ValueError(f"unknown arch: {arch}")
        self.arch = arch
        self.top_g = top_g
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.embed_dim = embed_dim
        self.hidden = hidden
        self.seed = seed
        self.device = device
        self.max_len = max_len
        self._dev = torch.device(device)
        self._V = 2
        self.net: _NextCallNet | None = None

    def _tokens(self, X: np.ndarray) -> torch.Tensor:
        # int32 on the host; batches are cast to int64 on the device
        a = np.array(X, dtype=np.int32)
        a[a >= self._V] = UNK
        return torch.from_numpy(a)

    def fit(self, X, y=None):
        _seed_torch(self.seed)
        Xa = np.asarray(X)
        self._V = max(2, int(Xa.max()) + 1 if Xa.size else 2)
        xt = self._tokens(Xa)
        targets = torch.zeros_like(xt)
        targets[:, :-1] = xt[:, 1:]                    # PAD tail target is ignored by the loss
        self.net = _NextCallNet(self.arch, self._V, self.embed_dim, self.hidden,
                                self.max_len).to(self._dev)
        criterion = nn.CrossEntropyLoss(ignore_index=PAD)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        n = len(xt)
        self.net.train()
        for _ in range(self.n_epochs):
            perm = torch.randperm(n, generator=gen)
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                xb, tb = xt[idx].to(self._dev).long(), targets[idx].to(self._dev).long()
                opt.zero_grad()
                logits = self.net(xb)
                loss = criterion(logits.reshape(-1, self._V), tb.reshape(-1))
                loss.backward()
                opt.step()
        return self

    def score(self, X) -> np.ndarray:
        assert self.net is not None
        xt = self._tokens(X)
        out = np.zeros(len(xt), dtype=np.float64)
        g = min(self.top_g, self._V)
        self.net.eval()
        with torch.no_grad():
            for s in range(0, len(xt), self.batch_size):
                xb = xt[s:s + self.batch_size].to(self._dev).long()
                topk = self.net(xb)[:, :-1].topk(g, dim=-1).indices      # (b, W-1, g)
                miss = (topk != xb[:, 1:, None]).all(dim=-1)              # (b, W-1)
                n_pred = (xb != PAD).sum(dim=1) - 1                       # predictions per row
                valid = torch.arange(xb.shape[1] - 1, device=xb.device)[None, :] < n_pred[:, None]
                frac = (miss & valid).sum(dim=1) / n_pred.clamp(min=1)
                out[s:s + len(xb)] = torch.where(n_pred >= 1, frac, 0.0).cpu().numpy()
        return out
