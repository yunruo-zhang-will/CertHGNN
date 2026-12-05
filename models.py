"""Model definitions and smoothing mixin for certified hypergraph learning.

Smoothing-parameter convention:
    - ``p_mode`` selects the perturbation mode (``"n"`` or ``"p"``).
    - ``pn`` / ``pe`` are the unified smoothing hyper-parameters:
        * ``p_mode == "n"``: integer counts of nodes / hyperedges to keep.
        * ``p_mode == "p"``: float drop probabilities in ``(0, 1]``.
    Their concrete interpretation is enforced inside ``SmoothingMixin.perturbation``.
"""

import numpy as np
from tqdm import tqdm
from torch import Tensor
import torch
import torch.nn as nn
from dhg.models import HGNN, HNHN, HyperGCN, UniGAT, UniGIN, UniSAGE
from dhg.nn import HGNNPConv
from dhg.nn.convs.hypergraphs.unignn_conv import UniGATConv
from dhg.structure.hypergraphs import Hypergraph
from utils import (
    drop_r_hyperedges,
    drop_r_nodes,
    drop_hyperedges_by_prob,
    drop_nodes_by_prob,
    count_arr,
)


def _fixed_unigat_conv_forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
    """Fixed UniGATConv forward that keeps ``e_atten_score`` 1-D.

    The upstream implementation calls ``.squeeze()`` on the attention scores,
    which collapses a single remaining edge-to-vertex connection into a 0-D
    scalar. ``hg.e2v(..., e2v_weight=scalar)`` then fails with
    ``IndexError: tuple index out of range`` because dhg expects a 1-D weight
    vector. Using ``.squeeze(-1)`` preserves the batch dimension for any number
    of connections (including zero or one).
    """
    X = self.theta(X)
    Y = hg.v2e(X, aggr="mean")
    alpha_e = self.atten_e(Y)
    e_atten_score = alpha_e[hg.e2v_src]
    e_atten_score = self.atten_dropout(self.atten_act(e_atten_score).squeeze(-1))
    e_atten_score = torch.clamp(e_atten_score, min=0.001, max=5)
    X = hg.e2v(Y, aggr="softmax_then_sum", e2v_weight=e_atten_score)

    if not self.is_last:
        X = self.act(X)
        if self.bn is not None:
            X = self.bn(X)
    return X


UniGATConv.forward = _fixed_unigat_conv_forward


def _smoothing_with_HGNN_efficient(hg: Hypergraph, X: torch.Tensor) -> torch.Tensor:
    """Compute HGNN Laplacian smoothing without materializing the sparse L_HGNN matrix.

    The official ``hg.smoothing_with_HGNN()`` builds the full sparse Laplacian
    :math:`\\mathbf{L}=\\mathbf{D}_v^{-1/2}\\mathbf{H}\\mathbf{W}_e\\mathbf{D}_e^{-1}\\mathbf{H}^\\top\\mathbf{D}_v^{-1/2}`
    via a chain of ``sp.mm`` calls. For dense hypergraphs the intermediate
    :math:`\\mathbf{H}\\mathbf{W}_e\\mathbf{D}_e^{-1}\\mathbf{H}^\\top` can explode in
    non-zeros and trigger ``cusparseSpGEMM_compute: insufficient resources``.
    This helper applies the same operator to ``X`` step-by-step using only
    sparse-dense products and diagonal scaling, which is far more memory-friendly.
    """
    if hg.device != X.device:
        X = X.to(hg.device)

    # Diagonal sparse matrices in dhg store values in index order; since they are
    # built with arange(0, n) indices, _values()[i] is exactly the i-th diagonal entry.
    dv_vals = hg.D_v_neg_1_2._values().unsqueeze(1)
    de_vals = hg.D_e_neg_1._values().unsqueeze(1)
    we_vals = hg.W_e._values().unsqueeze(1)

    # Y = D_v^{-1/2} H W_e D_e^{-1} H^T D_v^{-1/2} X
    X = dv_vals * X                           # D_v^{-1/2} @ X
    X = torch.sparse.mm(hg.H_T, X)            # H^T @ X
    X = (we_vals * de_vals) * X               # W_e D_e^{-1} @ X
    X = torch.sparse.mm(hg.H, X)              # H @ X
    X = dv_vals * X                           # D_v^{-1/2} @ X
    return X


class ResidualHGNNPConv(nn.Module):
    """HGNNP-style convolution with a residual MLP branch.

    The hypergraph path mirrors ``HGNNPConv`` (linear -> v2v aggregation).
    A parallel two-layer MLP branch is blended via ``residual_rate`` so even
    if hyperedges vanish, the layer keeps an expressive node-wise signal.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool,
        use_bn: bool,
        drop_rate: float,
        is_last: bool,
        residual_rate: float,
    ) -> None:
        super().__init__()
        self.is_last = is_last
        self.residual_rate = residual_rate
        self.bn = nn.BatchNorm1d(out_channels) if use_bn else None
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(drop_rate)
        # Use HGNNPConv without internal act/bn/drop so we control them here
        self.hgnnp_conv = HGNNPConv(
            in_channels, out_channels, bias=bias, use_bn=False, drop_rate=0.0, is_last=True
        )
        self.residual_fc1 = nn.Linear(in_channels, out_channels, bias=bias)
        self.residual_fc2 = nn.Linear(out_channels, out_channels, bias=bias)

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        hyper_path = self.hgnnp_conv(X, hg)
        residual_path = self.residual_fc1(X)
        residual_path = self.act(residual_path)
        residual_path = self.residual_fc2(residual_path)
        X = (1 - self.residual_rate) * hyper_path + self.residual_rate * residual_path

        if not self.is_last:
            X = self.act(X)
            if self.bn is not None:
                X = self.bn(X)
            X = self.drop(X)
        return X


class ResidualHGNNP(nn.Module):
    """Custom HGNNP variant with residual MLP blocks for robustness.

    When ``residual_rate > 0``, each hidden layer blends the hypergraph
    aggregated signal with a node-wise MLP. In the extreme case where the
    hypergraph structure is completely destroyed, the network can still fall
    back to an MLP-like behavior and rely on node attributes for prediction.
    """

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        num_classes: int,
        num_layers: int,
        use_bn: bool,
        drop_rate: float,
        residual_rate: float,
        bias: bool,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError(f"ResidualHGNNP requires at least 2 layers, got {num_layers}.")
        self.layers = nn.ModuleList()
        layer_dims = [in_channels] + [hid_channels] * (num_layers - 1) + [num_classes]
        for layer_idx, (layer_in, layer_out) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            is_last = layer_idx == num_layers - 1
            self.layers.append(
                ResidualHGNNPConv(
                    layer_in,
                    layer_out,
                    bias=bias,
                    use_bn=use_bn,
                    drop_rate=drop_rate,
                    is_last=is_last,
                    residual_rate=residual_rate,
                )
            )

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        for layer in self.layers:
            X = layer(X, hg)
        return X


class AllSetLayer(nn.Module):
    """Single AllSet layer with DeepSets-style multiset functions.

    Alternates V->E and E->V message passing, each using a learnable
    phi (per-element MLP) + sum aggregation + rho (post-aggregation MLP).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_bn: bool,
        drop_rate: float,
        is_last: bool,
    ) -> None:
        super().__init__()
        self.is_last = is_last
        self.bn = nn.BatchNorm1d(out_channels) if use_bn else None
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(drop_rate)

        # V -> E: phi_v then rho_e
        self.phi_v = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            self.act,
            nn.Linear(out_channels, out_channels),
        )
        self.rho_e = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            self.act,
            nn.Linear(out_channels, out_channels),
        )

        # E -> V: phi_e then rho_v
        self.phi_e = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            self.act,
            nn.Linear(out_channels, out_channels),
        )
        self.rho_v = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            self.act,
            nn.Linear(out_channels, out_channels),
        )

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        # V -> E
        h = self.phi_v(X)
        E = hg.v2e(h, aggr="sum")
        E = self.rho_e(E)

        # E -> V
        h = self.phi_e(E)
        X = hg.e2v(h, aggr="sum")
        X = self.rho_v(X)

        if not self.is_last:
            X = self.act(X)
            if self.bn is not None:
                X = self.bn(X)
            X = self.drop(X)
        return X


class AllSet(nn.Module):
    """AllSet (AllDeepSets variant) hypergraph neural network.

    Built from AllSetLayer blocks that use DeepSets-style multiset
    functions for both V->E and E->V message passing.
    """

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        num_classes: int,
        num_layers: int,
        use_bn: bool,
        drop_rate: float,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError(f"AllSet requires at least 2 layers, got {num_layers}.")
        self.layers = nn.ModuleList()
        layer_dims = [in_channels] + [hid_channels] * (num_layers - 1) + [num_classes]
        for layer_idx, (layer_in, layer_out) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            is_last = layer_idx == num_layers - 1
            self.layers.append(
                AllSetLayer(
                    layer_in,
                    layer_out,
                    use_bn=use_bn,
                    drop_rate=drop_rate,
                    is_last=is_last,
                )
            )

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        for layer in self.layers:
            X = layer(X, hg)
        return X


class SmoothingMixin:
    """Mixin providing smoothing perturbation and smoothed prediction methods.

    ``pn`` / ``pe`` are the unified smoothing hyper-parameters; their concrete
    meaning is selected by ``p_mode``:
        * ``p_mode == "n"``: integer counts of nodes / hyperedges to keep.
        * ``p_mode == "p"``: float drop probabilities in ``(0, 1]``.

    Expects the host class to define ``self.device`` and ``self.nclass``
    during initialization.
    """

    def perturbation(
        self,
        structure: Hypergraph,
        pn: int | float,
        pe: int | float,
        p_mode: str = "n",
    ) -> Hypergraph:
        """Perturb the hypergraph structure.

        Args:
            structure: the original hypergraph structure.
            pn: node-side smoothing parameter (mode-specific, see class docstring).
            pe: hyperedge-side smoothing parameter (mode-specific).
            p_mode: perturbation mode, ``"n"`` (keep counts) or ``"p"``
                (drop probabilities). Defaults to ``"n"``.

        Returns:
            The perturbed hypergraph.
        """
        state_dict = structure.state_dict
        num_v = state_dict["num_v"]
        num_he = len(state_dict["raw_groups"]["main"])

        if p_mode == "n":
            try:
                pn_int = int(pn)
                pe_int = int(pe)
            except (TypeError, ValueError):
                raise ValueError(
                    f'p_mode="n" requires integer pn and pe, got {pn!r} and {pe!r}.'
                )
            if float(pn) != pn_int or float(pe) != pe_int:
                raise ValueError(
                    f'p_mode="n" requires integer pn and pe, got {pn} and {pe}.'
                )
            pn, pe = pn_int, pe_int
            if pn < 0 or pn > num_v:
                raise ValueError(
                    f'p_mode="n": pn must satisfy 0 <= pn <= {num_v}, got {pn}.'
                )
            if pe < 0 or pe > num_he:
                raise ValueError(
                    f'p_mode="n": pe must satisfy 0 <= pe <= {num_he}, got {pe}.'
                )
            new_structure = drop_r_hyperedges(structure, num_he - pe)
            new_structure = drop_r_nodes(new_structure, num_v - pn)
            return new_structure

        if p_mode == "p":
            if not (isinstance(pn, (int, float)) and isinstance(pe, (int, float))):
                raise ValueError(
                    f'p_mode="p" requires numeric pn and pe, got {type(pn).__name__} '
                    f"and {type(pe).__name__}."
                )
            if not (0 < pn <= 1):
                raise ValueError(
                    f'p_mode="p": pn must satisfy 0 < pn <= 1, got {pn}.'
                )
            if not (0 < pe <= 1):
                raise ValueError(
                    f'p_mode="p": pe must satisfy 0 < pe <= 1, got {pe}.'
                )
            new_structure = drop_hyperedges_by_prob(structure, pe)
            new_structure = drop_nodes_by_prob(new_structure, pn)
            return new_structure

        raise ValueError(f"Unknown p_mode: {p_mode!r}, expected 'n' or 'p'.")

    def forward_perturb(
        self,
        features: Tensor,
        structure: Hypergraph,
        pn: int | float,
        pe: int | float,
        p_mode: str = "n",
    ) -> Tensor:
        """Estimate the model with smoothing perturbed samples.

        Args:
            features: node feature matrix.
            structure: hypergraph structure.
            pn: node-side smoothing parameter (mode-specific, see class docstring).
            pe: hyperedge-side smoothing parameter (mode-specific).
            p_mode: perturbation mode, ``"n"`` or ``"p"``. Defaults to ``"n"``.

        Returns:
            Model outputs on the perturbed structure.
        """
        with torch.no_grad():
            new_structure = self.perturbation(structure, pn, pe, p_mode)
            new_structure = new_structure.to(self.device)
        return self.forward(features, new_structure)

    def smoothed_predict(
        self,
        features: Tensor,
        structure: Hypergraph,
        num: int,
        pn: int | float,
        pe: int | float,
        p_mode: str = "n",
    ):
        """Sample the base classifier's prediction under smoothing perturbation.

        .. note::
            This method is used for certification, so we force eval mode to avoid
            batch-normalization leaking information across nodes via per-batch
            statistics.

        Args:
            features: node feature matrix.
            structure: hypergraph structure.
            num: number of Monte Carlo samples (N).
            pn: node-side smoothing parameter (mode-specific, see class docstring).
            pe: hyperedge-side smoothing parameter (mode-specific).
            p_mode: perturbation mode, ``"n"`` or ``"p"``. Defaults to ``"n"``.

        Returns:
            top2: top-2 predicted classes for each node.
            count1: vote counts for the top-1 class.
            count2: vote counts for the top-2 class.
        """
        self.eval()

        counts = np.zeros((features.shape[0], self.nclass), dtype=int)
        for _ in tqdm(range(num), desc="Processing MonteCarlo"):
            predictions = (
                self.forward_perturb(features.to(self.device), structure, pn, pe, p_mode)
                .argmax(1)
            )
            counts += count_arr(predictions.cpu().numpy(), self.nclass)
        top2 = counts.argsort()[:, ::-1][:, :2]
        count1 = [counts[n, idx] for n, idx in enumerate(top2[:, 0])]
        count2 = [counts[n, idx] for n, idx in enumerate(top2[:, 1])]
        return top2, count1, count2


class EfficientHGNNConv(nn.Module):
    """HGNN convolution that uses the memory-efficient sparse-dense smoothing path.

    This is mathematically equivalent to ``dhg.nn.HGNNConv`` but avoids building
    the full sparse Laplacian :math:`\\mathbf{L}=\\mathbf{D}_v^{-1/2}\\mathbf{H}
    \\mathbf{W}_e \\mathbf{D}_e^{-1} \\mathbf{H}^\\top \\mathbf{D}_v^{-1/2}`
    explicitly. For dense hypergraphs or extreme smoothing perturbations this
    prevents the ``cusparseSpGEMM_compute: insufficient resources`` / illegal
    memory access errors that the official implementation can trigger.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        use_bn: bool = False,
        drop_rate: float = 0.5,
        is_last: bool = False,
    ) -> None:
        super().__init__()
        self.is_last = is_last
        self.bn = nn.BatchNorm1d(out_channels) if use_bn else None
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(drop_rate)
        self.theta = nn.Linear(in_channels, out_channels, bias=bias)

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        X = self.theta(X)
        X = _smoothing_with_HGNN_efficient(hg, X)
        if not self.is_last:
            X = self.act(X)
            if self.bn is not None:
                X = self.bn(X)
            X = self.drop(X)
        return X


class EfficientHGNN(nn.Module):
    """HGNN model using ``EfficientHGNNConv`` for robust smoothing support."""

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        num_classes: int,
        drop_rate: float = 0.5,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(
            EfficientHGNNConv(in_channels, hid_channels, use_bn=False, drop_rate=drop_rate)
        )
        self.layers.append(
            EfficientHGNNConv(hid_channels, num_classes, use_bn=False, drop_rate=0.0, is_last=True)
        )

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        for layer in self.layers:
            X = layer(X, hg)
        return X


class SmoothHGNN(SmoothingMixin, EfficientHGNN):
    def __init__(self, num_features, hidden_size, num_classes, drop_rate, device):
        super().__init__(num_features, hidden_size, num_classes, drop_rate=drop_rate)
        self.device = device
        self.nclass = num_classes


class SmoothHGCN(SmoothingMixin, HyperGCN):
    def __init__(self, num_features, hidden_size, num_classes, device):
        super().__init__(num_features, hidden_size, num_classes)
        self.device = device
        self.nclass = num_classes

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        """Recompute the HyperGCN projection graph from the current hypergraph.

        The base ``HyperGCN`` caches the projected graph (``self.cached_g``) when
        ``fast=True``. In randomized smoothing we call ``forward`` many times on
        different perturbed hypergraphs; reusing a cached graph from an earlier
        sample would let nodes that have since been deleted from all hyperedges
        still influence other nodes. Clearing the cache before each forward forces
        the projection to reflect the current structure.
        """
        self.cached_g = None
        return super().forward(X, hg)


class SmoothHNHN(SmoothingMixin, HNHN):
    def __init__(self, num_features, hidden_size, num_classes, use_bn, drop_rate, device):
        super().__init__(num_features, hidden_size, num_classes, use_bn=use_bn, drop_rate=drop_rate)
        self.device = device
        self.nclass = num_classes


class SmoothUniSAGE(SmoothingMixin, UniSAGE):
    def __init__(self, num_features, hidden_size, num_classes, use_bn, drop_rate, device):
        super().__init__(num_features, hidden_size, num_classes, use_bn=use_bn, drop_rate=drop_rate)
        self.device = device
        self.nclass = num_classes


class SmoothUniGAT(SmoothingMixin, UniGAT):
    def __init__(self, num_features, hidden_size, num_classes, num_heads, use_bn, drop_rate, device):
        super().__init__(num_features, hidden_size, num_classes, num_heads=num_heads, use_bn=use_bn, drop_rate=drop_rate)
        self.device = device
        self.nclass = num_classes


class SmoothUniGIN(SmoothingMixin, UniGIN):
    def __init__(self, num_features, hidden_size, num_classes, use_bn, drop_rate, device):
        super().__init__(num_features, hidden_size, num_classes, use_bn=use_bn, drop_rate=drop_rate)
        self.device = device
        self.nclass = num_classes


class SmoothHGNNP(SmoothingMixin, ResidualHGNNP):
    def __init__(self, num_features, hidden_size, num_classes, num_layers, use_bn, drop_rate, residual_rate, device, bias):
        super().__init__(num_features, hidden_size, num_classes, num_layers, use_bn, drop_rate, residual_rate, bias)
        self.device = device
        self.nclass = num_classes


class SmoothAllSet(SmoothingMixin, AllSet):
    def __init__(self, num_features, hidden_size, num_classes, num_layers, use_bn, drop_rate, device):
        super().__init__(num_features, hidden_size, num_classes, num_layers, use_bn, drop_rate)
        self.device = device
        self.nclass = num_classes


class DecoupledHypergraphNet(nn.Module):
    """Decoupled hypergraph propagation network with self-loops (APPNP-style).

    The feature transformation is decoupled from hypergraph aggregation:
    1. An MLP encoder maps input features to a structure-free hidden representation Z0.
    2. A hypergraph with enforced self-loops is constructed.
    3. K steps of parameter-free aggregation are performed on the normalized
       propagation matrix P_tilde, each mixing aggregated neighbors with Z0 via
       teleport probability alpha.

    For a node whose external hyperedges are entirely removed, its only
    connection is the self-loop, yielding P_tilde_ii = 1. The update then
    converges to Z_i^(0), i.e. the pure MLP output, without any explicit switch.
    """

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        num_classes: int,
        num_layers: int,
        drop_rate: float,
        teleport_alpha: float,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.teleport_alpha = teleport_alpha
        self.encoder = nn.Sequential(
            nn.Linear(in_channels, hid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(drop_rate),
        )
        self.classifier = nn.Linear(hid_channels, num_classes)

    @staticmethod
    def _add_self_loops(hg: Hypergraph) -> Hypergraph:
        """Return a clone of the hypergraph with an additional self-loop hyperedge for every vertex."""
        hg_tilde = hg.clone()
        self_loops = [(v_idx,) for v_idx in range(hg_tilde.num_v)]
        hg_tilde.add_hyperedges(self_loops)
        return hg_tilde

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        hg_tilde = self._add_self_loops(hg)
        Z0 = self.encoder(X)
        Z = Z0
        for _ in range(self.num_layers):
            Z_agg = _smoothing_with_HGNN_efficient(hg_tilde, Z)
            Z = (1 - self.teleport_alpha) * Z_agg + self.teleport_alpha * Z0
        return self.classifier(Z)


class SmoothDecoupledHypergraphNet(SmoothingMixin, DecoupledHypergraphNet):
    def __init__(self, num_features, hidden_size, num_classes, num_layers, drop_rate, teleport_alpha, device):
        super().__init__(num_features, hidden_size, num_classes, num_layers, drop_rate, teleport_alpha)
        self.device = device
        self.nclass = num_classes


class MLP(nn.Module):
    """纯 MLP baseline，仅使用节点特征矩阵，不依赖超图结构。

    由若干隐藏层（Linear -> BatchNorm -> ReLU -> Dropout）和一个输出线性层组成。
    虽然 ``forward`` 签名中保留 ``hg`` 参数以保持与项目中其他模型的
    接口一致，但内部完全忽略超图结构。
    """

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        num_classes: int,
        num_layers: int,
        drop_rate: float,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        dims = [in_channels] + [hid_channels] * (num_layers - 1) + [num_classes]
        for i in range(num_layers - 1):
            self.layers.append(nn.Linear(dims[i], dims[i + 1]))
            if use_bn:
                self.layers.append(nn.BatchNorm1d(dims[i + 1]))
            self.layers.append(nn.ReLU(inplace=True))
            if drop_rate is not None and drop_rate > 0:
                self.layers.append(nn.Dropout(drop_rate))
        self.layers.append(nn.Linear(dims[-2], dims[-1]))

    def forward(self, X: torch.Tensor, hg: Hypergraph) -> torch.Tensor:
        for layer in self.layers:
            X = layer(X)
        return X

    def forward_perturb(
        self,
        X: torch.Tensor,
        hg: Hypergraph,
        pn: int | float,
        pe: int | float,
        p_mode: str = "n",
    ) -> torch.Tensor:
        """MLP does not use the hypergraph structure, so perturbation is a no-op.

        Args are accepted for API compatibility with ``SmoothingMixin``; they are
        ignored because MLP is deterministic.
        """
        return self.forward(X, hg)

    def smoothed_predict(
        self,
        features: Tensor,
        structure: Hypergraph,
        num: int,
        pn: int | float,
        pe: int | float,
        p_mode: str = "n",
    ):
        """MLP smoothed prediction is equivalent to repeating the deterministic prediction.

        Args are accepted for API compatibility with ``SmoothingMixin``; the
        actual prediction does not depend on ``pn``, ``pe``, or ``p_mode``.
        """
        with torch.no_grad():
            outs = self.forward(features, structure)
            preds = outs.argmax(1).cpu().numpy()
        n_nodes, nclass = outs.shape[0], outs.shape[1]
        counts = np.zeros((n_nodes, nclass), dtype=int)
        for n, pred in enumerate(preds):
            counts[n, pred] = num
        top2 = counts.argsort()[:, ::-1][:, :2]
        count1 = [counts[n, idx] for n, idx in enumerate(top2[:, 0])]
        count2 = [counts[n, idx] for n, idx in enumerate(top2[:, 1])]
        return top2, count1, count2
