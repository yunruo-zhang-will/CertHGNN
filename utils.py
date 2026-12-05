"""Utility helpers for data loading, structure construction, and perturbation.

Perturbation helpers:
    - ``drop_r_hyperedges`` / ``drop_r_nodes``: fixed-count dropping used by
      ``p_mode == "n"`` (keep counts).
    - ``drop_hyperedges_by_prob`` / ``drop_nodes_by_prob``: independent
      probability-based dropping used by ``p_mode == "p"``.
"""

import random
import numpy as np
import torch
from dhg import Graph, Hypergraph
from dhg.data import (
    Cooking200,
    CoauthorshipCora,
    CoauthorshipDBLP,
    CocitationCora,
    CocitationPubmed,
    CocitationCiteseer,
    HouseCommittees,
    IMDB4k,
    News20,
    Yelp3k,
    YelpRestaurant,
)
from dhg.data.base import BaseData
from dhg.datapipe import load_from_pickle, to_long_tensor, to_tensor, to_bool_tensor


class TrivagoClicks(BaseData):
    r"""The Trivago Clicks dataset is a hypergraph dataset for vertex classification task.
    Nodes represent accommodations (hotels/properties) and hyperedges represent user browsing
    sessions on Trivago (set of accommodations clicked out to within the same session).
    Node labels correspond to countries (160 classes). Each node is associated with a 300-dim
    feature vector derived from accommodation metadata.

    The content of the TrivagoClicks dataset includes the following:

    - ``num_classes``: The number of classes: :math:`160`.
    - ``num_vertices``: The number of vertices: :math:`172,738`.
    - ``num_edges``: The number of edges: :math:`233,202`.
    - ``dim_features``: The dimension of features: :math:`300`.
    - ``features``: The vertex feature matrix. ``torch.Tensor`` with size :math:`(172,738 \times 300)`.
    - ``hyperedge_list``: The hyperedge list. ``List`` with length :math:`233,202`.
    - ``labels``: The label list. ``torch.LongTensor`` with size :math:`(172,738, )`.

    Args:
        ``data_root`` (``str``, optional): The ``data_root`` has stored the data. Defaults to ``None``.
    """

    def __init__(self, data_root=None):
        super().__init__("trivago-clicks", data_root)
        self._content = {
            "num_classes": 160,
            "num_vertices": 172738,
            "num_edges": 233202,
            "dim_features": 300,
            "features": {
                "upon": [
                    {
                        "filename": "features.pkl",
                        "md5": "a2018110d6fcbb5f53213838874c4b41",
                    }
                ],
                "loader": load_from_pickle,
                "preprocess": [to_tensor],
            },
            "hyperedge_list": {
                "upon": [
                    {
                        "filename": "hyperedge_list.pkl",
                        "md5": "962eb3a1e057c6bea779d687c29f098a",
                    }
                ],
                "loader": load_from_pickle,
            },
            "labels": {
                "upon": [
                    {
                        "filename": "labels.pkl",
                        "md5": "20009ad40802160a347898d52e280328",
                    }
                ],
                "loader": load_from_pickle,
                "preprocess": [to_long_tensor],
            },
        }


class OGBNArxiv(BaseData):
    r"""The ogbn-arxiv dataset is a citation network dataset from the Open Graph Benchmark (OGB)
    for vertex classification task. The original graph is converted into a hypergraph via the
    **1-hop closed neighborhood** (star expansion) strategy, which is a classic and widely-used
    graph-to-hypergraph construction method in hypergraph learning literature.

    Specifically, for each node :math:`v`, a hyperedge is formed as:
    :math:`e(v) = \{v\} \cup \mathcal{N}(v)`, where :math:`\mathcal{N}(v)` are the undirected
    1-hop neighbors of :math:`v`. This captures high-order local structure beyond pairwise edges.

    The content of the OGBNArxiv dataset includes the following:

    - ``num_classes``: The number of classes: :math:`40`.
    - ``num_vertices``: The number of vertices: :math:`169,343`.
    - ``num_edges``: The number of hyperedges: :math:`169,343`.
    - ``dim_features``: The dimension of features: :math:`128`.
    - ``features``: The vertex feature matrix. ``torch.Tensor`` with size :math:`(169,343 \times 128)`.
    - ``hyperedge_list``: The hyperedge list (neighborhood-based). ``List`` with length :math:`169,343`.
    - ``edge_list``: The original undirected edge list. ``List`` with length :math:`1,157,799`.
    - ``labels``: The label list. ``torch.LongTensor`` with size :math:`(169,343, )`.
    - ``train_mask``: The train mask. ``torch.BoolTensor`` with size :math:`(169,343, )`.
    - ``val_mask``: The validation mask. ``torch.BoolTensor`` with size :math:`(169,343, )`.
    - ``test_mask``: The test mask. ``torch.BoolTensor`` with size :math:`(169,343, )`.

    Args:
        ``data_root`` (``str``, optional): The ``data_root`` has stored the data. Defaults to ``None``.
    """

    def __init__(self, data_root=None):
        super().__init__("ogbn-arxiv", data_root)
        self._content = {
            "num_classes": 40,
            "num_vertices": 169343,
            "num_edges": 169343,
            "dim_features": 128,
            "features": {
                "upon": [{"filename": "features.pkl", "md5": "16d55718bc1b956f4a6f4e0564af6357"}],
                "loader": load_from_pickle,
                "preprocess": [to_tensor],
            },
            "hyperedge_list": {
                "upon": [{"filename": "hyperedge_list.pkl", "md5": "173fb40f74f2870199ece5e84f9ab566"}],
                "loader": load_from_pickle,
            },
            "edge_list": {
                "upon": [{"filename": "edge_list.pkl", "md5": "821d66dc5a0110f6e8fa0107ed5404fa"}],
                "loader": load_from_pickle,
            },
            "labels": {
                "upon": [{"filename": "labels.pkl", "md5": "e0e5ccb5e7d2f8b0e9141e7c486637ba"}],
                "loader": load_from_pickle,
                "preprocess": [to_long_tensor],
            },
            "train_mask": {
                "upon": [{"filename": "train_mask.pkl", "md5": "3be514adbb94453db1bac5ca46d5132a"}],
                "loader": load_from_pickle,
                "preprocess": [to_bool_tensor],
            },
            "val_mask": {
                "upon": [{"filename": "val_mask.pkl", "md5": "9b806499ae9841c407d00456be7c1991"}],
                "loader": load_from_pickle,
                "preprocess": [to_bool_tensor],
            },
            "test_mask": {
                "upon": [{"filename": "test_mask.pkl", "md5": "41ec26ab68584d4d2420f5c1a6306fac"}],
                "loader": load_from_pickle,
                "preprocess": [to_bool_tensor],
            },
        }


class OGBNProducts(BaseData):
    r"""The ogbn-products dataset is an Amazon product co-purchasing network from the Open Graph
    Benchmark (OGB) for vertex classification task. The original graph is converted into a
    hypergraph via a **scalable 1-hop closed neighborhood** strategy with a degree cap,
    which is a practical variant of the classic star expansion used in large-scale hypergraph
    learning (e.g., HGMN).

    Specifically, for each node :math:`v`, a hyperedge is formed as:
    :math:`e(v) = \{v\} \cup \text{random\_sample}(\mathcal{N}(v), K=50)`,
    where :math:`\mathcal{N}(v)` are the undirected 1-hop neighbors. Nodes with more than
    50 neighbors are randomly subsampled to cap the hyperedge size, controlling memory and
    computation for this large-scale graph.

    The content of the OGBNProducts dataset includes the following:

    - ``num_classes``: The number of classes: :math:`47`.
    - ``num_vertices``: The number of vertices: :math:`2,449,029`.
    - ``num_edges``: The number of hyperedges: :math:`2,449,029`.
    - ``dim_features``: The dimension of features: :math:`100`.
    - ``features``: The vertex feature matrix. ``torch.Tensor`` with size :math:`(2,449,029 \times 100)`.
    - ``hyperedge_list``: The hyperedge list (capped neighborhood-based). ``List`` with length :math:`2,449,029`.
    - ``labels``: The label list. ``torch.LongTensor`` with size :math:`(2,449,029, )`.
    - ``train_mask``: The train mask. ``torch.BoolTensor`` with size :math:`(2,449,029, )`.
    - ``val_mask``: The validation mask. ``torch.BoolTensor`` with size :math:`(2,449,029, )`.
    - ``test_mask``: The test mask. ``torch.BoolTensor`` with size :math:`(2,449,029, )`.

    Args:
        ``data_root`` (``str``, optional): The ``data_root`` has stored the data. Defaults to ``None``.
    """

    def __init__(self, data_root=None):
        super().__init__("ogbn-products", data_root)
        self._content = {
            "num_classes": 47,
            "num_vertices": 2449029,
            "num_edges": 2449029,
            "dim_features": 100,
            "features": {
                "upon": [{"filename": "features.pkl", "md5": "e8a6e3e87f281f876f31d2dec33a115f"}],
                "loader": load_from_pickle,
                "preprocess": [to_tensor],
            },
            "hyperedge_list": {
                "upon": [{"filename": "hyperedge_list.pkl", "md5": "12bec8cc9324d84816fd077f0bb21fcd"}],
                "loader": load_from_pickle,
            },
            "labels": {
                "upon": [{"filename": "labels.pkl", "md5": "89c63a49e17f5718c746a90925348282"}],
                "loader": load_from_pickle,
                "preprocess": [to_long_tensor],
            },
            "train_mask": {
                "upon": [{"filename": "train_mask.pkl", "md5": "4833d88dc9e73ceba0c275c204d24101"}],
                "loader": load_from_pickle,
                "preprocess": [to_bool_tensor],
            },
            "val_mask": {
                "upon": [{"filename": "val_mask.pkl", "md5": "41284558cd7751b0c633a3ce30286242"}],
                "loader": load_from_pickle,
                "preprocess": [to_bool_tensor],
            },
            "test_mask": {
                "upon": [{"filename": "test_mask.pkl", "md5": "0f9de62ebc20da96bff2e733edcd0b08"}],
                "loader": load_from_pickle,
                "preprocess": [to_bool_tensor],
            },
        }


def get_dataset(name: str, data_root: str):
    dataset_map = {
        "Cooking200": Cooking200,
        "CoauthorshipCora": CoauthorshipCora,
        "CoauthorshipDBLP": CoauthorshipDBLP,
        "CocitationCora": CocitationCora,
        "CocitationPubmed": CocitationPubmed,
        "CocitationCiteseer": CocitationCiteseer,
        "HouseCommittees": HouseCommittees,
        "News20": News20,
        "YelpRestaurant": YelpRestaurant,
        "Yelp3k": Yelp3k,
        "IMDB4k": IMDB4k,
        "TrivagoClicks": TrivagoClicks,
        "OGBNArxiv": OGBNArxiv,
        "OGBNProducts": OGBNProducts,
    }
    if name not in dataset_map:
        raise ValueError(f"Unknown dataset name: {name}")
    return dataset_map[name](data_root=data_root)


def _safe_get_item(data, key):
    try:
        return data[key]
    except Exception:
        return None


def get_data_features(data):
    features = _safe_get_item(data, "features")
    if features is not None:
        return features

    num_vertices = _safe_get_item(data, "num_vertices")
    if num_vertices is None:
        raise KeyError("Dataset does not provide features or num_vertices.")

    print("Features not found; using identity features.")
    return torch.eye(int(num_vertices), dtype=torch.float32)


def _build_stratified_split(labels, seed, train_per_class, val_per_class):
    labels_cpu = labels.detach().cpu()
    generator = torch.Generator().manual_seed(seed)
    train_indices = []
    val_indices = []
    test_indices = []

    for class_id in labels_cpu.unique(sorted=True).tolist():
        class_indices = (labels_cpu == class_id).nonzero(as_tuple=False).view(-1)
        class_count = int(class_indices.numel())
        if class_count == 0:
            continue

        shuffled = class_indices[torch.randperm(class_count, generator=generator)]
        train_count = min(train_per_class, max(1, class_count // 3))
        remaining_after_train = class_count - train_count

        if remaining_after_train <= 0:
            train_indices.append(shuffled)
            continue

        val_count = min(val_per_class, max(1, remaining_after_train // 2))
        if remaining_after_train - val_count <= 0 and remaining_after_train > 1:
            val_count = remaining_after_train - 1

        train_indices.append(shuffled[:train_count])
        val_indices.append(shuffled[train_count:train_count + val_count])
        test_indices.append(shuffled[train_count + val_count:])

    def _concat(parts):
        if not parts:
            return torch.empty(0, dtype=torch.long)
        return torch.cat(parts).long()

    return _concat(train_indices), _concat(val_indices), _concat(test_indices)


def get_data_splits(data, labels, seed, n_per_class, val_per_class=None):
    val_per_class = n_per_class if val_per_class is None else val_per_class

    train_mask = _safe_get_item(data, "train_mask")
    val_mask = _safe_get_item(data, "val_mask")
    test_mask = _safe_get_item(data, "test_mask")
    if train_mask is not None and val_mask is not None and test_mask is not None:
        # 统一将 bool mask 转为 long index，保证下游代码类型一致
        def _mask_to_index(x):
            if isinstance(x, torch.Tensor) and x.dtype == torch.bool:
                return torch.nonzero(x, as_tuple=False).view(-1)
            return x

        return _mask_to_index(train_mask), _mask_to_index(val_mask), _mask_to_index(test_mask)

    train_idx = _safe_get_item(data, "train_idx")
    val_idx = _safe_get_item(data, "val_idx")
    test_idx = _safe_get_item(data, "test_idx")
    if train_idx is not None and val_idx is not None and test_idx is not None:
        return train_idx, val_idx, test_idx

    train_idx, val_idx, test_idx = _build_stratified_split(labels, seed, n_per_class, val_per_class)
    print(
        "Generated stratified split: "
        f"train={int(train_idx.numel())}, val={int(val_idx.numel())}, test={int(test_idx.numel())}"
    )
    return train_idx, val_idx, test_idx


def build_structure(dataset_obj, dataset_name, as_hyper=False, use_feature_knn=False, knn_k=2, feat_tensor=None):
    native_hypergraph_datasets = {
        "Cooking200",
        "HouseCommittees",
        "News20",
        "YelpRestaurant",
        "Yelp3k",
        "IMDB4k",
        "TrivagoClicks",
    }

    # dataset_obj 可能是 data 或 data.data
    core = dataset_obj.data if hasattr(dataset_obj, "data") else dataset_obj

    available_keys = []
    if hasattr(core, "content"):
        content = getattr(core, "content", None)
        if isinstance(content, dict):
            available_keys = list(content.keys())
        elif isinstance(content, (list, tuple)):
            available_keys = list(content)
    elif hasattr(core, "__getitem__"):
        for k in ["num_vertices", "edge_list", "hyperedge_list", "features", "labels"]:
            try:
                _ = core[k]
                available_keys.append(k)
            except Exception:
                pass
    else:
        raise TypeError(f"Unsupported dataset structure: {type(core)}")

    print(f"{dataset_name} 可用字段: {available_keys}")
    num_vertices = core["num_vertices"]

    hyperedge_group_keys = [key for key in available_keys if key.startswith("edge_by_")]
    if hyperedge_group_keys:
        hyperedge_list = []
        for key in hyperedge_group_keys:
            hyperedge_list.extend(core[key])
        return Hypergraph(num_vertices, hyperedge_list), True

    # 1) 已经是超图的
    if "hyperedge_list" in available_keys:
        return Hypergraph(num_vertices, core["hyperedge_list"]), True

    # 2) 是图的，但我们想当成超图来跑（比如 CocitationCora + HGNN）
    if "edge_list" in available_keys:
        edge_list = core["edge_list"]
        if dataset_name in native_hypergraph_datasets:
            return Hypergraph(num_vertices, edge_list), True
        if dataset_name.startswith("Coauthorship"):
            hg = Hypergraph(num_vertices, edge_list)
            if use_feature_knn and feat_tensor is not None:
                hg.add_hyperedges_from_feature_kNN(feat_tensor, knn_k)
            return hg, True
        else:
            if as_hyper:
                hg = Hypergraph(num_vertices, edge_list)
                if use_feature_knn and feat_tensor is not None:
                    hg.add_hyperedges_from_feature_kNN(feat_tensor, knn_k)
                return hg, True
            else:
                g = Graph(num_vertices, edge_list)
                return g, False

    raise KeyError(f"{dataset_name}: 未找到 edge_list 或 hyperedge_list（keys={available_keys}）")

def drop_r_hyperedges(structure: Hypergraph, r: int) -> Hypergraph:
    """Randomly drop exactly ``r`` hyperedges from the hypergraph.

    Used by the ``p_mode == "n"`` (keep-count) smoothing distribution.
    """
    state_dict = structure.state_dict
    num_v = state_dict['num_v']
    old_groups = state_dict['raw_groups']
    assert old_groups.keys() == {"main"}, f"目前仅支持只包含'main'键的old_groups，实际包含: {list(old_groups.keys())}"
    hyperEdgeDict = old_groups["main"]
    num_he = len(hyperEdgeDict)
    if r <= 0:
        return structure
    if num_he > r:
        keep = num_he - r
        selected_keys = random.sample(list(hyperEdgeDict.keys()), keep)
        new_dict = {key: hyperEdgeDict[key] for key in selected_keys}
        new_groups = {"main": new_dict}
        return Hypergraph.from_state_dict(
            {"num_v": num_v, "raw_groups": new_groups}
        )
    else:
        return Hypergraph.from_state_dict(
            {"num_v": num_v, "raw_groups": {"main": {}}}
        )


def drop_hyperedges_by_prob(structure: Hypergraph, p: float) -> Hypergraph:
    """Randomly drop each hyperedge independently with probability ``p``.

    Used by the ``p_mode == "p"`` (probability-based) smoothing distribution.
    """
    if p <= 0:
        return structure
    state_dict = structure.state_dict
    num_v = state_dict['num_v']
    old_groups = state_dict['raw_groups']
    assert old_groups.keys() == {"main"}, f"目前仅支持只包含'main'键的old_groups，实际包含: {list(old_groups.keys())}"
    hyperEdgeDict = old_groups["main"]
    if p >= 1:
        return Hypergraph.from_state_dict(
            {"num_v": num_v, "raw_groups": {"main": {}}}
        )
    new_dict = {key: value for key, value in hyperEdgeDict.items() if random.random() >= p}
    return Hypergraph.from_state_dict(
        {"num_v": num_v, "raw_groups": {"main": new_dict}}
    )


def drop_r_nodes(structure: Hypergraph, r: int) -> Hypergraph:
    """Randomly remove exactly ``r`` nodes from all hyperedges.

    Used by the ``p_mode == "n"`` (keep-count) smoothing distribution.
    Hyperedges that become empty after node removal are discarded.
    """
    state_dict = structure.state_dict
    num_v = state_dict['num_v']
    old_groups = state_dict['raw_groups']

    if r <= 0:
        return structure
    if r >= num_v:
        new_groups = {group_name: {} for group_name in old_groups.keys()}
        return Hypergraph.from_state_dict(
            {"num_v": num_v, "raw_groups": new_groups}
        )

    nodes_to_drop = set(random.sample(range(num_v), r))
    new_groups = {}
    for group_name, hyperedge_dict in old_groups.items():
        new_hyperedge_dict = {}
        for key, value in hyperedge_dict.items():
            new_src = tuple(v for v in key[0] if v not in nodes_to_drop)
            new_dst = tuple(v for v in key[1] if v not in nodes_to_drop)
            if len(new_src) > 0 and len(new_dst) > 0:
                new_key = (new_src, new_dst)
                if new_key in new_hyperedge_dict:
                    new_hyperedge_dict[new_key] = structure._merge_hyperedges(
                        new_hyperedge_dict[new_key], value, op="mean"
                    )
                else:
                    new_hyperedge_dict[new_key] = value
        new_groups[group_name] = new_hyperedge_dict
    return Hypergraph.from_state_dict({
        "num_v": num_v,
        "raw_groups": new_groups
    })


def drop_nodes_by_prob(structure: Hypergraph, p: float) -> Hypergraph:
    """Randomly remove each node from all hyperedges independently with probability ``p``.

    Used by the ``p_mode == "p"`` (probability-based) smoothing distribution.
    Hyperedges that become empty after node removal are discarded.
    """
    if p <= 0:
        return structure
    state_dict = structure.state_dict
    num_v = state_dict['num_v']
    old_groups = state_dict['raw_groups']
    if p >= 1:
        new_groups = {group_name: {} for group_name in old_groups.keys()}
        return Hypergraph.from_state_dict(
            {"num_v": num_v, "raw_groups": new_groups}
        )

    nodes_to_drop = {v for v in range(num_v) if random.random() < p}
    new_groups = {}
    for group_name, hyperedge_dict in old_groups.items():
        new_hyperedge_dict = {}
        for key, value in hyperedge_dict.items():
            new_src = tuple(v for v in key[0] if v not in nodes_to_drop)
            new_dst = tuple(v for v in key[1] if v not in nodes_to_drop)
            if len(new_src) > 0 and len(new_dst) > 0:
                new_key = (new_src, new_dst)
                if new_key in new_hyperedge_dict:
                    new_hyperedge_dict[new_key] = structure._merge_hyperedges(
                        new_hyperedge_dict[new_key], value, op="mean"
                    )
                else:
                    new_hyperedge_dict[new_key] = value
        new_groups[group_name] = new_hyperedge_dict
    return Hypergraph.from_state_dict({
        "num_v": num_v,
        "raw_groups": new_groups
    })

def count_arr(predictions, nclass):
    nodes_n=predictions.shape[0]
    counts = np.zeros((nodes_n,nclass), dtype=int)
    for n,idx in enumerate(predictions):
        counts[n,idx] += 1
    return counts

#def listSubset(A_list, index_list):
    '''take out the elements of a list (A_list) by a index list (index_list)'''
#    return [A_list[i] for i in index_list]

def listSubset(A_list, index_list):
    """Take out elements from a list by integer indices or a boolean mask."""
    if hasattr(index_list, "tolist"):
        index_list = index_list.tolist()

    if len(index_list) == 0:
        return []

    first = index_list[0]

    if isinstance(first, (bool, np.bool_)):
        if len(index_list) != len(A_list):
            raise ValueError(
                f"Boolean mask length ({len(index_list)}) must match list length ({len(A_list)})."
            )
        return [item for item, keep in zip(A_list, index_list) if keep]

    return [A_list[i] for i in index_list]

