"""Identity-graph features over a rolling 30-day bipartite graph.

Nodes are ``card``, ``device``, ``email account`` and ``ip``; an edge exists
when a transaction ties two of them together.  The emitted features are
component size, component fraud rate and two-hop neighbour count.

Point-in-time rule
------------------
The snapshot for UTC day *D* is built from transactions in ``[D - 30d, D)``
only, and its fraud counts use only chargebacks that had **landed** before *D*
(``label_available_ts < D``).  Serving reads the published snapshot for the
current day; edges created during the day are staged and applied at the next
rebuild.  An incremental intraday graph would make the online value depend on
arrival order and silently diverge from the offline one -- so it is not used.

Hub suppression
---------------
Entity nodes with degree above ``hub_degree_cap`` are dropped before component
labelling.  Without it a shared NAT IP block merges half the portfolio into one
component and the feature becomes noise.  Both engines apply it identically.

Two engines exist on purpose: ``networkx`` is the readable reference used in
tests, ``UnionFind`` is the incremental structure the online publisher
maintains.  ``tests/test_graph_features.py`` asserts they agree.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

CARD_PREFIX = "c:"
DEVICE_PREFIX = "d:"
EMAIL_PREFIX = "e:"
IP_PREFIX = "i:"


@dataclass(frozen=True)
class NodeStats:
    component_size: int
    component_fraud_rate: float
    two_hop_count: int


DEFAULT_STATS = NodeStats(component_size=1, component_fraud_rate=0.0, two_hop_count=0)


class UnionFind:
    """Union-find with path compression and union by size."""

    __slots__ = ("parent", "size")

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}

    def find(self, node: str) -> str:
        parent = self.parent
        if node not in parent:
            parent[node] = node
            self.size[node] = 1
            return node
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:  # path compression
            parent[node], node = root, parent[node]
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]

    def component_size(self, node: str) -> int:
        return self.size[self.find(node)]


def transaction_edges(
    card_ids: Sequence[str],
    device_ids: Sequence[str],
    email_ids: Sequence[str],
    ips: Sequence[str],
) -> set[tuple[str, str]]:
    """Deduplicated edge set for a window of transactions."""
    edges: set[tuple[str, str]] = set()
    for card, device, email, ip in zip(card_ids, device_ids, email_ids, ips, strict=True):
        card_node = CARD_PREFIX + card
        edges.add((card_node, DEVICE_PREFIX + device))
        edges.add((card_node, EMAIL_PREFIX + email))
        edges.add((card_node, IP_PREFIX + ip))
    return edges


def build_adjacency(edges: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    return dict(adjacency)


def suppress_hubs(
    edges: Iterable[tuple[str, str]], hub_degree_cap: int
) -> tuple[list[tuple[str, str]], set[str]]:
    """Drop edges touching an over-connected entity node."""
    degree: dict[str, int] = defaultdict(int)
    edge_list = list(edges)
    for _, entity in edge_list:
        degree[entity] += 1
    hubs = {node for node, count in degree.items() if count > hub_degree_cap}
    if not hubs:
        return edge_list, hubs
    return [edge for edge in edge_list if edge[1] not in hubs], hubs


def _labels_unionfind(edges: Iterable[tuple[str, str]]) -> tuple[dict[str, str], dict[str, int]]:
    union_find = UnionFind()
    for left, right in edges:
        union_find.union(left, right)
    labels = {node: union_find.find(node) for node in list(union_find.parent)}
    sizes = {root: union_find.size[root] for root in set(labels.values())}
    return labels, sizes


def _labels_networkx(edges: Iterable[tuple[str, str]]) -> tuple[dict[str, str], dict[str, int]]:
    import networkx as nx

    graph = nx.Graph()
    graph.add_edges_from(edges)
    labels: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for component in nx.connected_components(graph):
        root = min(component)  # deterministic representative
        sizes[root] = len(component)
        for node in component:
            labels[node] = root
    return labels, sizes


def two_hop_count(node: str, adjacency: Mapping[str, set[str]], cap: int) -> int:
    """Distinct cards reachable from ``node`` in exactly two hops."""
    seen: set[str] = set()
    for neighbour in adjacency.get(node, ()):  # device / email / ip
        for peer in adjacency.get(neighbour, ()):  # cards sharing that entity
            if peer != node:
                seen.add(peer)
                if len(seen) >= cap:
                    return cap
    return len(seen)


def build_snapshot(
    edges: Iterable[tuple[str, str]],
    card_txn_counts: Mapping[str, int],
    card_fraud_counts: Mapping[str, int],
    cards_of_interest: Iterable[str] | None = None,
    two_hop_cap: int = 5000,
    hub_degree_cap: int = 50,
    engine: str = "unionfind",
) -> dict[str, NodeStats]:
    """Per-card statistics for one snapshot.

    ``card_txn_counts`` / ``card_fraud_counts`` are window counts keyed by raw
    card id; the fraud counts must already be restricted to landed chargebacks.
    ``cards_of_interest`` limits the (more expensive) two-hop computation to the
    cards that actually transact on the snapshot day.
    """
    kept_edges, _ = suppress_hubs(edges, hub_degree_cap)
    labels, sizes = (
        _labels_networkx(kept_edges) if engine == "networkx" else _labels_unionfind(kept_edges)
    )
    adjacency = build_adjacency(kept_edges)

    component_txns: dict[str, int] = defaultdict(int)
    component_frauds: dict[str, int] = defaultdict(int)
    for card, count in card_txn_counts.items():
        root = labels.get(CARD_PREFIX + card)
        if root is None:
            continue
        component_txns[root] += count
        component_frauds[root] += card_fraud_counts.get(card, 0)

    targets = (
        list(cards_of_interest)
        if cards_of_interest is not None
        else [node[len(CARD_PREFIX) :] for node in labels if node.startswith(CARD_PREFIX)]
    )

    stats: dict[str, NodeStats] = {}
    for card in targets:
        node = CARD_PREFIX + card
        root = labels.get(node)
        if root is None:
            stats[card] = DEFAULT_STATS
            continue
        total = component_txns[root]
        stats[card] = NodeStats(
            component_size=sizes[root],
            component_fraud_rate=(component_frauds[root] / total) if total else 0.0,
            two_hop_count=two_hop_count(node, adjacency, two_hop_cap),
        )
    return stats
