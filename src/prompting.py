import torch


def get_failed_link_ids(topology):
    """Identify directed links in the topology that have failed (capacity == 0)."""
    links = []
    for u, v, data in topology.edges(data=True):
        if float(data['capacity']) == 0.0:
            links.append((u, v))
    return links


def compute_overall_trend(histories):
    """Compute the overall traffic trend (+1 upward, -1 downward) per sample."""
    trends = histories.diff(dim=1).sum(dim=1)  # [B, num_pairs]
    num_positive = (trends > 0).sum(dim=1)
    num_pairs = trends.size(1)
    return torch.where(
        num_positive > (num_pairs / 2),
        torch.ones_like(num_positive, dtype=torch.float),
        -torch.ones_like(num_positive, dtype=torch.float),
    )


def collect_topk_demand_pairs(histories, num_nodes, top_k=3):
    """Return the top-k heaviest OD pairs at the latest observed TM per sample."""
    B, _, _ = histories.shape
    last = histories[:, -1, :]  # [B, N*(N-1)]
    full = torch.zeros(B, num_nodes, num_nodes, device=histories.device, dtype=histories.dtype)
    diag_mask = torch.ones(num_nodes, num_nodes, dtype=torch.bool, device=histories.device)
    diag_mask.fill_diagonal_(False)
    full[:, diag_mask] = last

    flat = full.reshape(B, -1)
    vals, idxs = torch.topk(flat, k=min(top_k, num_nodes * num_nodes - num_nodes), dim=1)
    out = []
    for b in range(B):
        pairs = []
        for k in range(vals.shape[1]):
            i = int(idxs[b, k].item())
            src, dst = i // num_nodes, i % num_nodes
            pairs.append((src, dst, float(vals[b, k].item())))
        out.append(pairs)
    return out


def get_bottleneck_link_ids(topology, k=3):
    """Return the k active links with the smallest non-zero capacity."""
    edges = []
    for u, v, data in topology.edges(data=True):
        c = float(data['capacity'])
        if c > 0:
            edges.append((u, v, c))
    edges.sort(key=lambda x: x[2])
    return edges[:k]


def prepare_prompts(
    topology,
    histories,
    num_paths=8,
    bursty=None,
    additional_info=None,
):
    """Build the structured ReLoop-TE prompt summarizing topology, traffic stats,
    top-3 demand OD pairs, 3 lowest-capacity links, failure state, and a
    three-stage decision scaffold.
    """
    B = histories.shape[0]
    failed_links = get_failed_link_ids(topology)
    num_nodes, num_links = len(topology.nodes()), len(topology.edges())
    overall_trend = compute_overall_trend(histories)

    min_values = torch.amin(histories, dim=[1, 2])
    max_values = torch.amax(histories, dim=[1, 2])
    mean_values = torch.mean(histories, dim=[1, 2])

    bursty = bursty if bursty is not None else torch.zeros_like(mean_values)

    top_pairs_per_sample = collect_topk_demand_pairs(histories, num_nodes, top_k=3)
    bottleneck_edges = get_bottleneck_link_ids(topology, k=3)
    bottleneck_str = ", ".join([f"({u},{v})" for u, v, _ in bottleneck_edges]) or "n/a"

    if len(failed_links) == 0:
        link_failures_prompt_ = "no link failures"
        affected_str = "none"
    else:
        link_failures_prompt_ = ", ".join(map(str, failed_links))
        failed_nodes = set()
        for u, v in failed_links:
            failed_nodes.update([u, v])
        affected_str = ",".join(str(n) for n in sorted(failed_nodes)) or "none"

    prompts = []
    for b in range(B):
        burst_token = "high" if bursty[b] != 0 else "low"
        top_pairs_str = "; ".join(
            [f"({s}->{d}):{v:.4f}" for (s, d, v) in top_pairs_per_sample[b]]
        )
        trend_str = "upward" if overall_trend[b] > 0 else "downward"

        prompt = (
            "<|start_prompt|>You are a WAN traffic engineer. "
            "Goal: produce path split ratios that minimise the maximum link "
            "utilisation (MLU). Reason step-by-step.\n"
            f"Network: {num_nodes} nodes, {num_links} edges, "
            f"{num_paths} candidate paths per OD pair.\n"
            f"Recent TM stats: min={float(min_values[b]):.4f}, "
            f"max={float(max_values[b]):.4f}, mean={float(mean_values[b]):.4f}, "
            f"trend={trend_str}.\n"
            "Step 1. Identify bottlenecks. "
            f"Top demand pairs: {top_pairs_str}. "
            f"Smallest-capacity edges: {bottleneck_str}.\n"
            "Step 2. Reason about disturbances. "
            f"Failed links: {link_failures_prompt_}. "
            f"OD pairs that may be affected by failures: {affected_str}. "
            f"Burst probability: {burst_token}.\n"
            "Step 3. Decide robust split ratios that avoid the bottlenecks "
            "while keeping the routing close to the shortest tunnels."
            "<|end_prompt|>"
        )
        prompts.append(prompt)

    return prompts
