import torch

from .wan_changes import inject_link_failures_by_zero_capacity
from .utils.useful_functions import get_capacities_from_graph, mask_invalid_paths


def compute_mlus(
    x,
    tm,
    topology,
    paths_to_edges,
    commodities_to_paths,
    add_failures=False,
    num_failures=1,
    scale=1.0,
):
    """Compute Maximum Link Utilization (MLU) for each sample in a batch.

    Args:
        x: Path split ratios of shape [B, num_paths_total].
        tm: Traffic matrices of shape [B, num_commodities].
        topology: NetworkX graph with edge capacity attributes.
        paths_to_edges: Sparse/dense incidence matrix [num_paths_total, num_edges].
        commodities_to_paths: Sparse/dense incidence matrix [num_commodities, num_paths_total].
        add_failures (bool): Whether to simulate random link failures per sample.
        num_failures (int): Number of failed directed links when add_failures is True.
        scale (float): Normalization scale factor for link capacities.

    Returns:
        list[float]: MLU value for each sample in the batch.
    """
    mlus = []
    B, _ = tm.shape

    if not add_failures:
        capacity = torch.tensor(get_capacities_from_graph(topology)) / scale
        capacity = capacity.float().unsqueeze(-1).to(tm.device)
        c_2_p = commodities_to_paths

    for i in range(B):
        if add_failures:
            new_topology, _ = inject_link_failures_by_zero_capacity(
                topology.copy(), num_failures, seed=i
            )
            capacity = torch.tensor(get_capacities_from_graph(new_topology)) / scale
            c_2_p = mask_invalid_paths(
                commodities_to_paths, paths_to_edges, capacity.to(tm.device)
            )
            capacity = capacity.float().unsqueeze(-1).to(tm.device)
            capacity[capacity == 0] = 1e-2 / scale

        split_ratios = torch.transpose(x[[i]], 0, 1)  # [num_paths_total, 1]
        true_tm = tm[[i]]  # [1, num_commodities]

        # Redistribute flow proportionally over valid surviving candidate paths
        commodity_total_weight = c_2_p.matmul(split_ratios).clamp_min(1e-8)
        paths_over_total = c_2_p.transpose(0, 1).matmul(1.0 / commodity_total_weight)
        split_ratios = split_ratios.mul(paths_over_total)

        tmp_demand_on_paths = c_2_p.transpose(0, 1).matmul(true_tm.transpose(0, 1))
        demand_on_paths = tmp_demand_on_paths.mul(split_ratios)
        flow_on_edges = paths_to_edges.transpose(0, 1).matmul(demand_on_paths)
        congestion = flow_on_edges[capacity != 0].divide(capacity[capacity != 0])
        max_cong = torch.max(congestion.flatten(), dim=0).values

        mlus.append(max_cong.item())

    return mlus
