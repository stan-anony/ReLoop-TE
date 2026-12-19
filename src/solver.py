import os
import csv
import json
import time
import random
import torch
import numpy as np

from .objective import compute_mlus
from .utils.early_stopping import EarlyStopping
from .utils.useful_functions import get_capacities_from_graph, mask_invalid_paths


class ReLoopTESolver:
    """Training, validation, and failure-aware evaluation solver for ReLoop-TE."""

    def __init__(
        self,
        args,
        model,
        topology,
        accelerator,
        train_loader,
        valid_loader,
        commodities_to_paths,
        paths_to_edges,
        optimizer,
        tunnels,
    ):
        self.args = args
        self.model = model
        self.topology = topology
        self.optimizer = optimizer
        self.accelerator = accelerator
        self.train_loader = train_loader
        self.valid_loader = valid_loader

        self.paths_to_edges = paths_to_edges.to(accelerator.device)
        self.commodities_to_paths = commodities_to_paths.to(accelerator.device)
        self.early_stopping = EarlyStopping(accelerator, args.patience, verbose=True)

        self.edge_index = train_loader.dataset.get_edge_index().to(accelerator.device)
        self.node_features = train_loader.dataset.get_node_features().float().to(accelerator.device)
        self.capacities = train_loader.dataset.capacities.float().to(accelerator.device)
        self.edge_ids_per_path = train_loader.dataset.get_padded_edge_ids_per_path(tunnels).to(accelerator.device)
        self.mandatory_edges = train_loader.dataset.find_mandatory_edges(tunnels)

        self.num_refine_iters = getattr(args, 'num_refine_iters', 2)
        self._epoch_log = []

        # Optional dedicated RNG for random link-failure sampling so training seed
        # behavior stays isolated from evaluation failure sampling.
        fs = int(getattr(args, 'failure_seed', -1))
        self._failure_rng = random.Random(fs) if fs >= 0 else None

    def adapt(self, save_path=None, auto_fail=False):
        """Train ReLoop-TE with direct MLU optimization and early stopping."""
        save_path = save_path if save_path else self.args.checkpoint_path
        os.makedirs(save_path, exist_ok=True)

        time_now = time.time()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            self.model.train()
            epoch_time = time.time()
            train_losses, valid_losses = [], []
            train_steps = len(self.train_loader)

            for i, (tms, preds) in enumerate(self.train_loader):
                iter_count += 1
                self.optimizer.zero_grad()

                tms = tms.float().to(self.accelerator.device)
                preds = preds.float().to(self.accelerator.device)

                topology = self.topology.copy()
                capacities = self.capacities
                node_features = self.node_features

                # Synchronize stochastic failure injection across DDP ranks.
                decision = torch.zeros(1, device=self.accelerator.device)
                if self.accelerator.is_main_process:
                    decision[0] = float(torch.randint(0, 10, (1,)).item()) / 10.0
                if self.accelerator.num_processes > 1:
                    torch.distributed.broadcast(decision, src=0)
                if auto_fail and decision[0].item() < 0.1:
                    node_features, topology, capacities = self.add_failures()

                if self.num_refine_iters > 1:
                    outs = self.model(
                        tms, node_features, self.edge_index, capacities,
                        topology, None, self.edge_ids_per_path,
                        return_all_iters=True,
                        paths_to_edges=self.paths_to_edges,
                        commodities_to_paths=self.commodities_to_paths,
                    )
                    # Supervise only the final refined split ratios x^(K).
                    split_ratios = outs[-1]
                else:
                    split_ratios = self.model(
                        tms, node_features, self.edge_index, capacities,
                        topology, None, self.edge_ids_per_path,
                        paths_to_edges=self.paths_to_edges,
                        commodities_to_paths=self.commodities_to_paths,
                    )

                loss = self.loss(split_ratios, preds, topology, train=True)
                train_losses.append(loss.item())

                if (i + 1) % 50 == 0:
                    self.accelerator.print(
                        f"\titers: {i + 1}, epoch: {epoch + 1} | normalized loss: {loss.item():.7f}"
                    )
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    self.accelerator.print(f"\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s")
                    iter_count = 0
                    time_now = time.time()

                # Guard against rare NaN/Inf batches across all DDP ranks.
                bad = bool(torch.isnan(loss).item() or torch.isinf(loss).item())
                if self.accelerator.num_processes > 1:
                    bad_t = torch.tensor(int(bad), device=self.accelerator.device)
                    torch.distributed.all_reduce(bad_t, op=torch.distributed.ReduceOp.MAX)
                    bad = bool(bad_t.item())
                if not bad:
                    self.accelerator.backward(loss)
                    self.optimizer.step()
                else:
                    self.accelerator.print(
                        f"\t[warn] iter {i + 1} epoch {epoch + 1}: loss={loss.item()} skipped (nan/inf)"
                    )
                    self.optimizer.zero_grad(set_to_none=True)

            epoch_cost = time.time() - epoch_time
            self.accelerator.print(f"Epoch: {epoch + 1} cost time: {epoch_cost:.2f}s")

            # Validation
            self.model.eval()
            with torch.no_grad():
                for tms, preds in self.valid_loader:
                    tms = tms.float().to(self.accelerator.device)
                    preds = preds.float().to(self.accelerator.device)

                    split_ratios = self.model(
                        tms, self.node_features, self.edge_index, self.capacities,
                        self.topology, None, self.edge_ids_per_path,
                        paths_to_edges=self.paths_to_edges,
                        commodities_to_paths=self.commodities_to_paths,
                    )
                    mlus = compute_mlus(
                        split_ratios, preds, self.topology,
                        self.paths_to_edges, self.commodities_to_paths,
                        scale=self.valid_loader.dataset.scale,
                    )
                    valid_losses += mlus

            valid_loss = float(np.average(valid_losses))
            train_loss = float(np.average(train_losses))

            # Reduce validation/train metrics across ranks so EarlyStopping makes
            # identical decisions on every process.
            if self.accelerator.num_processes > 1:
                vl = torch.tensor(valid_loss, device=self.accelerator.device)
                tl = torch.tensor(train_loss, device=self.accelerator.device)
                torch.distributed.all_reduce(vl, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(tl, op=torch.distributed.ReduceOp.SUM)
                valid_loss = (vl / self.accelerator.num_processes).item()
                train_loss = (tl / self.accelerator.num_processes).item()

            self.accelerator.print(
                f"Epoch: {epoch + 1} | Train Loss: {train_loss:.7f}, Valid MLU: {valid_loss:.7f}"
            )

            if self.accelerator.is_main_process:
                self._epoch_log.append({
                    'epoch': epoch + 1,
                    'train_loss': train_loss,
                    'valid_mlu': valid_loss,
                    'epoch_time_s': float(epoch_cost),
                })

            should_save = self.early_stopping(valid_loss, self.model, save_path)
            if self.accelerator.num_processes > 1:
                flags = torch.tensor(
                    [int(should_save), int(self.early_stopping.early_stop)],
                    dtype=torch.int32,
                    device=self.accelerator.device,
                )
                torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
                should_save = bool(flags[0].item())
                self.early_stopping.early_stop = bool(flags[1].item())

            if should_save:
                self.early_stopping.save_checkpoint(valid_loss, self.model, save_path)

            self.accelerator.wait_for_everyone()
            if self.early_stopping.early_stop:
                self.accelerator.print("Early stopping")
                break

        if self.accelerator.is_main_process and self._epoch_log:
            log_path = os.path.join(save_path, 'train_log.csv')
            with open(log_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(self._epoch_log[0].keys()))
                writer.writeheader()
                writer.writerows(self._epoch_log)
            self.accelerator.print(f"[solver] training log written to {log_path}")

    @torch.no_grad()
    def test(
        self,
        test_loader,
        add_failures=False,
        num_failures=1,
        result_path=None,
        scenario='normal',
        seed_idx=0,
        test_csv_indices=None,
        failure_plan=None,
        failure_plan_per_tm=None,
    ):
        """Evaluate ReLoop-TE on the test split under normal or link-failure settings."""
        self.model.eval()
        results = []
        local_split_ratios = []
        local_online_times = []
        local_meta = []
        local_pos = []

        world = max(1, self.accelerator.num_processes)
        rank = self.accelerator.process_index
        num_samples = len(test_loader.dataset)
        if test_csv_indices is None:
            test_csv_indices = getattr(test_loader.dataset, 'tm_csv_indices', range(num_samples))
        csv_indices = np.asarray(test_csv_indices, dtype=np.int64)[:num_samples]
        if len(csv_indices) != num_samples:
            raise ValueError('Missing test TM indices')
        if add_failures and failure_plan_per_tm:
            missing = set(csv_indices) - failure_plan_per_tm.keys()
            if missing:
                raise ValueError(f'Missing failure plan for test TM {min(missing)}')

        # Global fixed failure plan (e.g., critical-link failures shared across all test TMs).
        plan_topology = None
        plan_capacities = None
        plan_node_features = None
        plan_failed_edges = []
        num_extra_random = 0
        if add_failures and failure_plan:
            topo = self.topology.copy()
            for ent in failure_plan:
                u, v = int(ent['u']), int(ent['v'])
                if topo.has_edge(u, v):
                    topo[u][v]['capacity'] = 0
                if topo.has_edge(v, u):
                    topo[v][u]['capacity'] = 0
            caps = [float(d['capacity']) for _, _, d in topo.edges(data=True)]
            nf = self.train_loader.dataset.get_node_features().float()
            caps = self.train_loader.dataset.normalize(torch.tensor(caps))
            plan_topology = topo
            plan_capacities = caps.to(self.accelerator.device)
            plan_node_features = nf.to(self.accelerator.device)
            plan_failed_edges = [
                {'u': int(u), 'v': int(v)}
                for u, v, d in topo.edges(data=True)
                if float(d.get('capacity', 0)) == 0.0
            ]
            num_extra_random = max(0, int(num_failures) - len(failure_plan))
            self.accelerator.print(
                f"[solver.test] using fixed failure plan: {plan_failed_edges} "
                f"(+{num_extra_random} extra random failure(s) per batch)"
            )

        for tms, preds in test_loader:
            tms = tms.float().to(self.accelerator.device)
            preds = preds.float().to(self.accelerator.device)
            # Accelerate shards the sequential test loader in contiguous batches.
            batch_start = len(local_pos) * world + rank * tms.shape[0]

            # Per-TM directed link-failure plan branch (random 1-/2-link failures).
            if add_failures and failure_plan_per_tm:
                B_here = int(tms.shape[0])
                for k in range(B_here):
                    global_pos = batch_start + k
                    is_padding = global_pos >= num_samples
                    tm_idx_lookup = int(csv_indices[global_pos % num_samples])
                    tm_plan = failure_plan_per_tm[tm_idx_lookup]

                    topo_k = self.topology.copy()
                    for ent in tm_plan:
                        u, v = int(ent['u']), int(ent['v'])
                        if topo_k.has_edge(u, v):
                            topo_k[u][v]['capacity'] = 0
                    caps_k = [float(d['capacity']) for _, _, d in topo_k.edges(data=True)]
                    caps_k = self.train_loader.dataset.normalize(torch.tensor(caps_k)).to(
                        self.accelerator.device
                    )
                    failed_edges_k = [
                        {'u': int(u), 'v': int(v)}
                        for u, v, d in topo_k.edges(data=True)
                        if float(d.get('capacity', 0)) == 0.0
                    ]

                    tms_k = tms[k:k + 1]
                    preds_k = preds[k:k + 1]

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.time()
                    if self.num_refine_iters > 1:
                        outs_k = self.model(
                            tms_k, self.node_features, self.edge_index, caps_k,
                            topo_k, None, self.edge_ids_per_path,
                            return_all_iters=True,
                            paths_to_edges=self.paths_to_edges,
                            commodities_to_paths=self.commodities_to_paths,
                        )
                        split_ratios_k = outs_k[-1]
                    else:
                        split_ratios_k = self.model(
                            tms_k, self.node_features, self.edge_index, caps_k,
                            topo_k, None, self.edge_ids_per_path,
                            paths_to_edges=self.paths_to_edges,
                            commodities_to_paths=self.commodities_to_paths,
                        )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    per_sample_time = time.time() - t0

                    results += self.loss(split_ratios_k, preds_k, topo_k, train=False)
                    sr_cpu_k = split_ratios_k.detach().to(torch.float32).cpu().numpy()
                    local_split_ratios.append(sr_cpu_k[0])
                    local_online_times.append(float(per_sample_time))
                    local_pos.append(int(global_pos))
                    local_meta.append({
                        'seed': int(seed_idx),
                        'rank': int(rank),
                        'rank_pos': int(len(local_pos) - 1),
                        'global_pos_guess': int(global_pos),
                        'scenario': str(scenario),
                        'failed_edges': failed_edges_k,
                        'plan_tm_index': int(tm_idx_lookup),
                        'is_padding': bool(is_padding),
                    })
                continue

            if add_failures:
                if failure_plan:
                    if num_extra_random > 0:
                        topo = plan_topology.copy()
                        plan_set = set()
                        for ent in plan_failed_edges:
                            u, v = int(ent['u']), int(ent['v'])
                            plan_set.add((u, v))
                            plan_set.add((v, u))
                        cand_edges = [
                            (u, v) for u, v, d in topo.edges(data=True)
                            if float(d.get('capacity', 0)) != 0.0
                            and (u, v) not in plan_set
                            and (u, v) not in self.mandatory_edges
                            and (v, u) not in self.mandatory_edges
                        ]
                        chosen_idx = torch.zeros(
                            num_extra_random, dtype=torch.long, device=self.accelerator.device
                        )
                        rng_extra = self._failure_rng if self._failure_rng is not None else random
                        if self.accelerator.is_main_process and len(cand_edges) >= num_extra_random:
                            cand = rng_extra.sample(range(len(cand_edges)), num_extra_random)
                            chosen_idx = torch.tensor(
                                cand, dtype=torch.long, device=self.accelerator.device
                            )
                        if self.accelerator.num_processes > 1:
                            torch.distributed.broadcast(chosen_idx, src=0)
                        for u, v in [cand_edges[k] for k in chosen_idx.tolist()]:
                            if topo.has_edge(u, v):
                                topo[u][v]['capacity'] = 0
                            if topo.has_edge(v, u):
                                topo[v][u]['capacity'] = 0
                        caps = [float(d['capacity']) for _, _, d in topo.edges(data=True)]
                        caps = self.train_loader.dataset.normalize(torch.tensor(caps))
                        node_features = plan_node_features
                        topology = topo
                        capacities = caps.to(self.accelerator.device)
                        failed_edges = [
                            {'u': int(u), 'v': int(v)}
                            for u, v, d in topo.edges(data=True)
                            if float(d.get('capacity', 0)) == 0.0
                        ]
                    else:
                        node_features = plan_node_features
                        topology = plan_topology
                        capacities = plan_capacities
                        failed_edges = list(plan_failed_edges)
                else:
                    node_features, topology, capacities = self.add_failures(num_failures)
                    failed_edges = [
                        {'u': int(u), 'v': int(v)}
                        for u, v, d in topology.edges(data=True)
                        if float(d.get('capacity', 0)) == 0.0
                    ]
            else:
                topology = self.topology
                capacities = self.capacities
                node_features = self.node_features
                failed_edges = []

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            if self.num_refine_iters > 1:
                outs = self.model(
                    tms, node_features, self.edge_index, capacities,
                    topology, None, self.edge_ids_per_path,
                    return_all_iters=True,
                    paths_to_edges=self.paths_to_edges,
                    commodities_to_paths=self.commodities_to_paths,
                )
                split_ratios = outs[-1]
            else:
                split_ratios = self.model(
                    tms, node_features, self.edge_index, capacities,
                    topology, None, self.edge_ids_per_path,
                    paths_to_edges=self.paths_to_edges,
                    commodities_to_paths=self.commodities_to_paths,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.time() - t0
            B = int(split_ratios.shape[0])
            per_sample_time = elapsed / max(B, 1)

            results += self.loss(split_ratios, preds, topology, train=False)

            sr_cpu = split_ratios.detach().to(torch.float32).cpu().numpy()
            for k in range(B):
                local_split_ratios.append(sr_cpu[k])
                local_online_times.append(float(per_sample_time))
                global_pos = batch_start + k
                local_pos.append(int(global_pos))
                meta = {
                    'seed': int(seed_idx),
                    'rank': int(rank),
                    'rank_pos': int(len(local_pos) - 1),
                    'global_pos_guess': int(global_pos),
                    'scenario': str(scenario),
                }
                if failed_edges:
                    meta['failed_edges'] = failed_edges
                local_meta.append(meta)

        local_tensor = torch.tensor(results, dtype=torch.float32, device=self.accelerator.device)
        # Gather whole shards, then remove Accelerate's tail padding once, in TM order.
        gathered = self.accelerator.gather(local_tensor)
        pos_local = torch.tensor(local_pos, dtype=torch.long, device=self.accelerator.device)
        pos_np = self.accelerator.gather(pos_local).cpu().numpy()
        order = np.argsort(pos_np, kind='stable')[:num_samples]
        if not np.array_equal(pos_np[order], np.arange(num_samples)):
            raise RuntimeError('Incomplete or duplicate test sample positions')
        results = gathered.cpu().numpy()[order].tolist()

        if result_path is not None and self.accelerator.is_main_process:
            os.makedirs(result_path, exist_ok=True)

        if result_path is not None:
            if local_split_ratios:
                sr_local = np.stack(local_split_ratios, axis=0)
            else:
                sr_local = np.zeros((0,), dtype=np.float32)
            ot_local = np.array(local_online_times, dtype=np.float32)

            sr_gather = self.accelerator.gather(
                torch.from_numpy(sr_local).to(self.accelerator.device).float()
            )
            ot_gather = self.accelerator.gather(
                torch.from_numpy(ot_local).to(self.accelerator.device).float()
            )

            if self.accelerator.num_processes > 1:
                meta_buckets = [None] * self.accelerator.num_processes
                torch.distributed.all_gather_object(meta_buckets, local_meta)
            else:
                meta_buckets = [local_meta]

            if self.accelerator.is_main_process:
                sr_np = sr_gather.cpu().numpy()[order]
                ot_np = ot_gather.cpu().numpy()[order]
                flat_meta = [m for bucket in meta_buckets for m in bucket]
                flat_meta_sorted = [flat_meta[i] for i in order]
                for j, m in enumerate(flat_meta_sorted):
                    m['tm_pos'] = j
                    m['tm_index'] = int(csv_indices[j])

                np.save(
                    os.path.join(result_path, 'mlu_results.npy'),
                    np.array(results, dtype=np.float64).reshape(1, -1),
                )
                np.save(
                    os.path.join(result_path, 'split_ratios.npy'),
                    sr_np.astype(np.float32).reshape(1, sr_np.shape[0], -1),
                )
                np.save(
                    os.path.join(result_path, 'online_times.npy'),
                    ot_np.astype(np.float64).reshape(1, -1),
                )
                np.save(os.path.join(result_path, 'test_tm_indices.npy'), csv_indices)
                with open(os.path.join(result_path, 'scenario_metadata.jsonl'), 'w') as f:
                    for m in flat_meta_sorted:
                        f.write(json.dumps(m) + '\n')

        self.accelerator.print('Average MLU:', np.average(results))
        return results

    def add_failures(self, num_failures=1):
        """Sample non-mandatory directed link failures synchronized across DDP ranks."""
        topology = self.topology.copy()
        edges = list(topology.edges())

        chosen_idx = torch.zeros(num_failures, dtype=torch.long, device=self.accelerator.device)
        rng = self._failure_rng if self._failure_rng is not None else random
        if self.accelerator.is_main_process:
            for _ in range(1000):
                cand = rng.sample(range(len(edges)), num_failures)
                cand_edges = [edges[k] for k in cand]
                if not any(
                    (e in self.mandatory_edges or (e[1], e[0]) in self.mandatory_edges)
                    for e in cand_edges
                ):
                    chosen_idx = torch.tensor(cand, dtype=torch.long, device=self.accelerator.device)
                    break
        if self.accelerator.num_processes > 1:
            torch.distributed.broadcast(chosen_idx, src=0)

        for u, v in [edges[k] for k in chosen_idx.tolist()]:
            topology[u][v]['capacity'] = 0

        capacities = [float(data['capacity']) for _, _, data in topology.edges(data=True)]
        node_features = self.train_loader.dataset.get_node_features().float()
        capacities = self.train_loader.dataset.normalize(torch.tensor(capacities))
        return node_features.to(self.accelerator.device), topology, capacities.to(self.accelerator.device)

    def loss(self, x, targets, topology, train=True):
        """Compute direct differentiable MLU loss (or scalar MLU list during eval)."""
        losses = []
        B, _ = targets.shape
        device = targets.device
        scale = self.train_loader.dataset.scale
        capacities = torch.tensor(get_capacities_from_graph(topology), device=device) / scale
        commodities_to_paths = mask_invalid_paths(self.commodities_to_paths, self.paths_to_edges, capacities)
        capacities = capacities.float().unsqueeze(-1)

        for i in range(B):
            split_ratios = torch.transpose(x[[i]], 0, 1)
            current_tm = targets[[i]]

            commodity_total_weight = commodities_to_paths.matmul(split_ratios).clamp_min(1e-8)
            paths_over_total = commodities_to_paths.transpose(0, 1).matmul(1.0 / commodity_total_weight)
            split_ratios = split_ratios.mul(paths_over_total)

            tmp_demand_on_paths = commodities_to_paths.transpose(0, 1).matmul(current_tm.transpose(0, 1))
            demand_on_paths = tmp_demand_on_paths.mul(split_ratios)
            flow_on_edges = self.paths_to_edges.transpose(0, 1).matmul(demand_on_paths)
            congestion = flow_on_edges[capacities != 0].divide(capacities[capacities != 0])
            max_cong = torch.max(congestion.flatten(), dim=0).values

            if train:
                loss_val = 1.0 - max_cong if max_cong.item() == 0.0 else max_cong / max_cong.item()
                losses.append(loss_val)
            else:
                losses.append(max_cong.item())

        if train:
            return sum(losses) / len(losses)
        return losses

    @torch.no_grad()
    def load_checkpoint(self, path):
        """Load trainable model weights from <path>/checkpoint.pt."""
        state = torch.load(
            os.path.join(path, 'checkpoint.pt'),
            map_location='cpu', weights_only=True,
        )
        # Legacy DDP checkpoints have one outer prefix. Keep DtypeAlignWrapper.module intact.
        weights = {key.removeprefix('module.'): value for key, value in state.items()}
        model = self.accelerator.unwrap_model(self.model)
        params = {name: p for name, p in model.named_parameters() if p.requires_grad}
        missing = params.keys() - weights.keys()
        unexpected = weights.keys() - params.keys()
        if missing or unexpected or len(weights) != len(state):
            raise RuntimeError(
                f'Incompatible trainable checkpoint: missing={sorted(missing)}, '
                f'unexpected={sorted(unexpected)}, duplicate keys={len(weights) != len(state)}'
            )
        for name, param in params.items():
            if weights[name].shape != param.shape:
                raise RuntimeError(f'Checkpoint shape mismatch for {name}: {weights[name].shape} vs {param.shape}')
        for name, param in params.items():
            param.copy_(weights[name])


# Backward-compatible alias
LmteSolver = ReLoopTESolver
