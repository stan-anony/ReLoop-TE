import os
import sys
import json
import datetime
import argparse
import torch
import numpy as np

from torch import optim
from accelerate import Accelerator, DistributedDataParallelKwargs

from src.model import ReLoopTEModel
from src.solver import ReLoopTESolver
from src.utils.set_seed import set_seed
from src.build_dataloader import build_dataloader
from src.utils.read_data import read_paths_from_file, read_graph_from_json
from src.utils.useful_functions import compute_ksp_paths, get_paths_to_edges, get_commodities_to_paths


def parse_args():
    """Parse command-line arguments for ReLoop-TE training and evaluation."""
    parser = argparse.ArgumentParser(description='ReLoop-TE: Closed-Loop LLM-Augmented WAN Traffic Engineering')

    # Reproducibility
    parser.add_argument('--seed', type=int, default=2025, help='Global random seed')
    parser.add_argument('--failure_seed', type=int, default=-1,
                        help='Dedicated seed for random link-failure sampling (-1 uses global --seed)')

    # Topology & dataset
    parser.add_argument('--topology', type=str, default='GEANT',
                        help='Topology name (e.g., Abilene, CERNET, GEANT, Nobel, Germany50)')
    parser.add_argument('--topology_filepath', type=str, default='./data/GEANT/topology.json',
                        help='Path to topology JSON file')
    parser.add_argument('--tm_filepath', type=str, default='./data/GEANT/GEANT.csv',
                        help='Path to traffic matrix CSV file')
    parser.add_argument('--num_paths', type=int, default=8,
                        help='Number of candidate paths per OD pair')
    parser.add_argument('--window_size', type=int, default=12,
                        help='Historical traffic matrix window length H')
    parser.add_argument('--scale', type=float, default=1e9,
                        help='Shared normalization scale for traffic demands and link capacities')

    # Training & optimization
    parser.add_argument('--is_training', type=int, default=1, help='1 to train+test, 0 for test-only')
    parser.add_argument('--num_itrs', type=int, default=3, help='Number of repeated runs')
    parser.add_argument('--train_epochs', type=int, default=60, help='Maximum training epochs')
    parser.add_argument('--patience', type=int, default=12, help='Early stopping patience')
    parser.add_argument('--batch_size', type=int, default=4, help='Training batch size per GPU')
    parser.add_argument('--eval_batch_size', type=int, default=1, help='Evaluation batch size per GPU')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Base learning rate (LoRA parameters use 0.5x of this rate)')
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints',
                        help='Directory for saving/loading checkpoints')

    # Model architecture & ReLoop-TE settings
    parser.add_argument('--llm_model', type=str, default='llama-8b',
                        choices=['llama-8b', 'llama-3b', 'llama-1b'],
                        help='Pretrained LLM backbone')
    parser.add_argument('--llm_dim', type=int, default=4096, help='LLM hidden dimension')
    parser.add_argument('--llm_layers', type=int, default=8, help='Number of leading LLM transformer blocks')
    parser.add_argument('--d_keys', type=int, default=32, help='Graph encoder / reprogramming key dimension')
    parser.add_argument('--d_model', type=int, default=32, help='Temporal / fused embedding dimension')
    parser.add_argument('--n_heads', type=int, default=4, help='Attention heads for graph & reprogramming modules')
    parser.add_argument('--num_gnn_layers', type=int, default=3, help='Number of graph message-passing layers')
    parser.add_argument('--num_rnn_layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--num_dnn_layers', type=int, default=4, help='Dense layers when --is-lightweight is set')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate for non-LoRA modules')
    parser.add_argument('--is-lightweight', dest='is_divide', action='store_true',
                        help='Use LightWeightHead instead of SoftMaxHead')

    parser.add_argument('--lora_r', type=int, default=16, help='LoRA rank r')
    parser.add_argument('--lora_alpha', type=int, default=32, help='LoRA scaling factor alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.1, help='LoRA input dropout')
    parser.add_argument('--num_refine_iters', type=int, default=2,
                        help='Closed-loop refinement rounds K')

    # Failure evaluation
    parser.add_argument('--auto_fail', type=int, default=0,
                        help='Randomly inject link failures during training (10%% of steps)')
    parser.add_argument('--add_failures', type=int, default=0, help='Evaluate under link failures')
    parser.add_argument('--num_failures', type=int, default=1, help='Number of failed directed links')
    parser.add_argument('--plan_dir', type=str, default='',
                        help='Directory containing scenario_metadata.jsonl failure plan')
    parser.add_argument('--plan_mode', type=str, default='per_tm', choices=['global', 'per_tm'],
                        help='global: shared failure plan; per_tm: per-TM directed failure plan')

    # Output organization
    parser.add_argument('--method', type=str, default='reloop_te', help='Method name for outputs/checkpoints')
    parser.add_argument('--scenario', type=str, default='normal',
                        help='Evaluation scenario label (e.g., normal, failure_random, failure_critical)')
    parser.add_argument('--exp_root', type=str, default='./results',
                        help='Root directory for experiment outputs')

    return parser.parse_args()


def load_failure_plans(plan_dir, plan_mode):
    """Load global or per-TM failure plans from <plan_dir>/scenario_metadata.jsonl."""
    failure_plan = None
    failure_plan_per_tm = None
    plan_path = os.path.join(plan_dir, 'scenario_metadata.jsonl')
    if not os.path.isfile(plan_path):
        print(f'[main] WARN plan file not found: {plan_path}; falling back to random sampling.')
        return failure_plan, failure_plan_per_tm

    records = []
    with open(plan_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if plan_mode == 'per_tm':
        by_idx = {}
        for rec in records:
            idx = rec.get('tm_index')
            fe = rec.get('failed_edges')
            if idx is not None and fe is not None:
                by_idx[int(idx)] = fe
        if by_idx:
            failure_plan_per_tm = by_idx
            print(f'[main] loaded per-TM failure plan from {plan_path} ({len(by_idx)} entries)')
    else:
        for rec in records:
            fe = rec.get('failed_edges')
            if fe:
                failure_plan = fe
                print(f'[main] loaded fixed failure plan from {plan_path}: {failure_plan}')
                break

    return failure_plan, failure_plan_per_tm


def main():
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        sys.stderr.write('[FATAL] CUDA is required to run ReLoop-TE (torch.cuda.is_available() == False).\n')
        sys.exit(2)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    # Load topology and candidate paths
    topo, _ = read_graph_from_json(args.topology_filepath)
    num_nodes = len(topo.nodes())
    num_edges = len(topo.edges())
    num_paths = args.num_paths

    topo_dir = os.path.dirname(args.topology_filepath) or f'./data/{args.topology}'
    tunnels_filename = os.path.join(topo_dir, 'paths.txt')
    if not os.path.exists(tunnels_filename):
        pairs = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if i != j]
        compute_ksp_paths(k=num_paths, pairs=pairs, graph=topo, save2txt=True,
                          filepath=topo_dir, transform=True)

    paths = read_paths_from_file(filepath=tunnels_filename, num_nodes=num_nodes, convert=True)

    # Sparse path-to-edge and OD-to-path incidence matrices
    p_matrix = get_paths_to_edges(topo, paths=paths)
    pm_coo = p_matrix.tocoo()
    paths_to_edges = torch.sparse_coo_tensor(
        np.vstack((pm_coo.row, pm_coo.col)),
        torch.FloatTensor(pm_coo.data),
        torch.Size(pm_coo.shape),
    )

    c_matrix = get_commodities_to_paths(topo, num_paths=p_matrix.shape[0], paths=paths)
    cm_coo = c_matrix.tocoo()
    commodities_to_paths = torch.sparse_coo_tensor(
        np.vstack((cm_coo.row, cm_coo.col)),
        torch.FloatTensor(cm_coo.data),
        torch.Size(cm_coo.shape),
    )

    result_dir = os.path.join(args.exp_root, args.scenario, args.topology, args.method)
    os.makedirs(result_dir, exist_ok=True)

    failure_plan, failure_plan_per_tm = (None, None)
    if args.add_failures and args.plan_dir:
        failure_plan, failure_plan_per_tm = load_failure_plans(args.plan_dir, args.plan_mode)

    results = []
    run_result_dirs = []
    for ii in range(args.num_itrs):
        set_seed(args.seed + ii)
        setting = f'{args.topology}_{args.method}'
        run_result_dir = result_dir if args.num_itrs == 1 else os.path.join(result_dir, f'run_{ii}')
        os.makedirs(run_result_dir, exist_ok=True)
        run_result_dirs.append(run_result_dir)

        train_loader, valid_loader, test_loader = build_dataloader(
            args.topology_filepath, args.tm_filepath,
            batch_size=args.batch_size, scale=args.scale,
            eval_batch_size=args.eval_batch_size, window_size=args.window_size,
            split_ratio=(0.7, 0.1, 0.2),
        )
        max_path_length = train_loader.dataset.get_padded_edge_ids_per_path(paths).shape[-1]

        model = ReLoopTEModel(
            d_model=args.d_model,
            d_llm=args.llm_dim,
            num_nodes=num_nodes,
            num_paths=num_paths,
            num_eages=num_edges,
            num_gnn_layers=args.num_gnn_layers,
            num_rnn_layers=args.num_rnn_layers,
            num_dense_layers=args.num_dnn_layers,
            d_keys=args.d_keys,
            seq_len=args.window_size,
            n_heads=args.n_heads,
            dropout=args.dropout,
            d_middle=args.d_model,
            llm_model=args.llm_model,
            llm_layers=args.llm_layers,
            max_length=max_path_length,
            use_divide_head=args.is_divide,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            num_refine_iters=args.num_refine_iters,
        ).float()

        # Separate learning rates: 1e-3 for encoders/feedback projector/decoder, 5e-4 for LoRA.
        lora_params, other_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_' in name or '_lora_modules' in name:
                lora_params.append(param)
            else:
                other_params.append(param)

        param_groups = [{'params': other_params, 'lr': args.learning_rate}]
        if lora_params:
            param_groups.append({'params': lora_params, 'lr': args.learning_rate * 0.5})

        optimizer = optim.Adam(param_groups, lr=args.learning_rate)
        train_loader, valid_loader, test_loader, model, optimizer = accelerator.prepare(
            train_loader, valid_loader, test_loader, model, optimizer
        )

        # Ensure the frozen LLM backbone (kept outside nn.Module registry) is on the active GPU.
        raw_model = accelerator.unwrap_model(model)
        if getattr(raw_model, '_llm_holder', None):
            raw_model._llm_holder[0] = raw_model._llm_holder[0].to(accelerator.device)

        model_save_path = os.path.join(args.checkpoint_path, f'{setting}_{ii}')
        os.makedirs(model_save_path, exist_ok=True)

        solver = ReLoopTESolver(
            args, model, topo, accelerator, train_loader, valid_loader,
            commodities_to_paths, paths_to_edges, optimizer, paths,
        )

        if args.is_training:
            solver.adapt(model_save_path, auto_fail=bool(args.auto_fail))
            accelerator.wait_for_everyone()
        # Evaluate the validation-best weights in both training and test-only runs.
        solver.load_checkpoint(model_save_path)

        test_csv_indices = (
            list(test_loader.dataset.tm_csv_indices)
            if hasattr(test_loader.dataset, 'tm_csv_indices')
            else None
        )

        results_ii = solver.test(
            test_loader,
            add_failures=bool(args.add_failures),
            num_failures=args.num_failures,
            result_path=run_result_dir,
            scenario=args.scenario,
            seed_idx=ii,
            test_csv_indices=test_csv_indices,
            failure_plan=failure_plan,
            failure_plan_per_tm=failure_plan_per_tm,
        )
        results.append(results_ii)
        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        arr = np.array(results, dtype=np.float64)
        ot_list = []
        for rd in run_result_dirs:
            ot_path = os.path.join(rd, 'online_times.npy')
            if os.path.exists(ot_path):
                ot_list.append(np.load(ot_path).reshape(-1))
        if ot_list:
            ot_all = np.concatenate(ot_list)
            ot_mean = float(ot_all.mean()) if ot_all.size else 0.0
            ot_p95 = float(np.percentile(ot_all, 95)) if ot_all.size else 0.0
        else:
            ot_mean = ot_p95 = 0.0

        if args.num_itrs > 1:
            np.save(os.path.join(result_dir, 'mlu_results.npy'), arr)
            if ot_list:
                np.save(os.path.join(result_dir, 'online_times.npy'), np.stack(ot_list, axis=0))

        summary = {
            'topology': args.topology,
            'method': args.method,
            'scenario': args.scenario,
            'num_runs': int(args.num_itrs),
            'mlu': {
                'mean': float(arr.mean()) if arr.size else 0.0,
                'median': float(np.percentile(arr, 50)) if arr.size else 0.0,
                'p90': float(np.percentile(arr, 90)) if arr.size else 0.0,
                'p95': float(np.percentile(arr, 95)) if arr.size else 0.0,
                'p99': float(np.percentile(arr, 99)) if arr.size else 0.0,
                'std': float(arr.std()) if arr.size else 0.0,
            },
            'online_time_seconds': {
                'mean': ot_mean,
                'p95': ot_p95,
            },
            'model_config': {
                'llm_model': args.llm_model,
                'llm_layers': int(args.llm_layers),
                'lora_r': int(args.lora_r),
                'lora_alpha': int(args.lora_alpha),
                'lora_dropout': float(args.lora_dropout),
                'num_refine_iters': int(args.num_refine_iters),
            },
            'created_at': datetime.datetime.now().isoformat(timespec='seconds'),
        }
        summary_path = os.path.join(result_dir, 'summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f'[main] summary written to {summary_path}')


if __name__ == '__main__':
    main()
