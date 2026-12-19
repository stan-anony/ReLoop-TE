import torch

from torch import nn 
from .prompting import prepare_prompts
from .utils.wrapper import DtypeAlignWrapper
from .reprogramming import ReprogrammingLayer
from .heading import LightWeightHead, SoftMaxHead 
from .embedding import TMSEmbedding, GraphProcessing

from transformers import LlamaConfig, LlamaModel, AutoTokenizer


class ReLoopTEModel(nn.Module):
    """ReLoop-TE: Closed-Loop LLM-Augmented Traffic Engineering Model.

    Combines multi-channel network state representations (structured text prompt,
    direct numerical tokens, and graph-temporal embeddings) with a LoRA-adapted
    Llama-3 backbone, a constrained per-OD split-ratio decoder, and an internal
    induced-utilization feedback loop for iterative refinement.
    """

    def __init__(
        self,
        d_model,
        d_llm,
        num_nodes,
        num_paths,
        num_eages,
        num_gnn_layers=3,
        num_rnn_layers=2,
        num_dense_layers=4,
        d_keys=None,
        seq_len=12,
        n_heads=4,
        dropout=0.1,
        d_middle=32,
        llm_model='llama-8b',
        llm_layers=8,
        max_length=128,
        use_divide_head=False,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        num_refine_iters=2,
    ):
        """Initialize the ReLoop-TE model.

        Args:
            d_model: Dimension of internal graph-temporal representations.
            d_llm: Hidden dimension of the LLM backbone.
            num_nodes: Number of nodes in the WAN topology.
            num_paths: Number of candidate paths per OD pair.
            num_eages: Number of directed edges in the WAN topology.
            num_gnn_layers: Number of multi-head graph message-passing layers.
            num_rnn_layers: Number of LSTM layers for traffic history encoding.
            num_dense_layers: Number of dense layers when using LightWeightHead.
            d_keys: Projection dimension for graph encoder and reprogramming.
            seq_len: Historical traffic matrix window length H.
            n_heads: Number of attention heads in graph and reprogramming layers.
            dropout: Dropout rate.
            d_middle: Intermediate hidden dimension.
            llm_model: Backbone identifier ('llama-8b', 'llama-3b', 'llama-1b').
            llm_layers: Number of leading transformer blocks from the LLM backbone.
            max_length: Maximum number of hops across candidate paths.
            use_divide_head: Whether to use LightWeightHead instead of SoftMaxHead.
            lora_r: LoRA rank.
            lora_alpha: LoRA scaling factor.
            lora_dropout: Dropout probability on LoRA inputs.
            num_refine_iters: Number of closed-loop routing refinement rounds K.
        """
        super().__init__()

        self.num_refine_iters = max(1, int(num_refine_iters))

        # Store key network dimensions
        self.num_edges, self.seq_len = num_eages, seq_len
        self.num_paths, self.num_nodes = num_paths, num_nodes
        # Calculate total output dimension: for each path and each OD pair (excluding self-pairs)
        self.output_dim = num_paths * num_nodes * (num_nodes - 1)

        # Define projection layers for tunnel embeddings
        # fc_out1: projects flattened tunnel embeddings to model dimension
        self.fc_out1 = DtypeAlignWrapper(nn.Linear((d_keys + 1) * max_length, d_model))
        # fc_out2: adjusts dimensions based on number of node pairs
        self.fc_out2 = DtypeAlignWrapper(nn.Linear(num_nodes * (num_nodes - 1), d_model))

        # Initialize specialized embedding modules
        # tms_embedding: processes traffic matrix sequences using RNN architecture
        self.tms_embedding = TMSEmbedding(num_nodes, d_middle, d_model, num_rnn_layers)
        # graph_emmbedding: processes graph structure using GNN layers with multi-head attention
        self.graph_emmbedding = GraphProcessing(2, num_gnn_layers, num_heads=n_heads, dropout=dropout, 
                                                hidden_dim=d_keys)
        # reprogramming_layer: adapts domain-specific embeddings to the LLM's input space
        self.reprogramming_layer = ReprogrammingLayer(num_paths * d_model, n_heads, d_keys, d_llm, dropout)

        """ Load and configure the Large Language Model and tokenizer. """

        # Determine model ID and directories based on the selected LLM variant
        if llm_model == 'llama-8b':
            model_id = 'meta-llama/Meta-Llama-3-8B'  # Model ID for LLaMA 3 8B model 
            model_dir = './lms/Meta-Llama-3-8B'  # Directory to save the model locally
            tokenizer_dir = './lms/Meta-Llama-3-8B/tokenizer.json'  # Directory to save the tokenizer locally
        elif llm_model == 'llama-1b':
            model_id = 'LLM-Research/Llama-3.2-1B'  # Model ID for LLaMA 3.2 1B model 
            model_dir = './lms/Llama-3.2-1B'  # Directory to save the model locally
            tokenizer_dir = './lms/Llama-3.2-1B/tokenizer.json'  # Directory to save the tokenizer locally
        elif llm_model == 'llama-3b':
            model_id = 'LLM-Research/Llama-3.2-3B'  # Model ID for LLaMA 3.2 3B model
            model_dir = './lms/Llama-3.2-3B'  # Directory to save the model locally
            tokenizer_dir = './lms/Llama-3.2-3B/tokenizer.json'  # Directory to save the tokenizer locally
        else:  # Default case for llama-13b
            model_id = 'meta-llama/Meta-Llama-2-13B'  # Model ID for LLaMA 2 13B model 
            model_dir = './lms/Llama-2-13B'  # Directory to save the model locally 
            tokenizer_dir = './lms/Llama-2-13B/tokenizer.model'  # Directory to save the tokenizer locally 

        # Configure the Llama model (fall back to Hugging Face if local dir is absent)
        try:
            self.llama_config = LlamaConfig.from_pretrained(model_dir, local_files_only=True)
        except EnvironmentError:
            self.llama_config = LlamaConfig.from_pretrained(
                model_id, trust_remote_code=True, local_files_only=False
            )
        self.llama_config.num_hidden_layers = llm_layers  # Limit the number of active layers
        self.llama_config.output_attentions = True  # Enable returning attention weights
        self.llama_config.output_hidden_states = True  # Enable returning hidden states

        # Try loading the model from local directory first, then from HuggingFace if not found.
        # NOTE: We deliberately wrap the (frozen) LLM inside a python list so that
        # ``nn.Module.__setattr__`` does NOT register it as a submodule. If it were
        # registered, DDP would track every (huge) frozen parameter and the
        # reducer would hang on the first backward pass because no gradients
        # ever arrive for them. ``self.llm_model`` is exposed as a @property
        # below for read-only access.
        try:
            _llm_model = LlamaModel.from_pretrained(
                model_dir,
                config=self.llama_config,
                # load_in_4bit=True  # Option to load in 4-bit precision for memory efficiency
            )
        except EnvironmentError:  # Download model from HuggingFace if local files not found
            print("Local model files not found. Attempting to download...")
            _llm_model = LlamaModel.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=False,
                config=self.llama_config,
                # load_in_4bit=True
            )
        # Hide the LLM from nn.Module's submodule tree.
        self._llm_holder = [_llm_model]
            
        # Load tokenizer with the same fallback approach
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir,
                trust_remote_code=True,
                local_files_only=True
            )
        except EnvironmentError:  # Download tokenizer from HuggingFace if local files not found
            print("Local tokenizer files not found. Attempting to download them..")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=False
            )
        
        """ Configure padding token for proper batching. """
        
        # Set padding token - use EOS token if available, otherwise add a new PAD token
        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'  # Standard padding token format
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token
        
        # Freeze LLM parameters to prevent updates during training
        for param in self.llm_model.parameters():
            param.requires_grad = False  # Keep LLM frozen
        # Make sure dropout / layernorm-stat behave deterministically since we
        # never train this module.
        self.llm_model.eval()

        # LoRA adapters injected into attention and FFN linear projections of each
        # selected transformer block. Registered in nn.ModuleList so DDP only
        # synchronizes trainable LoRA weights while keeping the LLM backbone frozen.
        self._lora_modules = nn.ModuleList()
        self._lora_targets = []  # list of (block_idx, attr_path, in_dim, out_dim)
        self._inject_lora_(
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_modules=(
                'self_attn.q_proj', 'self_attn.k_proj',
                'self_attn.v_proj', 'self_attn.o_proj',
                'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj',
            ),
        )

        # Enable gradient checkpointing on the backbone to lower peak VRAM.
        try:
            if hasattr(self.llm_model, 'config'):
                self.llm_model.config.use_cache = False
            if hasattr(self.llm_model, 'enable_input_require_grads'):
                self.llm_model.enable_input_require_grads()
            if hasattr(self.llm_model, 'gradient_checkpointing_enable'):
                self.llm_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={'use_reentrant': False}
                )
        except Exception as _e:
            print('[ReLoopTEModel] failed to enable LLM gradient checkpointing:', _e)

        # Utilization feedback projector: maps per-edge utilization vector to one LLM token.
        self.util_proj = nn.Sequential(
            nn.Linear(num_eages, d_llm // 4),
            nn.GELU(),
            nn.Linear(d_llm // 4, d_llm),
        )

        # Numerical channel: shared two-layer MLP projecting scalar TM statistics
        # (min, max, mean) directly into the LLM embedding space.
        self.num_embed = nn.Sequential(
            nn.Linear(1, d_llm // 4),
            nn.GELU(),
            nn.Linear(d_llm // 4, d_llm),
        )

        # Vocabulary size from the (frozen) input embedding matrix.
        # NOTE: We intentionally do NOT register the embedding weight as
        # ``self.word_embeddings`` here, otherwise nn.Module would create a
        # duplicated Parameter on this module and DDP would treat it as a
        # second copy of the same tensor. Use the @property ``word_embeddings``
        # defined below to access it on the fly.
        self.vocab_size = self.llm_model.get_input_embeddings().weight.shape[0]
        # Mapping layer to reduce embedding dimensionality for reprogramming
        self.mapping_layer = nn.Linear(self.vocab_size, 1000)

        # Define flatten operation for reshaping tensors before final projection
        self.flatten = nn.Flatten(start_dim=-2)  # (b, s, d) -> (b * s, d)

        self.d_model = d_model
        # Calculate the total number of patches (temporal sequence + network edges)
        self.patch_nums = seq_len + num_eages

        # Determine output dimension for LLM based on total input size
        # Ensure compatibility between our feature dimension and LLM's expected input
        if (seq_len + num_eages) * d_model > d_llm:
            self.llm_out_dim = d_llm
        else:
            self.llm_out_dim = (seq_len + num_eages) * d_model

        # Initialize the output projection head based on configuration
        # LightWeightHead is more efficient, SoftMaxHead may provide better accuracy
        if use_divide_head:
            self.softmax_proj = LightWeightHead(self.llm_out_dim, d_middle, num_nodes, num_paths, 
                                                num_dense_layers, dropout)
        else:
            self.softmax_proj = SoftMaxHead(self.llm_out_dim, d_middle, self.output_dim, dropout,
                                            num_paths=num_paths)

    @property
    def llm_model(self):
        """Frozen Llama model. Hidden from nn.Module registry (see __init__)."""
        return self._llm_holder[0]

    @property
    def word_embeddings(self):
        """Tensor of input-token embeddings from the frozen LLM."""
        return self.llm_model.get_input_embeddings().weight

    def _apply(self, fn):
        """Make sure ``.to(device)`` / ``.float()`` / ``.cuda()`` etc. also move the
        list-wrapped LLM together with the rest of the module."""
        super_self = super()._apply(fn)
        if getattr(self, "_llm_holder", None):
            for i, m in enumerate(self._llm_holder):
                self._llm_holder[i] = m._apply(fn)
        return super_self

    def train(self, mode: bool = True):
        """Propagate train/eval mode to the list-wrapped LLM so LoRA dropout behaves properly."""
        super().train(mode)
        if getattr(self, "_llm_holder", None):
            for m in self._llm_holder:
                m.train(mode)
        return self

    # ----------------------------------------------------------------
    # LoRA injection (improvement #1)
    # ----------------------------------------------------------------
    def _inject_lora_(self, r, alpha, dropout, target_modules):
        """Replace specific linear sub-modules of the (frozen) LLM with a
        light-weight wrapper that adds a learnable low-rank delta:
            y = x @ W^T + (x @ A^T) @ B^T * (alpha / r)
        ``W`` stays frozen, while ``A`` and ``B`` are trainable.

        Notes
        -----
        - We re-implement LoRA in-place instead of using ``peft`` because
          the LLM is intentionally hidden from ``nn.Module`` (DDP would
          otherwise try to all-reduce the gigantic frozen parameters).
        - The delta matrices are registered on ``self`` via
          ``self._lora_modules`` so that DDP and the optimiser can see
          them.
        """
        scaling = float(alpha) / float(r)
        llm = self.llm_model
        # Llama 3 stores layers under ``llm.layers``; we already restricted
        # ``num_hidden_layers`` via the config so this is safe.
        for blk_idx, block in enumerate(llm.layers):
            for attr_path in target_modules:
                parent = block
                parts = attr_path.split('.')
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                leaf_name = parts[-1]
                base_lin = getattr(parent, leaf_name)
                # Build LoRA pair sized so that delta has same I/O shape.
                lora_a = nn.Linear(base_lin.in_features, r, bias=False)
                lora_b = nn.Linear(r, base_lin.out_features, bias=False)
                nn.init.kaiming_uniform_(lora_a.weight, a=5 ** 0.5)
                nn.init.zeros_(lora_b.weight)
                lora_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
                pair = nn.ModuleDict({
                    'a': lora_a, 'b': lora_b, 'drop': lora_drop,
                })
                self._lora_modules.append(pair)
                idx = len(self._lora_modules) - 1

                # Replace the linear layer with a closure-capturing wrapper.
                base_lin_ref = base_lin  # noqa: F841 - kept for clarity
                self_ref = self
                orig_forward = base_lin.forward

                def make_forward(_orig_forward, _idx, _scaling):
                    def _forward(x):
                        out = _orig_forward(x)
                        adapter = self_ref._lora_modules[_idx]
                        delta = adapter['b'](adapter['a'](adapter['drop'](x)))
                        return out + delta * _scaling
                    return _forward

                base_lin.forward = make_forward(orig_forward, idx, scaling)
                self._lora_targets.append((blk_idx, attr_path,
                                           base_lin.in_features,
                                           base_lin.out_features))
        # LoRA params must be trainable; also flip llm_model into train()
        # mode so that LoRA-side dropout etc. behaves correctly. We still
        # keep base weights frozen via requires_grad=False above.
        self.llm_model.train()
        for p in self._lora_modules.parameters():
            p.requires_grad = True

    def forward(
        self, 
        tms,  # Traffic matrix sequence [B, seq_len, num_nodes, num_nodes]
        node_features,  # Node features [num_nodes, feature_dim]
        edge_index,  # Edge connections [2, num_edges]
        capacities,  # Edge capacities [num_edges]
        topology,  # Network topology information
        burst_situations=None,  # Optional burst situation descriptions
        padded_edge_ids_per_path=None,  # Padded edge IDs for each path [num_paths, max_path_length]
        return_all_iters=False,  # if True returns the full list of split_ratios per refinement step
        paths_to_edges=None,  # optional sparse [num_paths, num_edges]; required when num_refine_iters>1
        commodities_to_paths=None,  # optional sparse [N, num_paths]; required when num_refine_iters>1
    ):
        """
        Forward pass of the LMTE model.
        
        Processes network state and traffic data to predict traffic split ratios.
        
        Args:
            tms: Traffic matrix sequence
            node_features: Features of nodes in the graph
            edge_index: Edge connections in the graph
            capacities: Capacities of edges in the network
            topology: Network topology information
            burst_situations: Optional description of current burst situations
            padded_edge_ids_per_path: Padded edge IDs for each path
            
        Returns:
            split_ratios: Predicted traffic split ratios [B, output_dim]
        """
        # Get batch size and number of nodes from input tensors
        B, N = tms.shape[0], node_features.shape[0]

        # Build structured textual prompts describing the current WAN state
        prompt = prepare_prompts(topology, tms, self.num_paths, burst_situations)
        
        # Tokenize the prompt for LLM input
        # Converts text prompts to token IDs with proper padding and truncation.
        # NOTE: We use ``padding='max_length'`` (not ``padding=True``) so that
        # every rank produces a tensor of EXACTLY the same shape. Otherwise the
        # per-rank ``padding=True`` only pads inside each rank's own batch and
        # the sequence length differs across ranks, which would deadlock DDP
        # (especially with ``static_graph=True``).
        prompt_max_len = 512
        prompt = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=prompt_max_len,
        )

        # Convert token IDs to embeddings using the LLM's embedding layer
        prompt_mask = prompt['attention_mask'].to(tms.device)
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt['input_ids'].to(tms.device))
        
        # Transform word embeddings using the mapping layer for reprogramming
        text_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0).contiguous()).permute(1, 0).contiguous()
        
        # Generate topology embeddings using graph processing module
        # Captures structural information of the network
        topo_embedding = self.graph_emmbedding(node_features, edge_index, capacities)
        
        # Extract tunnel embeddings for each path using padded edge IDs
        tunnel_embedding = topo_embedding[padded_edge_ids_per_path]
        
        # Create mask for padding indices and set their embeddings to zero
        padding_index = torch.where(padded_edge_ids_per_path.unsqueeze(-1).repeat(1, 1, tunnel_embedding.shape[-1]) == -1)
        tunnel_embedding[padding_index] = 0.
        
        # Reshape tunnel embeddings to the required format
        tunnel_embedding = tunnel_embedding.reshape(tunnel_embedding.shape[0], -1).contiguous()

        # Process tunnel embeddings through output projection layers
        topo_embedding = self.fc_out1(tunnel_embedding.contiguous())
        topo_embedding = topo_embedding.reshape(-1, self.num_paths * topo_embedding.shape[-1]).contiguous()
        topo_embedding = self.fc_out2(topo_embedding.transpose(0,1).contiguous())
        
        # Process traffic matrix sequences through temporal embedding module
        history_embedding = self.tms_embedding(tms.contiguous())
        
        # Combine history and topology embeddings using einsum operation
        # This creates a joint representation of temporal and structural information
        x = torch.einsum("bsd,dc->bsc", history_embedding, topo_embedding.transpose(0,1).contiguous()).contiguous()

        # Apply reprogramming layer to adapt the combined embeddings to LLM space
        # Uses text embeddings as queries and keys for cross-attention
        enc_out = self.reprogramming_layer(x, text_embeddings, text_embeddings)

        # Direct numerical tokens encoding recent TM statistics (min, max, mean)
        with torch.autocast(device_type='cuda', enabled=False):
            stats = torch.stack([
                tms.amin(dim=(1, 2)),
                tms.amax(dim=(1, 2)),
                tms.mean(dim=(1, 2)),
            ], dim=1).float().unsqueeze(-1)  # [B, 3, 1]
        num_tokens = self.num_embed(stats).to(prompt_embeddings.dtype)  # [B, 3, d_llm]

        # Use the same failed-edge incidence as the MLU loss in every round.
        valid_paths = None
        failed = capacities == 0
        if failed.any():
            if paths_to_edges is not None:
                with torch.autocast(device_type='cuda', enabled=False):
                    valid_paths = paths_to_edges.float().matmul(failed.float().unsqueeze(-1)).squeeze(-1) == 0
            else:  # Single-round calls may supply only the padded edge IDs.
                ids = padded_edge_ids_per_path
                valid_paths = ~((ids >= 0) & failed[ids]).any(dim=-1)

        all_iters = []
        # Closed-loop refinement: each round feeds the previous split ratios'
        # induced edge utilization back as a projected token.
        prev_split_ratios = None
        K = self.num_refine_iters
        for it in range(K):
            tokens = [prompt_embeddings, enc_out, num_tokens]
            if it > 0 and prev_split_ratios is not None:
                with torch.no_grad():
                    edge_util = self._compute_edge_util(
                        prev_split_ratios.detach(), tms, capacities,
                        paths_to_edges, commodities_to_paths,
                    )  # [B, num_edges]
                util_token = self.util_proj(edge_util.float()).to(prompt_embeddings.dtype).unsqueeze(1)
                tokens.append(util_token)

            llama_enc_out = torch.cat(tokens, dim=1).contiguous()

            # Only the text can contain padding. All continuous tokens are active.
            continuous_mask = prompt_mask.new_ones((B, llama_enc_out.size(1) - prompt_mask.size(1)))
            attention_mask = torch.cat((prompt_mask, continuous_mask), dim=1)
            dec_out = self.llm_model(
                inputs_embeds=llama_enc_out, attention_mask=attention_mask,
            ).last_hidden_state

            # Extract the relevant portion for final prediction.
            projector_input = self.flatten(dec_out)[:, - self.llm_out_dim:]
            split_ratios = self.softmax_proj(projector_input, valid_paths=valid_paths).reshape(B, -1)
            split_ratios = split_ratios.float().contiguous()
            prev_split_ratios = split_ratios
            all_iters.append(split_ratios)

        if return_all_iters:
            return all_iters
        return prev_split_ratios

    @staticmethod
    def _compute_edge_util(split_ratios, tms, capacities, paths_to_edges, commodities_to_paths):
        """Differentiable-free helper used inside the refinement loop.

        Args:
            split_ratios: [B, num_paths_total]
            tms: [B, T, N], we use the last time-step as the current TM.
            capacities: [num_edges]  (failed edges have capacity == 0)
            paths_to_edges: sparse/dense [num_paths_total, num_edges]
            commodities_to_paths: sparse/dense [N, num_paths_total]

        Returns:
            edge_utilisation tensor of shape [B, num_edges].

        Failure-safe semantics (must match ``solver.self.loss`` in
        ``src/solver.py``):
          1. mask paths that traverse any failed directed edge (capacity==0);
          2. per-OD renormalise split ratios over the remaining valid paths;
          3. compute utilisation on the FAILED topology;
          4. failed edges must NOT participate in utilisation (their entry
             is set to 0.0 in the output tensor); we do NOT ``clamp_min``
             the failed capacities to 1e-8 because that would produce
             1e8-scale spurious utilisation and poison ``util_token``.
          5. if any OD ends up with zero valid paths under the current
             failure, we raise; upstream rejection sampling should have
             prevented this. (We only raise when there is actual demand
             on that OD to avoid tripping on all-zero rows in a padded TM.)
        """
        # Defensive: refinement requires the routing matrices.
        # Surfacing a clear error here is much easier to debug than the
        # original ``'NoneType' object has no attribute 'transpose'``.
        assert paths_to_edges is not None and commodities_to_paths is not None, (
            "_compute_edge_util requires non-None ``paths_to_edges`` and "
            "``commodities_to_paths``. The caller must pass them as kwargs "
            "whenever ``num_refine_iters > 1`` (training, validation and test)."
        )
        # NOTE: PyTorch's sparse @ dense matmul on CUDA does not support
        # bfloat16 (``"addmm_sparse_cuda" not implemented for 'BFloat16'``).
        # The surrounding model is wrapped by accelerate's bf16 autocast,
        # which would otherwise cast ``tm_i`` / ``sr`` to bf16 and crash.
        # We disable autocast inside this helper and explicitly run the
        # sparse matmuls in fp32, then cast the result back to the
        # caller's dtype.
        out_dtype = split_ratios.dtype
        with torch.autocast(device_type='cuda', enabled=False):
            B = split_ratios.shape[0]
            split_ratios_f = split_ratios.float()
            cur_tm = tms[:, -1, :].float()  # [B, N]
            cap_f = capacities.float()        # [num_edges]
            active_mask = (cap_f > 0).float()  # [num_edges]

            # ------------------------------------------------------------
            # Step 1: build a per-path validity mask.
            # A path is "valid" iff none of the edges it traverses is
            # failed (capacity == 0). ``paths_to_edges @ failed_edges``
            # counts how many failed edges each path uses; a valid path
            # yields 0. Runs on the same device / dtype as capacities.
            # ------------------------------------------------------------
            failed_edges_f = 1.0 - active_mask                      # [E]
            # p2e is [P, E]; result shape [P]. Support both sparse and
            # dense inputs.
            if paths_to_edges.is_sparse:
                path_bad_hits = torch.sparse.mm(
                    paths_to_edges, failed_edges_f.unsqueeze(-1),
                ).squeeze(-1)
            else:
                path_bad_hits = paths_to_edges.matmul(failed_edges_f)
            valid_paths = (path_bad_hits <= 0).float()               # [P]

            # ------------------------------------------------------------
            # Step 2: mask commodities_to_paths so that only valid paths
            # contribute to each OD's normaliser.  This mirrors
            # ``mask_invalid_paths`` in utils/useful_functions.py and the
            # evaluation branch in ``solver.self.loss``.
            # ------------------------------------------------------------
            # Broadcasting a per-column mask onto a sparse matrix without
            # densifying is awkward, so densify locally (P is small
            # relative to N, at most a few thousand for our topologies).
            c2p_dense = (
                commodities_to_paths.to_dense()
                if commodities_to_paths.is_sparse
                else commodities_to_paths
            ).float()                                                # [N, P]
            c2p_masked = c2p_dense * valid_paths.unsqueeze(0)        # [N, P]

            # cap_active: broadcasted denominator with failed edges kept
            # at 0 (we will zero-out the util on those edges after the
            # divide, using a safe denominator to avoid inf/nan).
            cap_safe = torch.where(
                active_mask.bool(), cap_f, torch.ones_like(cap_f),
            ).unsqueeze(0)                                            # [1, E]

            outs = []
            for i in range(B):
                sr = split_ratios_f[i].unsqueeze(-1)                  # [P, 1]
                tm_i = cur_tm[i].unsqueeze(-1)                        # [N, 1]

                # Per-OD renormalisation over valid paths.
                #   commodity_total_weight[k] = sum_{p in OD_k valid} sr[p]
                # If commodity_total_weight == 0 for an OD that has real
                # demand, the plan is broken -> raise. If demand is 0 as
                # well (padded row / zero traffic), silently skip.
                commodity_total_weight = c2p_masked.matmul(sr)        # [N, 1]
                # Broken-OD detection: OD has demand > 0 but no valid
                # path. tm_i is [N, 1] where index k represents an OD.
                broken = (commodity_total_weight <= 0) & (tm_i > 0)
                if bool(broken.any().item()):
                    n_broken = int(broken.sum().item())
                    raise RuntimeError(
                        f"[_compute_edge_util] {n_broken} OD(s) have positive "
                        f"demand but zero valid candidate path under the "
                        f"current failure plan. Rejection sampling should "
                        f"have prevented this — check the plan generator.")

                # Clamp for numerical safety on the padded/zero-demand
                # rows (they will contribute 0 to demand_on_paths anyway
                # because their tm_i entry is 0).
                commodity_total_weight = commodity_total_weight.clamp_min(1e-8)
                paths_over_total = c2p_masked.transpose(0, 1).matmul(
                    1.0 / commodity_total_weight,
                )                                                     # [P, 1]
                sr_renorm = sr.mul(paths_over_total)                  # [P, 1]

                # demand_on_paths uses the masked routing matrix so
                # that failed paths carry zero flow.
                tmp_demand = c2p_masked.transpose(0, 1).matmul(tm_i)  # [P, 1]
                demand_on_paths = tmp_demand * sr_renorm              # [P, 1]

                # p2e stays the original directed [P, E] – failed paths
                # have zero flow so the projection onto edges cannot
                # place traffic on failed edges.
                flow_on_edges = paths_to_edges.transpose(0, 1).matmul(
                    demand_on_paths,
                ).squeeze(-1)                                         # [E]
                util = flow_on_edges / cap_safe.squeeze(0)            # [E]
                # Explicitly zero-out failed edges. This is the key
                # difference from the previous (buggy) implementation:
                # we do NOT clamp_min(1e-8) on the capacity, and we do
                # NOT let flow_on_edges/1 leak into util_token for
                # failed edges (any residual should be numerically 0
                # because c2p_masked already removed all valid paths
                # from failed edges, but we clamp defensively).
                util = util * active_mask
                outs.append(util)
            res = torch.stack(outs, dim=0)

            # Sanity: refinement feedback must not contain inf/nan.
            if not torch.isfinite(res).all():
                bad = (~torch.isfinite(res)).sum().item()
                raise RuntimeError(
                    f"[_compute_edge_util] produced {bad} non-finite entries; "
                    f"this should not happen after the failure-aware fix.")

        return res.to(out_dtype)


# Backward-compatible alias
LmteModel = ReLoopTEModel

