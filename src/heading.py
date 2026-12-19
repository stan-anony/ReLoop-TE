import math
import torch

from torch import nn
from .utils.wrapper import DtypeAlignWrapper


def _path_softmax(logits, valid_paths):
    """Eq. (16): normalize over surviving paths within each OD pair."""
    if valid_paths is None:
        return torch.softmax(logits, dim=-1)
    valid = valid_paths.reshape(1, *logits.shape[1:])
    logits = logits.float().masked_fill(~valid, -torch.inf)
    # An OD with no surviving paths must return zeros without softmax(-inf, ...).
    logits = logits.masked_fill(~valid.any(dim=-1, keepdim=True), 0.0)
    return torch.softmax(logits, dim=-1).masked_fill(~valid, 0.0)


class SinusoidalPosEmb(nn.Module):
    """
    Implements sinusoidal positional embedding, which is commonly used in transformer models.
    This embedding provides information about the position of tokens in a sequence.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """
        Generates sinusoidal positional embeddings based on input positions.
        
        Args:
            x: Input positions (typically indices)
            
        Returns:
            Sinusoidal positional embeddings with shape (batch_size, embedding_dim)
        """
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]  # (batch_size, half_dim)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)  # Concatenate sin and cos parts
        return emb


class IndexFusion(nn.Module): 
    """
    Fuses input features with index-based positional embeddings.
    This module applies sinusoidal positional embeddings to input features based on an index.
    """

    def __init__(self, hidden_dimmension, dropout=0.): 
        super().__init__()
        self.act = nn.ReLU()
        # Create sinusoidal positional embeddings
        self.emb = SinusoidalPosEmb(hidden_dimmension)

        # Linear projection to expand dimensions for scale and shift
        self.linear_project = DtypeAlignWrapper(nn.Linear(hidden_dimmension, hidden_dimmension * 2))

    def forward(self, x, index=None, index_range=None):
        """
        Forward pass that fuses input features with positional embeddings.
        
        Args:
            x: Input tensor
            index: Specific index to use for embedding (optional)
            index_range: Range of indices to generate embeddings for
            
        Returns:
            Tensor with positional information fused in
        """
        if index is None:
            # Generate embeddings for a range of indices
            index_instance = torch.arange(index_range, device=x.device, dtype=torch.long).unsqueeze(0)
            index_tensor = index_instance.repeat(x.shape[0], 1).reshape(-1)
            emb = self.emb(index_tensor)
            emb = self.linear_project(self.act(emb)).reshape(x.shape[0], index_range, -1)
            scale, shift = torch.chunk(emb, 2, dim=-1)  # Split into scale and shift components
            x = x.unsqueeze(1) * (1 + scale) + shift  # Apply scale and shift transformation
        else:
            # Generate embedding for a specific index
            index_tensor = torch.full((x.shape[0],), index, device=x.device, dtype=torch.long)
            emb = self.emb(index_tensor)
            emb = self.linear_project(self.act(emb))
            scale, shift = torch.chunk(emb, 2, dim=1)  # Split into scale and shift components
            x = x.unsqueeze(1) * (1 + scale) + shift  # Apply scale and shift transformation
        
        return x
    

class LightWeightHead(nn.Module): 
    
    def __init__( 
        self, 
        in_dim, 
        hidden_dim, 
        num_nodes,
        num_paths,
        num_layers=4,
        dropout=0.
    ): 
        """
        A lightweight output head for traffic engineering models that predicts path split ratios.
        Uses IndexFusion to incorporate node pair information in the prediction process.
        
        Args:
            in_dim: Input dimension
            hidden_dim: Hidden layer dimension
            num_nodes: Number of nodes in the network
            num_paths: Number of paths per OD pair
            num_layers: Number of hidden layers in the MLP
            dropout: Dropout rate
        """
        super().__init__() 

        self.num_nodes, self.num_paths = num_nodes, num_paths 

        assert num_layers >= 1, "num_layers must be at least 1"

        # Input projection layer to map input to hidden dimension
        self.in_proj = DtypeAlignWrapper(nn.Linear(in_dim, hidden_dim))
        # Learnable temperature parameter for scaling the output
        self.temperature = nn.Parameter(torch.zeros(1, num_nodes, 1))

        # Build the hidden layers of the MLP
        layers = []
        layers.append(DtypeAlignWrapper(nn.Linear(hidden_dim, hidden_dim)))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))

        for _ in range(num_layers - 2):
            layers.append(DtypeAlignWrapper(nn.Linear(hidden_dim, hidden_dim)))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        if num_layers > 1:
            layers.append(DtypeAlignWrapper(nn.Linear(hidden_dim, (num_nodes-1) * num_paths)))
        else:
            layers[0] = DtypeAlignWrapper(nn.Linear(hidden_dim, (num_nodes-1) * num_paths))

        self.out_proj = nn.Sequential(*layers)

        # IndexFusion module to incorporate node pair information
        self.od_emb = IndexFusion(hidden_dim, dropout=dropout) 

    def forward(self, input_embedding, pair_id=None, valid_paths=None):
        """
        Forward pass of the LightWeightHead.
        
        Args:
            input_embedding: Input embeddings to the head
            pair_id: Optional specific OD pair ID
            valid_paths: Boolean mask over candidate paths for the current topology
            
        Returns:
            Softmax-normalized split ratios for paths in the network
        """
        B, *_ = input_embedding.shape 
        # Apply OD pair embedding to the input
        x = self.od_emb(self.in_proj(input_embedding), index_range=self.num_nodes, index=pair_id) 
        # Apply output projection and reshape to separate nodes and paths
        output = self.out_proj(x).reshape(B, -1, self.num_paths).contiguous() 
        # Apply temperature scaling
        output = output * self.temperature.exp().repeat(B, self.num_nodes-1, self.num_paths).contiguous() 
        return _path_softmax(output, valid_paths)
    

class SoftMaxHead(nn.Module): 

    def __init__( 
        self, 
        in_dim, 
        hidden_dim, 
        output_dim,  # The original code had output_dim instead of num_nodes and num_paths
        dropout=0.,
        num_paths=None
    ): 
        """
        A softmax output head for traffic engineering models that predicts path split ratios.
        This is a simpler alternative to the LightWeightHead.
        
        Args:
            in_dim: Input dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension (num_nodes * (num_nodes-1) * num_paths)
            dropout: Dropout rate
            num_paths: Number of paths per OD pair, used for the softmax normalization axis
        """
        super().__init__() 

        # Store dimensions used by forward to reshape the output and apply softmax
        self.output_dim = output_dim
        self.num_paths = num_paths

        self.output_projection = nn.Sequential(
            # nn.Flatten(start_dim = -2),  # (b, s, d) -> (b * s, d)
            # nn.Linear((seq_len + 0) * d_model, d_middle), 
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)  # Output for all OD pairs and paths
        )

    def forward(self, input_embedding, valid_paths=None):
        """
        Forward pass of the SoftMaxHead.
        
        Args:
            input_embedding: Input embeddings to the head
            valid_paths: Boolean mask over candidate paths for the current topology
            
        Returns:
            Softmax-normalized split ratios for paths in the network
        """
        # Apply the output projection network -> shape: (B, output_dim)
        split_ratios = self.output_projection(input_embedding)
        B = split_ratios.shape[0]

        # Reshape into (B, num_pairs, num_paths) so softmax normalizes over the
        # path dimension, producing a valid probability distribution per OD pair.
        if self.num_paths is not None:
            num_paths = self.num_paths
        else:
            # Fallback: assume the output is already shaped (B, num_pairs * num_paths)
            # and try to recover num_paths from output_dim. This requires
            # output_dim to be divisible by the second dim of split_ratios.
            num_paths = self.output_dim // max(split_ratios.shape[1] // B, 1)

        split_ratios = _path_softmax(split_ratios.reshape(B, -1, num_paths), valid_paths)

        # Flatten the output for further processing
        split_ratios = split_ratios.reshape(B, -1)
        return split_ratios