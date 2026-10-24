"""Pure PyTorch GNN layers for morphology-aware robot control.

Implements GAT (Graph Attention Network) and GCN (Graph Convolutional Network)
as drop-in replacements for the Transformer encoder. Uses dense operations
since the graph size is tiny (MAX_LIMBS=11).

No PyTorch Geometric dependency.
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules import ModuleList

from metamorph.config import cfg


def _get_clones(module, N):
    return ModuleList([copy.deepcopy(module) for i in range(N)])


def build_adjacency_matrix(edges, obs_mask, add_object_edges=True):
    """Build dense adjacency matrix from edge list.

    Args:
        edges: (B, 2*MAX_JOINTS) flat edge list [child0, parent0, child1, parent1, ...]
        obs_mask: (B, MAX_LIMBS) padding mask (True = padded/invalid)
        add_object_edges: if True, connect object node to gripper/hand nodes

    Returns:
        adj: (B, MAX_LIMBS, MAX_LIMBS) binary adjacency (symmetric, with self-loops)
    """
    B = edges.shape[0]
    N = cfg.MODEL.MAX_LIMBS
    device = edges.device

    adj = torch.zeros(B, N, N, device=device)

    # Self-loops for all valid nodes
    valid_mask = ~obs_mask  # (B, N) True = valid
    adj += torch.diag_embed(valid_mask.float())

    # Add morphology edges (bidirectional)
    max_edges = edges.shape[1] // 2
    for e in range(max_edges):
        child = edges[:, 2 * e]      # (B,)
        parent = edges[:, 2 * e + 1]  # (B,)

        # Valid edge: both indices < MAX_LIMBS and not padding sentinel
        valid = (child < N) & (parent < N) & (child != parent)

        # Batch indices for valid edges
        batch_idx = torch.arange(B, device=device)[valid]
        c = child[valid].long()
        p = parent[valid].long()

        if c.numel() > 0:
            adj[batch_idx, c, p] = 1.0
            adj[batch_idx, p, c] = 1.0  # symmetric

    # Object node edges
    if add_object_edges and cfg.MODEL.ADD_OBJECT_NODE:
        obj_idx = N - 1  # object node is last
        obj_connectivity = cfg.MODEL.GNN.OBJ_CONNECTIVITY

        if obj_connectivity == "all":
            # Connect to all valid non-object nodes
            for i in range(N - 1):
                valid = valid_mask[:, i] & valid_mask[:, obj_idx]
                adj[valid, obj_idx, i] = 1.0
                adj[valid, i, obj_idx] = 1.0
        elif obj_connectivity == "gripper_hand":
            # Connect to gripper and hand nodes only
            # These are typically the last few nodes before the object node
            # We identify them by checking which nodes have unmasked actions
            # For simplicity, connect to nodes N-2 and N-3 (hand + gripper)
            # and also check if they're valid
            for offset in [2, 3, 4]:  # hand, gripper(s) - covers various morphologies
                node_idx = obj_idx - offset
                if node_idx >= 0:
                    valid = valid_mask[:, node_idx] & valid_mask[:, obj_idx]
                    adj[valid, obj_idx, node_idx] = 1.0
                    adj[valid, node_idx, obj_idx] = 1.0
        elif obj_connectivity == "eef":
            # Connect to the last two valid robot nodes (hand, gripper). Robot
            # nodes are packed from slot 0 with padding between the last one
            # and the object slot, so they are located from the padding mask.
            robot_valid = valid_mask[:, :obj_idx]
            n_robot = robot_valid.sum(dim=1)  # (B,)
            rank = robot_valid.long().cumsum(dim=1)  # 1-based rank of each valid node
            for k in (0, 1):
                target = (n_robot - k).unsqueeze(1)
                hit = robot_valid & (rank == target) & (target > 0)  # (B, N-1), one hot or empty
                hit = hit & valid_mask[:, obj_idx].unsqueeze(1)
                adj[:, obj_idx, :obj_idx] = torch.maximum(adj[:, obj_idx, :obj_idx], hit.float())
                adj[:, :obj_idx, obj_idx] = torch.maximum(adj[:, :obj_idx, obj_idx], hit.float())
        # "none": no object edges added

    return adj


class GATConvLayer(nn.Module):
    """Graph Attention Network convolution (Velickovic et al., 2018).

    Dense implementation for small graphs (no sparse ops needed).
    """

    def __init__(self, d_model, nhead, head_dim, dropout=0.0):
        super().__init__()
        self.nhead = nhead
        self.head_dim = head_dim

        self.W = nn.Linear(d_model, nhead * head_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(1, nhead, 1, head_dim))
        self.a_dst = nn.Parameter(torch.zeros(1, nhead, 1, head_dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

        self.out_proj = nn.Linear(nhead * head_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, adj):
        """
        Args:
            x: (B, N, d_model) node features
            adj: (B, N, N) adjacency matrix (1 = connected, 0 = not)
        Returns:
            out: (B, N, d_model) updated node features
        """
        B, N, _ = x.shape

        # Project: (B, N, nhead * head_dim) -> (B, nhead, N, head_dim)
        h = self.W(x).view(B, N, self.nhead, self.head_dim).permute(0, 2, 1, 3)

        # Attention scores: a^T [Wh_i || Wh_j]
        # Using additive attention decomposition for efficiency
        e_src = (h * self.a_src).sum(dim=-1, keepdim=True)  # (B, nhead, N, 1)
        e_dst = (h * self.a_dst).sum(dim=-1, keepdim=True)  # (B, nhead, N, 1)
        e = e_src + e_dst.transpose(-2, -1)  # (B, nhead, N, N) broadcast

        e = self.leaky_relu(e)

        # Mask non-adjacent nodes with -inf
        adj_expanded = adj.unsqueeze(1)  # (B, 1, N, N)
        e = e.masked_fill(adj_expanded == 0, float('-inf'))

        # Softmax attention
        alpha = F.softmax(e, dim=-1)  # (B, nhead, N, N)
        alpha = alpha.nan_to_num(0.0)  # handle all-masked rows
        alpha = self.dropout(alpha)

        # Aggregate
        out = torch.matmul(alpha, h)  # (B, nhead, N, head_dim)
        out = out.permute(0, 2, 1, 3).reshape(B, N, -1)  # (B, N, nhead*head_dim)

        return self.out_proj(out)


class GCNConvLayer(nn.Module):
    """Graph Convolutional Network layer (Kipf & Welling, 2017).

    Uses symmetric normalized adjacency: D^{-1/2} A D^{-1/2}.
    """

    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)

    def forward(self, x, adj):
        """
        Args:
            x: (B, N, d_model) node features
            adj: (B, N, N) adjacency matrix (with self-loops)
        Returns:
            out: (B, N, d_model)
        """
        # Symmetric normalization: D^{-1/2} A D^{-1/2}
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1)  # (B, N, 1)
        deg_inv_sqrt = deg.pow(-0.5)
        adj_norm = adj * deg_inv_sqrt * deg_inv_sqrt.transpose(-2, -1)

        # Message passing: AXW
        out = torch.matmul(adj_norm, x)  # (B, N, d_model)
        out = self.linear(out)

        return out


class GNNEncoderLayerResidual(nn.Module):
    """Single GNN encoder layer with pre-norm residual connection.

    Mirrors TransformerEncoderLayerResidual for consistency.
    """

    def __init__(self, d_model, nhead=2, head_dim=64, dim_feedforward=1024,
                 dropout=0.0, gnn_type="gat"):
        super().__init__()

        if gnn_type == "gat":
            self.conv = GATConvLayer(d_model, nhead, head_dim, dropout)
        elif gnn_type == "gcn":
            self.conv = GCNConvLayer(d_model)
        else:
            raise ValueError(f"Unknown GNN type: {gnn_type}")

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, adj, return_attention=False):
        """
        Args:
            src: (B, N, d_model) node features
            adj: (B, N, N) adjacency matrix
        Returns:
            src: (B, N, d_model) updated features
        """
        # Pre-norm GNN convolution + residual
        src2 = self.norm1(src)
        src2 = self.conv(src2, adj)
        src = src + self.dropout1(src2)

        # Pre-norm FFN + residual
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src2))))
        src = src + self.dropout2(src2)

        if return_attention:
            # For GAT, we could return attention weights, but skip for now
            return src, None
        return src


class GNNEncoder(nn.Module):
    """Stack of GNN encoder layers. Mirrors TransformerEncoder interface."""

    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, adj, obs_mask=None):
        """
        Args:
            src: (B, N, d_model) node features
            adj: (B, N, N) adjacency matrix
            obs_mask: (B, N) padding mask (True = padded)
        Returns:
            output: (B, N, d_model) encoded features
        """
        output = src

        for layer in self.layers:
            output = layer(output, adj)

            # Zero out padded nodes after each layer
            if obs_mask is not None:
                output = output * (~obs_mask).unsqueeze(-1).float()

        if self.norm is not None:
            output = self.norm(output)

        return output

    def get_attention_maps(self, src, adj, obs_mask=None):
        """For compatibility with analysis scripts."""
        attention_maps = []
        output = src

        for layer in self.layers:
            output, attn = layer(output, adj, return_attention=True)
            attention_maps.append(attn)

            if obs_mask is not None:
                output = output * (~obs_mask).unsqueeze(-1).float()

        if self.norm is not None:
            output = self.norm(output)

        return output, attention_maps
