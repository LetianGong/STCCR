"""Optional social-aware user representation (STCCR Eqs. 12 and 13)."""

import torch
from torch import nn
from torch.nn import functional as F


class SocialAttention(nn.Module):
    """Aggregate friends with a per-user softmax, without a dense adjacency."""

    def __init__(self, users, width, edges):
        super().__init__()
        edges = torch.as_tensor(edges)
        if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype not in (torch.long, torch.int32):
            raise ValueError("Social edges must be a [2, E] integer array")
        if edges.numel() and (edges.min() < 0 or edges.max() >= users):
            raise ValueError("Social edges must use internal zero-based user IDs")
        # Friendships are undirected. Deduplicate reciprocal edges and keep
        # one self-loop per user, including isolated users.
        loops = torch.arange(users).expand(2, -1)
        pairs = torch.cat((edges.long(), edges.flip(0), loops), dim=1).unique(dim=1)
        self.register_buffer("edges", pairs, persistent=False)
        self.projection = nn.Linear(width, width, bias=False)
        self.attention = nn.Linear(width, 2, bias=False)

    def forward(self, embeddings, ids):
        dst, src = self.edges
        users = len(embeddings)
        left, right = self.attention(embeddings).unbind(1)
        logits = F.leaky_relu(left[dst] + right[src], negative_slope=0.2)
        maxima = logits.new_full((users,), -torch.inf)
        maxima.scatter_reduce_(0, dst, logits.detach(), reduce="amax")
        weights = (logits - maxima[dst]).exp()
        total = logits.new_zeros(users).index_add_(0, dst, weights)
        # Sparse COO multiplication avoids an [edges, embedding_dim] tensor.
        matrix = torch.sparse_coo_tensor(self.edges, weights / total[dst], (users, users))
        neighbors = torch.sparse.mm(matrix, self.projection(embeddings))
        return neighbors[ids].sigmoid()
