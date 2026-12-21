"""User–venue retrieval and short-term transitions for STCCR classification."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class RetrievalHead(nn.Module):
    """Learn user–venue affinities in a shared 64-dimensional space.

    The two tasks score opposite directions of the same interaction. The
    parameter count is linear in both vocabulary sizes. All residual scores
    start at zero so an older classifier keeps its predictions on reload.
    """

    def __init__(self, users, venues, loc_dim, task):
        super().__init__()
        dim = 64
        self.scale = math.sqrt(dim)
        self.user = nn.Parameter(torch.empty(users, dim))
        self.venue = nn.Parameter(torch.empty(venues, dim))
        if task == "POI":
            self.transition = nn.Parameter(torch.empty(venues, loc_dim))
            self.revisit = nn.Parameter(torch.empty(32))
        else:
            self.attention = nn.Parameter(torch.empty(venues, 1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        # Start with distinct query vectors so venue factors receive gradients
        # immediately. Use a local generator to preserve shared model RNG state.
        generator = torch.Generator().manual_seed(torch.initial_seed())
        vectors = torch.empty(self.user.shape, device="cpu")
        self.user.copy_(nn.init.orthogonal_(vectors, generator=generator))
        for parameter in self.parameters():
            if parameter is not self.user:
                parameter.zero_()

    def link(self, loc, lengths):
        """Pool observed visits and compare with every candidate user."""
        mask = torch.arange(loc.size(1), device=loc.device) < lengths[:, None]
        attention = F.embedding(loc, self.attention).squeeze(-1)
        attention = attention.masked_fill(~mask, -torch.inf).softmax(-1)
        query = torch.bmm(attention.unsqueeze(1), F.embedding(loc, self.venue)).squeeze(1)
        return 2 * self.scale * F.linear(query, F.normalize(self.user))

    def predict(self, loc, ids, layout, last):
        """Combine user preferences, the current venue and recent returns."""
        query = F.normalize(F.embedding(ids, self.user))
        preferences = 2 * self.scale * F.linear(query, self.venue)
        transitions = self.scale * F.linear(F.normalize(last), self.transition)

        # Each target can only attend to visits in its own observed prefix.
        # An offset can promote or suppress a return. Repeated visits add up.
        offset = torch.arange(min(loc.size(1), self.revisit.numel()), device=loc.device)
        steps = layout.steps[:, None] - offset
        visited = loc[layout.rows[:, None], steps.clamp_min(0)]
        bias = self.scale * self.revisit[offset] * (steps >= 0)
        return preferences[layout.rows].scatter_add(1, visited, bias) + transitions
