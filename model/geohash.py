"""Recover the spatial subdivision decisions of §4.1.1 from the released codes."""

import torch
from torch import nn
from torch.nn import functional as F


class GeohashBits(nn.Module):
    """Decode all 12 published symbols, retaining the position of each bit."""

    def __init__(self, width):
        super().__init__()
        # Both prepare_data.geohash and the release store base-36 character
        # IDs for a base-32 alphabet. E.g., "b" is 11 on disk but 10 in base 32.
        alphabet = "0123456789bcdefghjkmnpqrstuvwxyz"
        indices = torch.tensor([int(symbol, 36) for symbol in alphabet])
        bits = (torch.arange(32)[:, None] >> torch.arange(4, -1, -1)) & 1
        table = torch.zeros(36, 5)
        table[indices] = bits.float() * 2 - 1
        self.register_buffer("table", table, persistent=False)
        self.projection = nn.Linear(60, width, bias=False)
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, digits):
        ids = digits.long()
        if not ((digits == ids) & (ids >= 0) & (ids < 36)
                & (ids != 10) & (ids != 18) & (ids != 21) & (ids != 24)).all():
            raise ValueError("Invalid alphanumeric ID in a base-32 geohash")
        return self.projection(F.embedding(ids, self.table).flatten(-2))
