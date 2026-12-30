"""Token lookup and the shared output projection."""

from torch import nn
from torch.nn import functional as F


class TokenEmbedding(nn.Embedding):
    def project(self, hidden):
        return F.linear(hidden, self.weight)
