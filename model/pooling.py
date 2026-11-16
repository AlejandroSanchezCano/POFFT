
# Built-in modules
from abc import ABC, abstractmethod

# Third-party modules
import torch
from torch import nn
from torchtyping import TensorType

class Pooling(nn.Module, ABC):

    def __init__(self):
        
        # Initialize nn.Module
        super().__init__()

    @abstractmethod
    def forward():
        pass

class MeanPooling(Pooling):

    def forward(
        self, 
        encoded: TensorType["batch", "seq_len", "hidden_size"],
        attention_mask: TensorType["batch", "seq_len"]
    ) -> TensorType["batch", "hidden_size"]:
        '''
        Apply mean pooling to the encoded representations with attention mask 
        and disregarding the special tokens.

        Parameters
        ----------
        encoded : TensorType["batch", "seq_len", "hidden_size"]
            Encoded representations of the input sequences.

        attention_mask : TensorType["batch", "seq_len"]
            Attention mask for the sequences.

        Returns
        -------
        TensorType["batch", "hidden_size"]
            Pooled representations of the input sequences.
        '''
        encoded = encoded[:, 1:-1, :] # (batch, seq_len, hidden_size)
        mask = attention_mask[:, 1:-1].unsqueeze(-1) # (batch, seq_len, 1)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1) # (batch, hidden_size)

        return pooled

class AttentionPooling(Pooling):
    
    def __init__(
        self, 
        hidden_size: int
    ):
        # Initialize nn.Module
        super().__init__()

        # Linear attention layer
        self.attention = nn.Linear(hidden_size, 1)

    def forward(
        self, 
        encoded: TensorType["batch", "seq_len", "hidden_size"],
        attention_mask: TensorType["batch", "seq_len"]
    ) -> tuple[
        TensorType["batch", "hidden_size"],
        TensorType["batch", "seq_len"]
    ]:
        '''
        Apply attention pooling to the encoded representations with attention 
        mask and disregarding the special tokens.

        Parameters
        ----------
        encoded : TensorType["batch", "seq_len", "hidden_size"]
            Encoded representations of the input sequences.

        attention_mask : TensorType["batch", "seq_len"]
            Attention mask for the sequences.

        Returns
        -------
        TensorType["batch", "hidden_size"]
            Pooled representations of the input sequences.
        TensorType["batch", "seq_len"]
            Attention weights for the input sequences.
        '''
        # Disregard special tokens
        encoded = encoded[:, 1:-1, :] # (batch, seq_len, hidden_size)
        mask = attention_mask[:, 1:-1].unsqueeze(-1) # (batch, seq_len, 1)
        
        # Compute attention scores
        attention_scores = self.attention(encoded) # (batch, seq_len, 1)
        attention_scores = attention_scores.masked_fill(
            mask == 0, 
            float('-inf')
        ) # (batch, seq_len, 1)
        
        # Compute attention weights
        attention_weights = torch.softmax(
            attention_scores, 
            dim=1
        ) # (batch, seq_len, 1)
        
        # Compute pooled representation
        pooled = (encoded * attention_weights).sum(dim=1) # (batch, hidden_size)

        return pooled, attention_weights.squeeze(-1)

if __name__ == "__main__":
    # Test the mean_pool function
    batch_size = 2
    seq_len = 5
    hidden_size = 25

    encoded = torch.rand(batch_size, seq_len, hidden_size)
    attention_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])

    # Mean pooling
    mean_pool = MeanPooling()
    pooled = mean_pool(encoded, attention_mask)
    print("Pooled Output:", pooled.shape)

    # Attention pooling
    attention_pool = AttentionPooling(hidden_size)
    pooled_attention, attention_weights = attention_pool(encoded, attention_mask)
    print("Pooled Attention Output:", pooled_attention.shape)
    print("Attention Weights:", attention_weights.shape)
    print(attention_weights)