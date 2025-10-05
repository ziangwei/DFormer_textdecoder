import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class JinaClipv2TextEncoder(nn.Module):
    """
    Standalone module to encode text descriptions into feature embeddings using JinaCLIP-v2.
    """
    def __init__(self):
        super().__init__()
        self.model_name = "jinaai/jina-clip-v2"

        # Load the model using AutoModel with trust_remote_code=True
        # torch_dtype="auto" will automatically use bfloat16 on compatible GPUs
        self.model = AutoModel.from_pretrained(
            self.model_name, 
            trust_remote_code=True, 
            torch_dtype=torch.float16
        )
        
        # Load the corresponding tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # Freeze the entire model to preserve its knowledge
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, text_descriptions):
        """
        Args:
            text_descriptions (list of str): The batch of text descriptions.
        
        Returns:
            text_embedding (Tensor): The L2-normalized text feature embedding from JinaCLIP.
        """
        # The .encode_text() method returns a NumPy array by default.
        embedding_np = self.model.encode_text(
            text_descriptions,
            show_progress_bar=False  # Disable the progress bar
        )
        
        # 1. Convert the NumPy array to a PyTorch Tensor.
        embedding_tensor = torch.from_numpy(embedding_np)
        
        # 2. Ensure the new tensor is on the same device as the model (e.g., your GPU).
        device = next(self.model.parameters()).device
        embedding_tensor = embedding_tensor.to(device)
        
        return embedding_tensor
