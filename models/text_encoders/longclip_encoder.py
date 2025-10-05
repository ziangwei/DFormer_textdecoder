import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPTokenizer, CLIPConfig

class LongClipTextEncoder(nn.Module):
    """
    Standalone module to encode text descriptions using a configurable LongCLIP model.
    - Allows setting a custom max token length (e.g., 248).
    - Uses bfloat16 for improved performance on compatible hardware.
    """
    def __init__(self, max_length=248):
        super().__init__()
        self.model_name = "zer0int/LongCLIP-GmP-ViT-L-14"
        self.max_len = max_length

        # Load the base configuration from the pretrained model
        config = CLIPConfig.from_pretrained(self.model_name)

        # Modify the config to use the custom max_position_embeddings
        config.text_config.max_position_embeddings = self.max_len

        # Load the CLIPModel with the modified config
        self.clip_model = CLIPModel.from_pretrained(
            self.model_name,
            config=config,
        )

        # Load the tokenizer as usual
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_name)

        # Freeze the text model's parameters to preserve linguistic knowledge
        for param in self.clip_model.text_model.parameters():
            param.requires_grad = False

    def forward(self, text_descriptions):
        """
        Args:
            text_descriptions (list of str): The batch of text descriptions.
        
        Returns:
            text_embedding (Tensor): The raw text feature embedding from LongCLIP.
        """
        # Use the configured max_length during tokenization
        # Using padding="max_length" ensures all sequences are padded to the same size
        inputs = self.tokenizer(
            text=text_descriptions,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        ).to(self.clip_model.device)
        
        # The text model automatically uses the specified dtype from initialization
        text_outputs = self.clip_model.text_model(**inputs)
        text_embedding = text_outputs.pooler_output
        
        return text_embedding
