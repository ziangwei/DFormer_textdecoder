import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmseg.ops import resize

from .decode_head import BaseDecodeHead
from .ham_head import Hamburger

class TextGuidanceModuleV2(nn.Module):
    """
    This V2 module adds a learnable gate to the residual connection.
    This allows the model to learn how much of the text modulation to apply.
    """
    def __init__(self, text_embed_dim, visual_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(text_embed_dim, visual_channels),
            nn.ReLU(),
            nn.Linear(visual_channels, 2 * visual_channels)
        )
        # Learnable gate parameter: Initialized to zero, so the model starts by using only the original features.
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, visual_features, text_embedding):
        # 1. Generate gamma and beta as before
        mod_params = self.mlp(text_embedding)
        gamma, beta = torch.chunk(mod_params, 2, dim=1)

        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        
        # 2. Calculate the modulated features
        modulated_branch = (1 + gamma) * visual_features + beta
        
        # Apply the gated residual connection
        # We use tanh to keep the gate's influence bounded between -1 and 1 for stability.
        # final_features = original_features + (gate * modulated_features)
        final_features = visual_features + torch.tanh(self.gate) * modulated_branch
        
        return final_features

class TextGuidedHamHeadV2(BaseDecodeHead):
    def __init__(self, ham_channels=512, text_embed_dim=768, ham_kwargs=dict(), **kwargs):
        super(TextGuidedHamHeadV2, self).__init__(input_transform="multiple_select", **kwargs)
        self.ham_channels = ham_channels
        self.text_embed_dim = text_embed_dim # adaptive embedding dimension according to text encoders

        # Modules from original LightHamHead
        self.squeeze = ConvModule(
            sum(self.in_channels), self.ham_channels, 1,
            conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg,
        )
        self.hamburger = Hamburger(ham_channels, ham_kwargs, **kwargs)
        self.align = ConvModule(
            self.ham_channels, self.channels, 1,
            conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg
        )

        # Create a V2 fusion module for each feature map from the backbone
        self.fusion_modules = nn.ModuleDict()
        for i, in_channel in enumerate(self.in_channels):
             self.fusion_modules[f'stage_{i+2}'] = TextGuidanceModuleV2(self.text_embed_dim, in_channel)

    def forward(self, inputs, text_embedding):
        """Forward function."""
        inputs = self._transform_inputs(inputs) # This is a list of tensors
        
        # Modulate each feature map from the backbone individually
        # The residual connection is now handled inside the V2 module
        modulated_f2 = self.fusion_modules['stage_2'](inputs[0], text_embedding)
        modulated_f3 = self.fusion_modules['stage_3'](inputs[1], text_embedding)
        modulated_f4 = self.fusion_modules['stage_4'](inputs[2], text_embedding)
        
        modulated_inputs = [modulated_f2, modulated_f3, modulated_f4]
        
        # Resize and concatenate the modulated features
        resized_inputs = [
            resize(level, size=modulated_inputs[0].shape[2:], mode="bilinear", align_corners=self.align_corners)
            for level in modulated_inputs
        ]
        x = torch.cat(resized_inputs, dim=1)
        
        # The rest of the forward pass is the same
        x = self.squeeze(x)
        x = self.hamburger(x)
        output = self.align(x)
        output = self.cls_seg(output)
        return output