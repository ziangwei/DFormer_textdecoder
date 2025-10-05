import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmseg.ops import resize
from einops import rearrange
import numbers

from .decode_head import BaseDecodeHead

# ##########################################################################
# ## Helper Modules (Unchanged)
# ##########################################################################
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type='WithBias'):
        super(LayerNorm, self).__init__()
        self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x = self.dwconv(x)
        x = F.gelu(x)
        x = self.project_out(x)
        return x

class TextGuidanceModule(nn.Module):
    def __init__(self, text_embed_dim, visual_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(text_embed_dim, visual_channels),
            nn.ReLU(),
            nn.Linear(visual_channels, 2 * visual_channels)
        )

    def forward(self, visual_features, text_embedding):
        mod_params = self.mlp(text_embedding)
        gamma, beta = torch.chunk(mod_params, 2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return (1 + gamma) * visual_features + beta

# ##########################################################################
# ## NEW: DifferentialAttention Module
# ##########################################################################
class DifferentialAttention(nn.Module):
    """
    Corrected implementation of Differential Attention for 2D features,
    based on the official paper and implementation.
    """
    def __init__(self, dim, num_heads, bias=False, lambda_init=0.8):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.lambda_init = lambda_init

        # --- KEY CHANGE 1: Separate projections for Q, K, V ---
        # Q and K projections output 2*dim channels to be split into two groups.
        # V projection outputs 2*dim channels as per the paper's V in R^(N x 2d).
        self.W_q = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.W_k = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.W_v = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.W_o = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        
        # --- KEY CHANGE 2: Learnable lambda parameter ---
        # A simple learnable scalar for lambda. The paper's reparameterization is more complex
        # but this captures the core idea of a learnable weight.
        self.lmbda = nn.Parameter(torch.tensor(lambda_init))

        # --- KEY CHANGE 3: Headwise Normalization ---
        # The paper uses GroupNorm or RMSNorm per head. GroupNorm is suitable here.
        # It normalizes the output of each head independently before concatenation.
        # V has 2*dim channels, so we have num_heads groups of size 2*head_dim.
        self.norm = nn.GroupNorm(num_groups=self.num_heads, num_channels=dim * 2)

    def forward(self, x):
        b, c, h, w = x.shape
        
        # Project inputs to queries, keys, and values
        Q_proj = self.W_q(x)  # (b, 2*c, h, w)
        K_proj = self.W_k(x)  # (b, 2*c, h, w)
        V = self.W_v(x)      # (b, 2*c, h, w)
        
        # Split Q and K into two groups (Q1, Q2 and K1, K2)
        Q1_proj, Q2_proj = Q_proj.chunk(2, dim=1) # Each is (b, c, h, w)
        K1_proj, K2_proj = K_proj.chunk(2, dim=1) # Each is (b, c, h, w)

        # Reshape for multi-head attention calculation
        # Rearrange from (b, c, h, w) -> (b, num_heads, h*w, head_dim)
        Q1 = rearrange(Q1_proj, 'b (head d) h w -> b head (h w) d', head=self.num_heads)
        Q2 = rearrange(Q2_proj, 'b (head d) h w -> b head (h w) d', head=self.num_heads)
        K1 = rearrange(K1_proj, 'b (head d) h w -> b head (h w) d', head=self.num_heads)
        K2 = rearrange(K2_proj, 'b (head d) h w -> b head (h w) d', head=self.num_heads)
        # V is rearranged to match the output shape after attention
        # (b, 2*c, h, w) -> (b, num_heads, h*w, 2*head_dim)
        V = rearrange(V, 'b (head d) h w -> b head (h w) d', head=self.num_heads)
        
        # --- CORE LOGIC: Compute two attention maps and subtract ---
        A1 = torch.matmul(Q1, K1.transpose(-2, -1)) * self.scale # (b, num_heads, hw, hw)
        A2 = torch.matmul(Q2, K2.transpose(-2, -1)) * self.scale # (b, num_heads, hw, hw)
        
        attention1 = F.softmax(A1, dim=-1)
        attention2 = F.softmax(A2, dim=-1)
        
        attention = attention1 - self.lmbda * attention2 # (b, num_heads, hw, hw)
        
        # Apply attention weights to values
        O = torch.matmul(attention, V) # (b, num_heads, hw, 2*head_dim)
        
        # Reshape back to 4D tensor for Conv layers
        O = rearrange(O, 'b head (h w) d -> b (head d) h w', h=h, w=w) # (b, 2*c, h, w)
        
        # --- Headwise normalization and scaling ---
        # The paper applies normalization to each head's output and scales by (1 - lambda_init).
        O_normalized = self.norm(O)
        O_scaled = O_normalized * (1 - self.lambda_init)

        # Final linear projection
        output = self.W_o(O_scaled) # (b, c, h, w)
        
        return output

# ##########################################################################
# ## TransformerBlock (Now using DifferentialAttention)
# ##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias'):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = DifferentialAttention(dim, num_heads, bias=bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

# ##########################################################################
# ## Main HierarchicalTextDecoder Implementation (Using Differential Transformer)
# ##########################################################################
class HierarchicalTextDecoder(BaseDecodeHead):
    def __init__(self, num_transformer_blocks=2, text_embed_dim=512, **kwargs):
        super(HierarchicalTextDecoder, self).__init__(input_transform="multiple_select", **kwargs)
        
        self.text_embed_dim = text_embed_dim
        s2_channels, s3_channels, s4_channels = self.in_channels 
        
        self.prompt_guidance_4 = TextGuidanceModule(self.text_embed_dim, s4_channels)
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=s4_channels, num_heads=8) for _ in range(num_transformer_blocks)
        ])
        
        self.up4_3 = nn.ConvTranspose2d(s4_channels, s3_channels, kernel_size=4, stride=2, padding=1)
        self.prompt_guidance_3 = TextGuidanceModule(self.text_embed_dim, s3_channels)
        self.reduce_chan_level3 = nn.Conv2d(s3_channels * 2, s3_channels, kernel_size=1, bias=False)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=s3_channels, num_heads=4) for _ in range(num_transformer_blocks)
        ])

        self.up3_2 = nn.ConvTranspose2d(s3_channels, s2_channels, kernel_size=4, stride=2, padding=1)
        self.prompt_guidance_2 = TextGuidanceModule(self.text_embed_dim, s2_channels)
        self.reduce_chan_level2 = nn.Conv2d(s2_channels * 2, s2_channels, kernel_size=1, bias=False)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=s2_channels, num_heads=2) for _ in range(num_transformer_blocks)
        ])

        self.refinement = TransformerBlock(dim=s2_channels, num_heads=2)
        self.output_conv = ConvModule(
            s2_channels, self.channels, 1,
            conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg
        )

    def forward(self, inputs, text_embedding):
        features_s2, features_s3, features_s4 = self._transform_inputs(inputs)
        modulated_s4 = self.prompt_guidance_4(features_s4, text_embedding)
        decoded_s4 = self.decoder_level4(modulated_s4)
        upsampled_from_s4 = self.up4_3(decoded_s4)
        modulated_upsampled_3 = self.prompt_guidance_3(upsampled_from_s4, text_embedding)
        concatenated_s3 = torch.cat([modulated_upsampled_3, features_s3], dim=1)
        reduced_s3 = self.reduce_chan_level3(concatenated_s3)
        decoded_s3 = self.decoder_level3(reduced_s3)
        upsampled_from_s3 = self.up3_2(decoded_s3)
        modulated_upsampled_2 = self.prompt_guidance_2(upsampled_from_s3, text_embedding)
        concatenated_s2 = torch.cat([modulated_upsampled_2, features_s2], dim=1)
        reduced_s2 = self.reduce_chan_level2(concatenated_s2)
        decoded_s2 = self.decoder_level2(reduced_s2)
        refined_features = self.refinement(decoded_s2)
        output = self.output_conv(refined_features)
        output = self.cls_seg(output)
        return output