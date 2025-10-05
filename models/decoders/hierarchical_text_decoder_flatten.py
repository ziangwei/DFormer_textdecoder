import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from einops import rearrange
import numbers

from .decode_head import BaseDecodeHead

# --- Helper Classes (Unchanged) ---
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

# --- Corrected and Stabilized FocusedLinearAttention Class ---
class FocusedLinearAttention(nn.Module):
    def __init__(self, dim, num_heads, bias=False, focusing_factor=3, kernel_size=5):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.focusing_factor = focusing_factor

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.dwc = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=bias)
        self.scale = nn.Parameter(torch.zeros(1, 1, dim))
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w

        q, k, v = self.qkv(x).chunk(3, dim=1)
        dwc_v = self.dwc(v)

        q, k, v = to_3d(q), to_3d(k), to_3d(v)

        # --- Focused Function (f_p) ---
        q = F.relu(q) + 1e-6
        k = F.relu(k) + 1e-6
        
        scale = F.softplus(self.scale)
        q = q / scale
        k = k / scale
        
        q_norm = q.norm(dim=-1, keepdim=True)
        k_norm = k.norm(dim=-1, keepdim=True)
        
        q = q ** self.focusing_factor
        k = k ** self.focusing_factor

        q = (q / q.norm(dim=-1, keepdim=True)) * q_norm
        k = (k / k.norm(dim=-1, keepdim=True)) * k_norm
        
        q = rearrange(q, 'b n (head d) -> b head n d', head=self.num_heads)
        k = rearrange(k, 'b n (head d) -> b head n d', head=self.num_heads)
        v = rearrange(v, 'b n (head d) -> b head n d', head=self.num_heads)

        # --- Linear Attention with Stabilization ---
        # --- FIX IS HERE: Added (n ** -0.5) scaling factor ---
        k_scaled = k * (n ** -0.5)
        v_scaled = v * (n ** -0.5)

        # Switched to matmul for clarity, equivalent to the original einsum but easier to debug
        k_t_v = torch.matmul(k_scaled.transpose(-2, -1), v_scaled)

        # Normalization term 'z'
        z = 1 / (torch.einsum('b h n d, b h d -> b h n', q, k.sum(dim=2)) + 1e-6)
        
        # Final attention output
        attn_output = torch.matmul(q, k_t_v) * z.unsqueeze(-1)
        attn_output = rearrange(attn_output, 'b head n d -> b n (head d)')

        output = to_4d(attn_output, h, w) + dwc_v
        output = self.proj_out(output)
        
        return output

# --- Corrected TransformerBlock Class ---
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', 
                 focusing_factor=3, kernel_size=5): # Added focusing_factor and kernel_size
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        
        # Use the corrected FocusedLinearAttention
        self.attn = FocusedLinearAttention(dim, num_heads, bias=bias, 
                                           focusing_factor=focusing_factor, 
                                           kernel_size=kernel_size)
        
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

# --- Main Decoder Class (with updated TransformerBlock instantiation) ---
class HierarchicalTextDecoderFLatten(BaseDecodeHead):
    def __init__(self, num_transformer_blocks=2, text_embed_dim=768, **kwargs):
        super(HierarchicalTextDecoderFLatten, self).__init__(input_transform="multiple_select", **kwargs)
        
        self.text_embed_dim = text_embed_dim
        
        s2_channels, s3_channels, s4_channels = self.in_channels 
        
        # --- Decoder using corrected FLatten Transformer blocks ---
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