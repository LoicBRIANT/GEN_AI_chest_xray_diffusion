from __future__ import annotations
from typing import Sequence, Optional

import torch
import torch.nn as nn

from .blocks import (
    TimeMLP,
    ContextMLP,
    ResBlock,
    AttnBlock,
    Downsample,
    Upsample,
)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions: Sequence[int] = (16, 8),
        num_classes: Optional[int] = 2,
        time_emb_dim: int = 128,
        dropout: float = 0.1,
        image_size: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.image_size = image_size

        time_hidden = base_channels * 4
        self.time_mlp = TimeMLP(time_emb_dim, time_hidden)

        if num_classes is not None:
            self.class_mlp = ContextMLP(num_classes, time_hidden)
        else:
            self.class_mlp = None

        # ----- ENCODER -----
        self.init_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.downs = nn.ModuleList()
        ch = base_channels
        input_block_chans = [ch]
        cur_res = image_size

        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                blocks = nn.ModuleList(
                    [ResBlock(ch, out_ch, time_emb_dim=time_hidden, dropout=dropout)]
                )
                ch = out_ch
                if cur_res in attn_resolutions:
                    blocks.append(AttnBlock(ch))
                self.downs.append(blocks)
                input_block_chans.append(ch)
            # downsample sauf au dernier niveau
            if level != len(channel_mults) - 1:
                self.downs.append(nn.ModuleList([Downsample(ch)]))
                input_block_chans.append(ch)
                cur_res //= 2

        # ----- BOTTLENECK -----
        self.mid_block1 = ResBlock(ch, ch, time_emb_dim=time_hidden, dropout=dropout)
        self.mid_attn = AttnBlock(ch)
        self.mid_block2 = ResBlock(ch, ch, time_emb_dim=time_hidden, dropout=dropout)

        # ----- DECODER -----
        self.ups = nn.ModuleList()
        for level, mult in list(enumerate(channel_mults))[::-1]:
            out_ch = base_channels * mult
            for i in range(num_res_blocks + 1):
                skip_ch = input_block_chans.pop()
                blocks = nn.ModuleList(
                    [ResBlock(ch + skip_ch, out_ch, time_emb_dim=time_hidden, dropout=dropout)]
                )
                ch = out_ch
                if cur_res in attn_resolutions:
                    blocks.append(AttnBlock(ch))
                # upsample apres le dernier bloc du niveau, sauf au plus haut niveau
                if level != 0 and i == num_res_blocks:
                    blocks.append(Upsample(ch))
                    cur_res *= 2
                self.ups.append(blocks)

        # ----- HEAD -----
        self.out_norm = nn.GroupNorm(num_groups=min(8, ch), num_channels=ch)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(ch, in_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: (B, in_channels, H, W) image bruitee
        t: (B,) timesteps entiers ou flottants
        c: (B, num_classes) one-hot, ou None
        """
        # time + class embedding
        t_emb = self.time_mlp(t)
        if self.class_mlp is not None:
            if c is None:
                c = torch.zeros(x.size(0), self.num_classes, device=x.device, dtype=x.dtype)
            t_emb = t_emb + self.class_mlp(c)

        # init
        h = self.init_conv(x)
        skips = [h]

        # encoder
        for module_list in self.downs:
            for layer in module_list:
                if isinstance(layer, ResBlock):
                    h = layer(h, t_emb)
                else:
                    h = layer(h)
            skips.append(h)

        # bottleneck
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # decoder
        for module_list in self.ups:
            # le premier element est toujours un ResBlock qui prend skip
            first = module_list[0]
            assert isinstance(first, ResBlock)
            h = torch.cat([h, skips.pop()], dim=1)
            h = first(h, t_emb)
            for layer in module_list[1:]:
                h = layer(h)

        h = self.out_conv(self.out_act(self.out_norm(h)))
        return h
