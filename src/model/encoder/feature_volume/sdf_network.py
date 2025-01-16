import torch
from torch import nn
import numpy as np
from torch import Tensor
from jaxtyping import Float

from .embedding import Embedding


class LatentSDFLayer(nn.Module):
    def __init__(self,
                 d_in=3,
                 d_out=129,
                 d_hidden=128,
                 n_layers=4,
                 skip_in=(4,),
                 multires=0,
                 bias=0.5,
                 geometric_init=True,
                 weight_norm=True,
                 activation='softplus',
                 d_conditional_feature=16):
        super(LatentSDFLayer, self).__init__()

        self.d_conditional_feature = d_conditional_feature

        # concat latent code for ench layer input excepting the first layer and the last layer
        dims_in = [d_in] + [d_hidden + d_conditional_feature for _ in range(n_layers - 2)] + [d_hidden]
        dims_out = [d_hidden for _ in range(n_layers - 1)] + [d_out]

        self.embed_fn_fine = None

        if multires > 0:
            embed_fn = Embedding(in_channels=d_in, N_freqs=multires)  # * include the input
            self.embed_fn_fine = embed_fn
            dims_in[0] = embed_fn.out_channels

        self.num_layers = n_layers
        self.skip_in = skip_in

        for l in range(0, self.num_layers - 1):
            if l in self.skip_in:
                in_dim = dims_in[l] + dims_in[0]
            else:
                in_dim = dims_in[l]

            out_dim = dims_out[l]
            lin = nn.Linear(in_dim, out_dim)

            if geometric_init:  # - from IDR code,
                if l == self.num_layers - 2:    # last layer, adds bias to adjust radius
                    nn.init.normal_(lin.weight, mean=np.sqrt(np.pi) / np.sqrt(in_dim), std=0.0001)
                    nn.init.constant_(lin.bias, -bias)
                    # the channels for latent codes are set to 0
                    nn.init.constant_(lin.weight[:, -d_conditional_feature:], 0.0)
                    nn.init.constant_(lin.bias[-d_conditional_feature:], 0.0)

                elif multires > 0 and l == 0:  # the first layer
                    nn.init.constant_(lin.bias, 0.0)
                    # * the channels for position embeddings are set to 0
                    nn.init.constant_(lin.weight[:, 3:], 0.0)
                    # * the channels for the xyz coordinate (3 channels) for initialized by normal distribution
                    nn.init.normal_(lin.weight[:, :3], 0.0, np.sqrt(2) / np.sqrt(out_dim))
                
                elif multires > 0 and l in self.skip_in:    # never active! self.num_layers=4
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
                    # * the channels for position embeddings (and conditional_feature) are initialized to 0
                    nn.init.constant_(lin.weight[:, -(dims_in[0] - 3 + d_conditional_feature):], 0.0)
                
                else:
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
                    # the channels for latent code are initialized to 0
                    nn.init.constant_(lin.weight[:, -d_conditional_feature:], 0.0)

            if weight_norm:
                lin = nn.utils.weight_norm(lin)

            setattr(self, "lin" + str(l), lin)

        if activation == 'softplus':
            self.activation = nn.Softplus(beta=100)
        elif activation == 'relu':
            assert activation == 'relu'
            self.activation = nn.ReLU()
        elif activation == 'identity':
            # Identity
            self.activation = lambda x: x
        else:
            raise ValueError("Unknown activation function")

    def forward(
        self, 
        inputs: Float[Tensor, "n_pts 3"], 
        latent: Float[Tensor, "n_pts d_conditional_feature"]
    ):
        inputs = inputs
        if self.embed_fn_fine is not None:
            inputs = self.embed_fn_fine(inputs)

        # - only for lod1 network can use the pretrained params of lod0 network

        if latent.shape[1] != self.d_conditional_feature:
            latent = torch.cat([latent, latent], dim=1)

        x = inputs
        for l in range(0, self.num_layers - 1):
            lin = getattr(self, "lin" + str(l))

            # * due to the conditional bias, different from original neus version
            if l in self.skip_in:   # never active! self.num_layers=4
                x = torch.cat([x, inputs], 1) / np.sqrt(2)

            if 0 < l < self.num_layers - 1:
                x = torch.cat([x, latent], 1)

            x = lin(x)

            if l < self.num_layers - 2:
                x = self.activation(x)

        return x
    
    def gradient(
        self, 
        x: Float[Tensor, "n_pts 3"],
        conditional_volume: Float[Tensor, "n_pts d_conditional_feature"]
    ):
        """
        return the gradient of specific lod
        :param x:
        :return:
        """
        x.requires_grad_(True)
        output = self.forward(x, conditional_volume)
        y = output[..., :1]

        d_output = torch.ones_like(y, requires_grad=False, device=y.device)
        # ! Distributed Data Parallel doesn’t work with torch.autograd.grad()
        # ! (i.e. it will only work if gradients are to be accumulated in .grad attributes of parameters).
        gradients = torch.autograd.grad(
            outputs=y,
            inputs=x,
            grad_outputs=d_output,
            create_graph=True,
            retain_graph=True,
            only_inputs=True)[0]
        return gradients.unsqueeze(1)