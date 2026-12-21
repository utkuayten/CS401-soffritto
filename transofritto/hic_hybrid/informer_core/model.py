"""Informer encoder/decoder stack, copied from the repo's
``transofritto/informer/models/model.py`` (branch ``main`` @ f038363) and trimmed:

* relative imports (``.attn``, ``.decoder``, ``.embed``, ``.encoder``) so this package is
  self contained and does not depend on the top-level ``informer`` package name;
* the optional wavelet tokenizer / pywt dependency and the unused ``rt2_to_dec`` layer
  are removed;
* everything else (embeddings, Prob/Full attention, distil conv, ``LogSoftmax`` output)
  is numerically identical to the repo implementation.
"""

import torch
import torch.nn as nn

from .attn import AttentionLayer, ProbAttention, FullAttention
from .decoder import DecoderLayer, Decoder
from .embed import DataEmbedding
from .encoder import EncoderLayer, Encoder, ConvLayer


class Informer(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len,
                 factor=5, d_model=512, n_heads=8, e_layers=3, d_layers=2, d_ff=512,
                 dropout=0.0, attn='prob', embed='timeF', freq='w', activation='gelu',
                 output_attention=False, distil=True, mix=True):
        super().__init__()
        self.pred_len = out_len
        self.output_attention = output_attention
        self.enc_in = enc_in
        self.dec_in = dec_in
        self.c_out = c_out
        self.seq_len = seq_len

        # Embeddings
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)

        # Attention kind
        Attn = ProbAttention if attn == 'prob' else FullAttention

        # Encoder
        self.encoder = Encoder(
            [EncoderLayer(
                AttentionLayer(Attn(False, factor, attention_dropout=dropout, output_attention=output_attention),
                               d_model, n_heads, mix=False),
                d_model, d_ff, dropout=dropout, activation=activation
            ) for _ in range(e_layers)],
            [ConvLayer(d_model) for _ in range(e_layers - 1)] if distil else None,
            norm_layer=nn.LayerNorm(d_model)
        )

        # Decoder
        self.decoder = Decoder(
            [DecoderLayer(
                AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False),
                               d_model, n_heads, mix=mix),
                AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                               d_model, n_heads, mix=False),
                d_model, d_ff, dropout=dropout, activation=activation
            ) for _ in range(d_layers)],
            norm_layer=nn.LayerNorm(d_model)
        )

        self.projection = nn.Linear(d_model, c_out, bias=True)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)

        dec_out = self.projection(dec_out)
        dec_out = self.log_softmax(dec_out)

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        return dec_out[:, -self.pred_len:, :]
