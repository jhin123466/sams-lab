"""Minimal pure-Python shim for the fairseq components used by Transformer-M.

This is NOT the real fairseq. It provides just enough API surface to load and
run the Transformer-M model source (models/transformer_m.py + modules/*) in
plain PyTorch on Windows, without compiling any Cython extensions.

Used components (verified against TM_src/Transformer-M source):
  fairseq.utils          -> get_activation_fn, get_available_activation_fns,
                            softmax, safe_hasattr
  fairseq.models         -> FairseqEncoder, FairseqEncoderModel,
                            register_model, register_model_architecture
  fairseq.modules        -> LayerNorm, FairseqDropout, LayerDropModuleList
  fairseq.modules.quant_noise -> quant_noise
  fairseq.modules.fairseq_dropout -> FairseqDropout
"""
