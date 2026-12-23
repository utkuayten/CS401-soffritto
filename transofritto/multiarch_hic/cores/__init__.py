"""Vendored architecture cores for the multiarch_hic package.

Each subpackage holds a clean, self-contained copy of the genomic-adapted model code from
the repo (imports rewritten to package-relative, no CUDA-only or optional heavy imports):

* ``patchtst``     <- repo/PatchTST/PatchTST_supervised/{models/PatchTST.py,layers/*}
* ``autoformer``   <- repo/PatchTST/PatchTST_supervised/{models/Autoformer.py,layers/*}
* ``itransformer`` <- repo/iTransformer/{model/iTransformer.py,layers/*}

Modifications relative to the repo copies are marked with ``[multiarch_hic]`` comments and
listed in the package README (``transofritto/multiarch_hic/README.md``).
"""
