"""multiarch_hic — 4 architectures x {9f, 10f (+Hi-C as 10th input)} x {plain, teacher-history}.

Self-contained package (branch ``hic-integration``) implementing:
  * ``soffritto``      : original bidirectional LSTM, full-chromosome protocol
  * ``autoformer``     : repo Autoformer (genomic) + teacher-history decoder initialisation
  * ``itransformer``   : repo iTransformer (genomic) + teacher-history conditioning head
  * ``patchtst``       : repo PatchTST (genomic) + teacher-history conditioning head

Honest protocol: train chroms 1..22 excl. 6/9, train-only scalers, select/early-stop on val
chr6 KL, single final test evaluation on chr9 with the best-val checkpoint.
See ``README.md`` for the full methodology, configs and benchmark table.
"""

__all__ = ["PACKAGE_NAME"]
PACKAGE_NAME = "multiarch_hic"
