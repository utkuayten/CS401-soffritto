# multiarch_hic — smoke test & invariant report

Generated: 2026-12-23 20:28:49

## Summary

- data invariants: **True**
- model invariants (all arch x mode x 9f/10f on MPS): **True**
- soffritto invariants: **True**
- repo equivalence: **True**
- smoke training runs (14 conditions): **True**

## Model invariants

| condition | shape | loss | logprob norm err | batch_y perturb Δ | x_teacher perturb Δ | teacher eval | reload Δ cpu | reload Δ mps | params (trainable) | ok |
|---|---|---|---|---|---|---|---|---|---|---|
| autoformer_9f_plain | (4, 1, 16) | 0.8077 | 1.2e-07 | 0.0e+00 | 0.000e+00 | True | 0.0e+00 | 0.0e+00 | 469344 | True |
| autoformer_9f_teacher_history | (4, 1, 16) | 0.9064 | 2.4e-07 | 0.0e+00 | 1.988e-01 | True | 0.0e+00 | 0.0e+00 | 469344 | True |
| autoformer_10f_plain | (4, 1, 16) | 0.8210 | 1.2e-07 | 0.0e+00 | 0.000e+00 | True | 0.0e+00 | 0.0e+00 | 469552 | True |
| autoformer_10f_teacher_history | (4, 1, 16) | 0.7082 | 1.2e-07 | 0.0e+00 | 1.763e-01 | True | 0.0e+00 | 0.0e+00 | 469552 | True |
| itransformer_9f_plain | (4, 1, 16) | 0.4303 | 2.4e-07 | 0.0e+00 | 0.000e+00 | True | 0.0e+00 | 0.0e+00 | 2639521 | True |
| itransformer_9f_teacher_history | (4, 1, 16) | 0.4262 | 2.4e-07 | 0.0e+00 | 1.055e-02 | True | 0.0e+00 | 0.0e+00 | 2710257 | True |
| itransformer_10f_plain | (4, 1, 16) | 0.4243 | 2.4e-07 | 0.0e+00 | 0.000e+00 | True | 0.0e+00 | 0.0e+00 | 2639537 | True |
| itransformer_10f_teacher_history | (4, 1, 16) | 0.4243 | 2.4e-07 | 0.0e+00 | 1.004e-02 | True | 0.0e+00 | 0.0e+00 | 2710273 | True |
| patchtst_9f_plain | (4, 1, 16) | 0.4944 | 2.4e-07 | 0.0e+00 | 0.000e+00 | True | 0.0e+00 | 0.0e+00 | 601026 | True |
| patchtst_9f_teacher_history | (4, 1, 16) | 0.4999 | 2.4e-07 | 0.0e+00 | 1.296e-02 | True | 0.0e+00 | 0.0e+00 | 761874 | True |
| patchtst_10f_plain | (4, 1, 16) | 0.4785 | 2.4e-07 | 0.0e+00 | 0.000e+00 | True | 0.0e+00 | 0.0e+00 | 601058 | True |
| patchtst_10f_teacher_history | (4, 1, 16) | 0.4776 | 2.4e-07 | 0.0e+00 | 9.779e-03 | True | 0.0e+00 | 0.0e+00 | 761906 | True |

## Repo equivalence

```json
{
 "ok": true,
 "per_arch": {
  "itransformer": {
   "arch": "itransformer",
   "ok": true,
   "max_abs_diff_10f": 0.0,
   "strict_load_10f": true,
   "max_abs_diff_9f": 0.0,
   "strict_load_9f": true,
   "returncode": 0
  },
  "patchtst": {
   "arch": "patchtst",
   "ok": true,
   "max_abs_diff_10f": 0.0,
   "strict_load_10f": true,
   "max_abs_diff_9f": 0.0,
   "strict_load_9f": true,
   "returncode": 0
  },
  "autoformer": {
   "arch": "autoformer",
   "ok": true,
   "repo_enc10_dec16_bug": true,
   "repo_enc10_dec16_error": "Sizes of tensors must match except in dimension 1. Expected size 10 but got size 16 for tensor number 1 in the list.",
   "repo_eval_cuda_bug": true,
   "repo_eval_cuda_error": "AssertionError: Torch not compiled with CUDA enabled",
   "equiv_enc16_trainmode_max_abs_diff": 0.0,
   "strict_load_enc16": true,
   "ours_enc10_dec16_shape": [
    3,
    1,
    16
   ],
   "ours_enc10_dec16_finite": true,
   "ours_enc10_logprob_norm_err": 1.1920928955078125e-07,
   "returncode": 0
  }
 }
}
```

## Smoke training runs (2 epochs, few steps)

| run_id | arch | nf | mode | status | val KL | test KL | epochs | epoch sec | wall s | ok |
|---|---|---|---|---|---|---|---|---|---|---|

> Smoke-run metrics come from 4 steps/epoch and 2-batch val/test subsets — they only
> validate plumbing (finite loss, checkpoint, record); they are NOT performance numbers.

