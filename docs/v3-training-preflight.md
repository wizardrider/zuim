# V3 generation adaptation: first implementation slice

## Measured calibration (owner-supplied reports; not independently rerun)

Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Qwen3.5-0.8B-Base revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68; 44 successful steps, 24 teacher steps, 5,872 processed tokens, 2,134 supervised tokens, 2,654,208 trainable parameters and 144 changed adapter tensors in each run. Same reported data and development hashes. FP32: 76.9314 s, 76.3277 tokens/s, allocated 5.1460 GiB, reserved 5.28125 GiB. FP16 recovery: 81.9112 s, 71.6874 tokens/s, allocated 6.7524 GiB, reserved 7.6016 GiB; 44 attempts, zero overflow retries, final scale 16. Earlier scale-128 mixed precision failed at gradient validation; reducing scale was consistent with resolving this run, but exact failing operation was not isolated. Evaluation scores match (original character 11/16, token 9/16, new character 6/12, token 6/12, non-Burmese 17/17). Native writing failed. No checkpoint artifacts, quality or inference-memory qualification. Single-run comparisons do not prove universal hardware performance.

Use FP32 default on T4; native BF16 AMP is an unqualified candidate on modern GPUs. FP16 remains explicit experimental calibration, with conservative scale and fail-closed gradient checks. No silent fallback. Training memory is distinct from the 2 GiB inference cap.

## Next gated generation experiment

Use the preferred post-trained Qwen3.5-0.8B candidate, not the Base calibration as a final foundation. Pin and review its exact local snapshot, license, tokenizer, and template. Compare post-trained control before training. Native Burmese writing, translation, technical and business instruction examples need human review; preserve English/code/general retention. Keep dataset groups and frozen train/validation/test partitions. Teacher candidates need task-specific qualification and source/output rights. Do not treat existing development cases as independent test data.

The precision selector and target-only loss are implemented. The generation preparation helper checks exact chat template prefix alignment and excludes validation/test and non-generation rows. It rejects exact prompt echoes, empty suffix, over-budget sequences and dataset changes. It never silently truncates, authorizes a dataset or downloads a model. Actual Qwen template behavior must be verified locally; if prefix alignment fails, inspect the template and implement a reviewed assistant mask rather than guessing. Only a synthetic fixture is tested here.

Next: admitted corpus and immutable post-trained snapshot; exact template smoke test; bounded 10k processed-token generation pilot with before/after blind writing review, target-only supervision, checkpoint/resume and retention. Proceed to 100k and then 2M only on demonstrated improvement and available existing compute. No training activation, checkpoint export, teacher API or payment in this change. No public raw owner reports or private data.
