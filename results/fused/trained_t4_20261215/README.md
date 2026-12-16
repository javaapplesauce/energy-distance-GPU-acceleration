# Trained checkpoint continuation, December 15

Primary `edcloud-lr2e-05-s100` checkpoint from the `edcloud-models-s100` release,
verified against GitHub's archive SHA-256 and the extracted model SHA-256.
See `../validation/model_release.json` for every extracted file hash.

`tiny_small_summary.json` records the visible Colab evidence, including all raw
paired timing samples, exact run settings and sampled-subset ID hashes. This
summary is transcribed from the notebook output; the full raw archive has not
yet been exported. Both 50-query samples passed comparisons against the literal
CPU FP64 reference over **all** documents and queries. CPU/GPU scoring shares
GPU-encoded inputs (`--skip-cpu-encode`), so this does not validate CPU encoding.

Timing medians: tiny 77.18 ms PyTorch / 75.36 ms fused (overlapping distributions);
small 752.11 / 712.84 ms (1.055x). Small peak PyTorch-allocated memory was
1,511,663,104 / 1,460,983,808 bytes. These exclude encoding and metrics and do not
measure total process/driver/JIT VRAM. Report50k equivalence is still pending,
so timings remain provisional under the repository's accuracy-first rules.

Fresh T4 environment: 41 existing tests passed in 35.75 seconds; after installing
file-backed cache support, all 43 tests passed in 25.66 seconds, including exact
FP32 storage/reload equality and reference sorting across the 64-document boundary.
The five warnings are expected small-grid GPU occupancy warnings.

The next job prepares the full 7,405-query / 50,000-document cache in file-backed
FP32 storage without changing encoder batches or scoring arithmetic. This needs
about 22.6 GB temporary disk space and avoids allocating an 11.3 GB anonymous
RAM tensor on a 12.67 GB Colab host. The literal FP64 oracle is chunked over
documents to avoid expanding the entire corpus to FP64 in memory.

## Runtime recovery status (December 15, about 5:35 PM ET)

The Colab browser had a save conflict ("file was updated remotely or in another
tab") and was stuck reconnecting. It ultimately connected to an empty new
runtime with only `sample_data`, about 0.12 GB disk use, and no earlier active
session listed. The old raw ZIP and embedding cache are no longer available
from that runtime. No report50k result was recovered; neither completion nor
a correctness pass can be claimed. Restart that study before using its timings.

The current notebook including full visible trained tiny/small metrics, paired
timing samples and test outputs was successfully saved as a new Drive copy:
[Energy Distance - Saved Results Backup - Dec 15](https://colab.research.google.com/drive/1PDppdpsAL23jeYkXvJ8VJ0WwNv_lOKNW).
The copy showed **All changes saved**. It preserves notebook outputs, not the
runtime filesystem or the raw ZIP. The committed small-sample summaries and
local downloaded trained weights also remain intact.

For the next long run, use an actively executing notebook cell instead of
leaving only detached subprocesses, and preserve each finished phase outside
temporary runtime storage immediately. The cause of runtime replacement was
not established; the notebook save conflict alone does not establish it.
