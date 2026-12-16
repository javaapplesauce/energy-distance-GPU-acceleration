# Full team presentation draft

Saved editable deck: `page_1f2d3e851838819182f3242cce7a2e87`.
Artifact reference: `artifact_external_bdc90818-e3be-4956-8ce5-be6a2e8e83e9`.
The 17-slide deck imports the supplied HPML final-project template and preserves its typography, footer and cover workflow diagram. All slides were rendered and visually reviewed.

Coverage: motivation and ED formula, training/data setup, baseline timing and bottleneck, GPU optimizations, fused extension, trained retrieval quality, correctness, unfinished large-scale timing, synthetic stage visualization, lessons, next steps, teamwork, project links and backup settings.

Updated December 16: slides 10/11 now show completed tiny/small checks, preliminary small timing and report50k quality, including equal per-query NDCG@10 for all 7,405 queries. Slides 14/16 explicitly describe unfinished report50k CPU/GPU/FP64 validation and repeated timing. Synthetic timing remains separate. No report50k speedup is claimed.

Remaining team inputs:
- Team ID, remaining names/UNIs and confirmed contribution statements (slides 1/15/16).
- Verify repository/dashboard public access before final submission.
- Review the team report and slide narrative before submission.

The large-scale validation is INCOMPLETE at this submission cutoff. It is no longer a placeholder awaiting an assumed successful run. The dependent repeated report50k benchmark did not complete.

Evidence comes from results/SUMMARY.md, benchmark/evaluation JSONs, trained_t4_20261215/tiny_small_summary.json and exploratory fused results. Existing workstation findings and the T4 extension are explicitly separated.

Recovery notebook on the Columbia account:
https://colab.research.google.com/drive/1H_LRjFpoVvmyqNrjNpv2toBqZzfnN9ZQ?authuser=1

Recovery restored saved results and checked model/source hashes. The one-hour validation timeout and earlier chat-window cutoff were removed. The restarted study's last Drive heartbeat records 8,167 seconds in CPU/FP64 validation at 05:40 Eastern on December 16. At the subsequent check, Colab was disconnected and refused GPU access because of usage limits. No completed numerical validation or repeated report50k benchmark was available. Completed quality files are restored into the repository and were compared directly: all 15 aggregate metrics and all 7,405 per-query NDCG@10 values match between PyTorch and fused backends. Equal NDCG does not establish equal scores or rankings.

The personal Drive checkpoint archive was downloaded through Drive's normal Download action and verified locally:
`cpu_fp64_equivalence-started-f498a4ae64634d5487270ebb3a35da7c.zip`
SHA-256: `666769146cacefb0f9637c32a23ab7800350c6de680747eb223c972d1a04b25c`.
Recovery source package SHA-256: `d27b3023a28fbe4403d04171ed8a6c238a2175b40dca391b30c3976272663266`.

The original personal backups remain intact. New school Drive backups are verified under `MyDrive/HPML_Energy_Distance/report50k_20261215_restart`: https://drive.google.com/drive/folders/10tZR-dobnQvAljELWdeurqe4nUD0ks2u

The updated extension report is `docs/drafts/fused_extension_report.md`, with an Overleaf-ready section in `fused_extension_section.tex`. Both distinguish completed quality from incomplete validation/timing and contain no experimental result placeholders. The full team deck still needs the team information listed above.
