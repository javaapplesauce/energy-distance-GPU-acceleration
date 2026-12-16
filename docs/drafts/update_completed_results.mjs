const git='https://github.com/javaapplesauce/energy-distance-GPU-acceleration';
const qualitySource='results/fused/report50k_durable_20261215/quality/{torch,numba}/report50k/edcloud-lr2e-05-s100/';
function set(p,id,text){p.resolve(id).text=text;}
function cells(t,rows){for(let r=0;r<rows.length;r++)for(let c=0;c<rows[r].length;c++)t.getCell(r,c).text=rows[r][c];}
function note(s,text){s.speakerNotes.text=text+'\nRepository: '+git+'\nThe on-slide limitations are part of the result. No large-scale fused speedup is established.';}
export async function updateTeam({presentation:p}){
 set(p,'sh/cbu58j2h','All 50 top-10 lists match the FP64 reference on each fixed sample');
 cells(p.resolve('tb/g7uh4zqp'),[
  ['Tiny: 50 queries × 100 documents','CPU, fused GPU and FP64: 50/50 top-10 lists match. NDCG@10 = 0.98674.'],
  ['Small: 50 queries × 1,000 documents','CPU, fused GPU and FP64: 50/50 top-10 lists match. NDCG@10 = 0.96547.'],
  ['Preliminary small timing','PyTorch 752.11 ms / fused 712.84 ms. Median ratio 1.055×, about 5.22% lower latency. Tiny timing distributions overlap.'],
  ['Scope and numerical checks','Max fused score error: 4.00e−6 / 4.47e−6. Same GPU-encoded vectors. Full report50k numerical validation is incomplete.']]);
 set(p,'sh/a54b6pk7','T4, driver 580.82.07, torch 2.10+cu128 / CUDA 12.8; FP32 / FP64 self terms; 128 tokens; batch 128; 4 GB chunks; k=100/1000\n3 warmups + 6 runs/backend, AB/BA; encoding/metrics excluded. Source: trained tiny/small summary. Timing remains preliminary.');
 note(p.slides.getItem(9),'Source: results/fused/trained_t4_20261215/tiny_small_summary.json. Full report50k numerical gate did not complete. Small timing is a workload-specific observation, not a qualified large-scale speedup.');
 set(p,'sh/xcryxg7y','50,000-document quality matches the baseline');
 set(p,'sh/wbih4b6d','Completed: 7,405 queries, one quality pass per backend, shared embeddings and checkpoint');
 cells(p.resolve('tb/3id4nep0'),[
  ['Completed retrieval quality','NDCG@10: 0.82076 / 0.82076. Recall@100: 0.95165 / 0.95165, PyTorch / fused.'],
  ['Per-query NDCG@10','Identical for all 7,405 queries. Equal quality metrics do not prove identical score tables or rankings.'],
  ['Numerical correctness gate','INCOMPLETE. No final FP64 score-error, exact-ranking or numerical-tie analysis is available at this scale.'],
  ['Repeated latency benchmark','NOT COMPLETED. The runner blocks timing until validation passes. No qualified report50k speedup or throughput claim.']]);
 set(p,'sh/t8zu5cru','Colab disconnected during validation and now refuses GPU access due to usage limits. The last saved heartbeat recorded 2 h 16 min. Completed quality results remain backed up.');
 p.resolve('sh/t8zu5cru').text.style={typeface:'IBM Plex Sans',fontSize:'16pt',color:'#161616',insets:0,wrap:'square'};
 set(p,'sh/65obax83','Quality setup: T4, driver 580.82.07, torch 2.10+cu128 / CUDA 12.8; FP32 / FP64 self; 128 tokens; batch 128; 4 GB; k=1000\nOne quality pass/backend, without repeated warmup/timing protocol. Source: recovered report50k quality JSONs. Single-pass timings excluded from speed claims.');
 set(p,'sh/r6xc329o','Incomplete validation establishes neither a numerical pass nor a numerical failure.');
 note(p.slides.getItem(10),'Source: '+qualitySource+'ed-cloud_cuda.json and ed-cloud_per_query_ndcg10.json. All 15 aggregate metrics and every per-query NDCG@10 entry match. No ranking-equivalence claim follows from NDCG equality. School Drive live_status.json last updated 2026-12-16T10:40:59.400Z, elapsed 8167 s. Latest checkpoint remains cpu_fp64_equivalence-started. Colab subsequently refused GPU reconnection due to usage limits.');
 set(p,'sh/xc7eds76','Limitations and remaining work');
 set(p,'sh/d4nutcvy','Report completed evidence and distinguish it from unfinished large-scale experiments');
 cells(p.resolve('tb/ja9orut4'),[
  ['What we can conclude','Tiny/small reference rankings match. Report50k retrieval metrics match. Small and synthetic timing gains remain preliminary.'],
  ['What we could not finish','Report50k CPU/GPU/FP64 validation and balanced repeated timing. GPU usage limits prevent reconnection after interruption.'],
  ['Next validation run','Checkpoint reference queries or sub-stages, resume on an available GPU, then run 3 warmups + 6 measurements per backend.'],
  ['Further research','Fuse tiled GEMM with reduction and test candidate reranking. The current implementation retains the dot-product matrix.']]);
 note(p.slides.getItem(13),'Sources: saved tiny/small summary, recovered report50k quality JSONs, school Drive status/receipt and observed Colab usage-limit message. No completed report50k gate or balanced benchmark is available.');
 set(p,'sh/va1cvmlw','The fused extension preserves measured quality, with large-scale validation incomplete');
 const t=p.resolve('tb/f6tgnux8');t.getCell(2,0).text='Extension outcome';t.getCell(2,1).text='Report50k quality matches. Numerical validation and repeated timing are incomplete. Small and synthetic speed results are preliminary.';
 note(p.slides.getItem(15),'Project links are retained. Team information and public repository/dashboard access still require final review. Extension conclusions use completed evidence only.');
 p.slides.getItem(11).shapes.items.find(q=>q.name==='TextBox 1').text='Fusion gains shrink when GEMM is included';
 const settings=p.resolve('tb/618jmh4v');settings.getCell(2,0).text='Fused tiny/small timing';settings.getCell(3,1).text='Report50k quality: one evaluation/backend on 7,405 queries × 50,000 docs, without repeated timing. Tiny/small timing: 3 warmups + 6 runs/backend. Full report50k gate and repeated timing are incomplete.';
 return {updatedSlides:[10,11,14,16,17]};
}
export async function updateExtension({presentation:p}){
 set(p,'sh/4bix8fm1','Soaiba Nuzhat\nCompleted results and unfinished large-scale validation, December 16, 2026');
 p.resolve('sh/4bix8fm1').text.style={typeface:'IBM Plex Sans',fontSize:'20pt',color:'#161616',insets:0,wrap:'square'};
 const setup=p.resolve('tb/wja503qt');setup.getCell(6,1).text='Tiny/small: 3 warmups and 6 measured runs/backend, AB/BA. Report50k repeated timing: not completed.';
 setup.getCell(8,1).text='Tiny/small: all queries vs FP64, passed. Report50k: 20 reference queries plus all-query CPU/GPU checks, incomplete.';
 set(p,'sh/sfyhcja1','Report50k quality is complete. Full numerical validation and its dependent repeated timing are incomplete.');
 set(p,'sh/pkr2lcvq','All 50 top-10 rankings match the FP64 reference on each fixed sample');
 set(p,'sh/ob21krap','PyTorch / fused, scoring + top-k\nMedian ratio: 1.055×\n5.22% lower observed latency\nTiny timings overlap');
 set(p,'sh/0nihgrud','Preliminary workload-specific timing. The required report50k numerical gate did not finish.');
 note(p.slides.getItem(3),'Source: results/fused/trained_t4_20261215/tiny_small_summary.json. All-query tiny/small equivalence passed. Timing uses three warmups and six repetitions per backend. Small median latency reduction = 1 − 0.712837485/0.752112074 = 5.2219%.');
 set(p,'sh/jips321o','Report50k quality matches, validation is incomplete');
 set(p,'sh/yhgbux03','Completed quality evaluation: 7,405 queries against 50,000 documents');
 cells(p.resolve('tb/9ov2583m'),[
  ['Measure','PyTorch GPU','Fused GPU'],
  ['NDCG@10','0.82076','0.82076'],
  ['Recall@100','0.95165','0.95165'],
  ['Per-query NDCG@10','Reference quality values','7,405 / 7,405 identical'],
  ['CPU/GPU/FP64 gate','Incomplete','Incomplete'],
  ['Repeated latency / throughput','Not completed','Not completed'],
  ['Qualified report50k speedup','Not established','Not established']]);
 set(p,'sh/vahgzado','Colab disconnected during validation. GPU reconnection now fails due to usage limits.\nLast saved heartbeat: 2 h 16 min in validation. Completed quality results remain backed up.');
 p.resolve('sh/vahgzado').text.style={typeface:'IBM Plex Sans',fontSize:'15pt',color:'#161616',insets:0,wrap:'square'};
 set(p,'sh/4faxcful','Quality: T4, driver 580.82.07, torch 2.10+cu128 / CUDA 12.8; same model, FP32/FP64; 128 tokens; batch 128; 4 GB; k=1000\nOne quality pass/backend. No repeated warmup/timing protocol. Single-pass timing excluded from speedup claims.');
 set(p,'sh/5gjy5kv6','Equal quality metrics do not establish equal scores or identical top-10 rankings.');
 set(p,'sh/gbqx8vu9','Source: recovered report50k GPU quality files, per-query NDCG files and verified school Drive status');
 note(p.slides.getItem(4),'Source: '+qualitySource+'ed-cloud_cuda.json and ed-cloud_per_query_ndcg10.json. All 15 aggregate metrics match and all 7,405 per-query NDCG values are identical. Source archive SHA-256 666769146cacefb0f9637c32a23ab7800350c6de680747eb223c972d1a04b25c. Validation remains incomplete. Last heartbeat 2026-12-16T10:40:59.400Z, 8167 seconds. No balanced benchmark was completed.');
 set(p,'sh/j6d0vu1g','The dot-product matrix stays allocated\n\nOne checkpoint and T4 GPU limit generality\n\nUnfinished: full report50k numerical validation and repeated timing\n\nNext: checkpoint validation sub-stages, finish the gate, then benchmark');
 set(p,'sh/k7m1ozi1','Completed: fused implementation, tiny/small reference checks and report50k quality. Large-scale speedup remains unestablished.');
 p.resolve('sh/k7m1ozi1').text.style={typeface:'IBM Plex Sans',fontSize:'16pt',color:'#161616',insets:0,wrap:'square'};
 set(p,'sh/ah4ji50z','Source: project implementation, completed evidence and documented Colab GPU access limitation');
 note(p.slides.getItem(5),'The contribution builds on the team’s existing document-cloud model and retrieval code. AI assistance supported implementation and evaluation. The unfinished experiments do not establish a pass or numerical failure. Reference-query checkpointing is future work, not a completed feature.');
 return {updatedSlides:[1,3,4,5,6]};
}
