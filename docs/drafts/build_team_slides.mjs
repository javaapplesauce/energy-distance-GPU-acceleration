import {updateTeam} from './update_completed_results.mjs';
const repo='https://github.com/javaapplesauce/energy-distance-GPU-acceleration';
const dashboard='https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu';
const setup='Workstation: i9-10920X, CPU 12 threads; RTX 2080 Ti / TITAN V; torch 2.10.0+cu128, CUDA 12.8, driver 535.230.02';
const t4='Colab T4; driver 580.82.07; torch 2.10.0+cu128, CUDA 12.8; FP32 scoring / FP64 self terms; TF32 off';
const specs=[null,
['The project follows two performance questions','Can GPUs make energy distance practical, and can richer document representations improve retrieval?',[
 ['Reproduce and measure','Match the prior HotpotQA setup and compare ED with cosine at matched loss scales and seeds.'],
 ['Identify and optimize','Vectorize distances, keep top-k on GPU, and sort by length to reduce padding.'],
 ['Extend and validate','Keep document tokens as clouds, then fuse post-GEMM distance conversion and masked means.'],
 ['Explain the result','Separate quality gains, scoring speed, total pipeline time and unresolved validation.']]],
['Energy distance compares collections of vectors','A query can contain several aspects that a single pooled vector compresses',[
 ['Pooled-document ED','Keep query token vectors, compare them with one mean document vector.'],
 ['Document-cloud ED','Keep both query and document tokens. Average cross-cloud distances and subtract within-cloud terms.'],
 ['Retrieval score','S(Q,D) = B(Q) + C(D) − 2A(Q,D). Higher is better. C(D) affects ranking for document clouds.'],
 ['Research scope','Measure retrieval ranking with NDCG@10 and test scoring speed without changing the score.']]],
['Model, data and hardware','Use fixed data IDs and train each model with the score used at inference',[
 ['Model and training','DistilBERT-base-uncased, 768 features; batch 16, 10 epochs, AdamW 2e−5; seeds 42 and 43.'],
 ['Data and evaluation','HotpotQA report50k: 7,405 queries × 50,000 documents. Full corpus: 5,233,329 documents.'],
 ['Quality controls','Match loss scale and token limit. Primary comparison: scale 100 and 128 tokens. Score in FP32; self terms FP64.'],
 ['Measurement tools','PyTorch Profiler, synchronized wall timers, CUDA events, pytrec_eval and W&B. Extension uses a Colab T4.']]],
['Encoding dominates pooled-document ED latency','Speed up the scorer, then evaluate its effect on the complete pipeline',null,'runtime'],
['Document clouds improve quality at a compute cost','Keeping every document token creates a much larger pairwise-distance workload',[
 ['Representation cost','The report50k corpus contains 3,673,948 document tokens, about 11.3 GB of FP32 vectors.'],
 ['Observed scoring cost','RTX 2080 Ti: document-cloud scoring 133.07 s; pooled scoring 1.79 s with the same cloud-model weights.'],
 ['Interpretation','This is a representation-cost ablation. The pooled score is not the cloud model’s trained objective.'],
 ['Optimization target','Distance conversion and masked averaging revisit a large token-pair matrix after GEMM.']]],
['The GPU pipeline removes avoidable host work','Retain the energy-distance formula and reduce padding and CPU coordination',[
 ['Vectorized distance computation','Form dot products with FP32 GEMM and compute distances using vector norms.'],
 ['GPU top-k','Merge document-chunk results on the device instead of maintaining a CPU heap.'],
 ['Length ordering','Batch similar token lengths to reduce padding work. Preserve the fixed query/document IDs.'],
 ['Numerical validation','Use FP64 references and rescore changed ranking boundaries before accepting speed claims.']]],
['The extension fuses distance conversion and averaging','FlashAttention motivates reducing memory traffic between GPU operations',[
 ['Baseline path','FP32 GEMM, then distance conversion, then two masked means.'],
 ['Fused path','Keep the GEMM and dot buffer. One Numba CUDA launch transforms valid entries and reduces each cloud pair.'],
 ['Kernel design','128 threads per query-document pair; masked FP32 accumulation and shared-memory reduction on PyTorch’s stream.'],
 ['Preserved behavior','FP64 self terms, chunking and GPU top-k remain. Inference only; the dot matrix stays allocated.']]],
['Document-cloud ED improves report50k ranking quality','Both seeds favor cloud documents when each model uses its trained score',null,'quality'],
['The fused scorer preserves trained small-data rankings','Full report50k fused correctness remains pending',[
 ['Tiny: 50 queries × 100 documents','All 50 top-10 lists match CPU, fused GPU and FP64. NDCG@10 = 0.98674.'],
 ['Small: 50 queries × 1,000 documents','All 50 top-10 lists match CPU, fused GPU and FP64. NDCG@10 = 0.96547.'],
 ['Independent checks','49 recovery tests passed, including masks, streams, cache/reload and diagnostic memory bounds.'],
 ['Full correctness gate','20 fixed FP64 reference queries against all 50,000 documents, plus CPU/GPU top-10 checks on all queries. [PENDING]']]],
['Final fused report50k comparison is pending','Use identical cached embeddings and the same T4 for both backends',null,'pending'],
['Stage improvements shrink at retrieval scope','Exploratory synthetic results show why the timed scope matters',null,'fusion'],
['What we learned','Quality, representation and hardware choices answer different questions',[
 ['Match the training recipe','The earlier long-query ED advantage depends on the cosine model’s loss scale. Matched scale-100 results are close.'],
 ['Measure the whole pipeline','Faster scoring has limited effect when encoding dominates. Document clouds shift more work into scoring.'],
 ['Keep the precision contract','FP32 summation changes can swap near-tied documents. Use FP64 evidence to interpret those boundaries.'],
 ['Query routing and transfer','SVD singular values did not reliably predict the winning scorer. Out-of-domain tests generally favored cosine.']]],
['Next steps','Finish validation before drawing a final fused-speed conclusion',[
 ['Within the current window','Restore school-account Drive access, rerun the unfinished gate, then complete paired timing.'],
 ['For the meeting','Replace result placeholders only from completed runs. Show incomplete validation explicitly if the deadline arrives.'],
 ['For final submission','Update report, README and public dashboard. Check sharing and reproduce the headline result.'],
 ['Further research','Fuse tiled GEMM with reduction and investigate candidate reranking for document clouds on the full corpus.']]],
['Who did what','Confirm individual responsibilities before final submission',[
 ['Soaiba Nuzhat, sn3093','Fused scorer, controlled evaluation, bounded-memory recovery and persistent backups, with AI coding assistance.'],
 ['Elton Cao, [UNI]','Document-cloud variant and trained checkpoint. [CONFIRM exact contribution statement]'],
 ['Sindhu Chalasani, [UNI]','[CONFIRM individual technical contribution and ownership]'],
 ['[Member 4], [UNI]','[CONFIRM name and technical contribution; add a fifth member if applicable]']]],
['Questions and project links','GPU acceleration is established for pooled ED; full fused-cloud validation remains pending',[
 ['Code and reproduction',repo],['Experiment dashboard',dashboard],['Meeting draft status','Final fused report50k correctness, paired timing and dashboard publication checks remain pending.'],['Team information','[PENDING: Team ID, remaining UNIs and confirmed contribution statements]']]],
['Backup: measurement settings','Every headline must identify the representation, hardware and timing scope',[
 ['Pooled-document benchmark',setup+'; 7,405 × 50,000; token limit 128; FP32; batch 128; k=1000; 1 warmup + 5 runs (prior loop 3).'],
 ['Cloud representation benchmark','Same workstation; cloud checkpoint seed 42; token limit 128; FP32/FP64; batch 128; k=1000; 1 warmup + 3 runs; encoding excluded.'],
 ['Fused trained comparison',t4+'; token limit 128; batch 128; 4 GB chunks; k=100/1000; 3 warmups + 6 runs/backend in AB/BA order.'],
 ['Quality versus speed','Quality evaluation is a deterministic full-query pass per checkpoint. It is not a repeated latency measurement. All fused timing remains provisional until the full gate passes.']]]
];
function text(s,name,value,x,y,w,h,size=18,color='#161616'){const q=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});q.text=value;q.text.style={typeface:'IBM Plex Sans',fontSize:size+'pt',color,insets:0,autoFit:'none',wrap:'square'};return q;}
function table(s,rows,top=190,height=400,size=17,widths=[330,820]){const a=s.tables.add({rows:rows.length,columns:2,left:66,top,width:1150,height,columnWidths:widths,values:rows});a.borders.assign({style:'solid',fill:'#E0E0E0',width:1});for(let r=0;r<rows.length;r++)for(let c=0;c<2;c++){let q=a.getCell(r,c);q.fill=c===0?'#F4F4F4':'#FFFFFF';q.text.style={typeface:'IBM Plex Sans',fontSize:size+'pt',color:'#161616'};}return a;}
function chart(s,categories,series,opts={}){return s.charts.add('bar',{position:{left:66,top:190,width:770,height:360},categories,series,hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'IBM Plex Sans',fontSize:'12pt'}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:opts.format||'0.00',textStyle:{typeface:'IBM Plex Sans',fontSize:'13pt'}},xAxis:{textStyle:{typeface:'IBM Plex Sans',fontSize:'13pt'}},yAxis:{title:opts.unit||'Latency (s)',min:0,...(opts.max?{max:opts.max}:{}),textStyle:{typeface:'IBM Plex Sans',fontSize:'12pt'},majorGridlines:{style:'solid',fill:'#E0E0E0',width:1}}});}
export async function build({presentation,input}){
 for(let i=input.start;i<input.end;i++){
  const s=presentation.slides.getItem(i); s.background.fill='#FFFFFF';
  if(i===0){const vals={'TextBox 1':'HPML Final Project, Fall 2026','TextBox 2':'GPU-Accelerated\nEnergy Distance','TextBox 3':'Retrieval quality, GPU scoring and FlashAttention-inspired kernel fusion','TextBox 4':'Team [ID]\nElton Cao [UNI], Sindhu Chalasani [UNI]\nSoaiba Nuzhat (sn3093), [Member 4 / UNI]\n[CONFIRM team roles and any fifth member]','TextBox 5':'GitHub  '+repo+'\nDashboard  '+dashboard};for(const q of s.shapes.items){if(vals[q.name])q.text=vals[q.name];if(q.name==='TextBox 2'){q.position={left:66,top:118,width:710,height:116};q.text.style={typeface:'IBM Plex Sans',fontSize:'36pt',color:'#161616',insets:0};}if(q.name==='TextBox 3')q.position={left:66,top:265,width:680,height:85};if(q.name==='TextBox 4'){q.position={left:66,top:378,width:700,height:135};q.text.style={typeface:'IBM Plex Sans',fontSize:'15pt',color:'#161616',insets:0};}if(q.name==='TextBox 5'){q.position={left:66,top:558,width:1120,height:70};q.text.style={typeface:'IBM Plex Sans',fontSize:'12pt',color:'#0F62FE',insets:0};}}continue;}
  const spec=specs[i];
  for(const q of [...s.shapes.items]){if(q.name==='TextBox 1'){q.text=spec[0];q.position={left:66,top:40,width:1150,height:58};q.text.style={typeface:'IBM Plex Sans',fontSize:'28pt',color:'#161616',insets:0};}else if(q.name==='TextBox 2'&&q.position.top<160){q.text=spec[1];q.position={left:66,top:106,width:1150,height:60};q.text.style={typeface:'IBM Plex Sans',fontSize:'18pt',color:'#525252',insets:0};}else if(q.position.top<650){presentation.delete(q.toSnapshot().aid);}else if(String(q.text).includes('Team [ID]'))q.text='Team [ID]   HPML Final Project   Fall 2026';}
  for(const q of [...s.tables.items])presentation.delete(q.toSnapshot().aid);
  // Some template slides have no subtitle. Supply one only when needed.
  if(!s.shapes.items.some(q=>q.name==='TextBox 2'&&q.position.top<160))text(s,'Subtitle',spec[1],66,106,1150,60,18,'#525252');
  if(spec[2])table(s,spec[2],190,400,i===16?14:17);
  const kind=spec[3];
  if(kind==='runtime'){chart(s,['CPU ED','RTX 2080 Ti ED','Prior GPU loop'],[{name:'Scoring + top-k',values:[15.5185864,1.766133,17.6875164],fill:'#0F62FE'}]);text(s,'Finding','8.79× GPU/CPU\n10.01× versus prior loop\n\nEncoding on RTX 2080 Ti: 49.44 s\nScoring: 1.77 s',874,230,342,260,20);text(s,'Run settings',setup+'\nED checkpoint s100, 128 tokens, batch 128, k=1000, FP32/FP64 self; 1 warmup, 5 runs (prior 3); encoding/metrics excluded',66,565,1150,42,11);}
  if(kind==='quality'){chart(s,['Seed 42','Seed 43'],[{name:'Pooled ED',values:[0.80460,0.80707],fill:'#A8A8A8'},{name:'Cosine',values:[0.80537,0.80391],fill:'#525252'},{name:'Document-cloud ED',values:[0.82076,0.81889],fill:'#0F62FE'}],{unit:'NDCG@10',max:1,format:'0.000'});text(s,'Finding','Clouds improve NDCG@10\nby about 0.015 over cosine\nin both seeds\n\nThis quality result predates\nthe fused kernel extension',874,225,342,270,20);text(s,'Run settings','7,405 × 50,000; scale 100; token limit 128; batch 128; k=1000; FP32/FP64 self; one quality pass/model\nED/cloud evaluated on TITAN V, cosine on RTX 2080 Ti; torch 2.10.0+cu128, driver 535.230.02. Training hardware is confounded with method.',66,565,1150,45,11);}
  if(kind==='pending'){table(s,[['Correctness gate','[PENDING: pass / fail / incomplete]'],['NDCG@10 and real mismatches','[PENDING: PyTorch / fused / CPU and FP64 analysis]'],['Median scoring + top-k latency','[PENDING: baseline s / fused s; six runs each]'],['Latency ratio and memory','[PENDING: baseline/fused median; peak PyTorch bytes]']],190,330,18);text(s,'Preliminary evidence','Trained small sample: 752.11 / 712.84 ms (1.055× median ratio). Tiny distributions overlap. Both remain provisional.',66,540,1150,60,17);text(s,'Run settings',t4+'\nToken limit 128; batch 128; 4 GB chunks; k=1000; 3 warmups + 6 runs/backend, AB/BA; encoding/metrics excluded',66,604,1150,32,10);}
  if(kind==='fusion'){chart(s,['Distance + means','Complete cross term'],[{name:'PyTorch',values:[6.382864,16.535760],fill:'#A8A8A8'},{name:'Fused',values:[1.686944,12.252400],fill:'#0F62FE'}],{unit:'Latency (ms)'});text(s,'Finding','3.78× in distance + means\n1.35× in full cross term\n\nThe retained GEMM limits\nthe total improvement\nShort inputs can be slower',874,225,342,260,20);text(s,'Run settings',t4+'\nQ=[16,128,768], D=[128,128,768], seed 42, 128 threads; 20 warmups + 100 runs; CUDA events; fresh GEMM/full iteration; compilation excluded',66,565,1150,45,11);}
  let source='Source: project code and results/SUMMARY.md';if(i===4)source='Source: results/benchmark/ed-lr2e-05-s100.json; scoring medians';if(i===5)source='Source: results/benchmark/edcloud-lr2e-05-s100.json; cloud checkpoint, FP32/FP64, batch 128, k=1000, 1 warmup + 3 runs';if(i===7)source='Source: src/edgpu/fused.py; Dao et al., FlashAttention (2022), arxiv.org/abs/2205.14135';if(i===8)source='Source: results/report50k/<model>/<sim>_cuda.json; matched scale 100, 128 tokens, seeds 42/43';if(i===9)source='Source: trained_t4_20261215/tiny_small_summary.json; T4, shared encoding, 128 tokens, FP32/FP64, all 50 queries vs reference';if(i===10)source='[Final extension claims require a completed correctness gate and paired benchmark.]';if(i===11)source='Source: results/fused/exploratory/; synthetic stage timings only, not trained report50k retrieval';if(i===14)source='[Confirm names, UNIs and contribution statements before submission.]';if(i===15)source=repo;
  if(kind!=='pending')text(s,'Evidence footer',source,66,614,1150,32,10,(i===14?'#C00000':'#525252'));else text(s,'Pending bracket',source,66,637,1150,14,10,'#C00000');
  s.speakerNotes.text='Sources: '+source+'\nRepository: '+repo+'\nDraft: all crucial caveats and run settings are visible on the slide. Confirm team details and final results before submission.';
 }
 if(input.end===17) await updateTeam({presentation});
 return {updated:[input.start+1,input.end],slides:presentation.slides.items.length};
}
