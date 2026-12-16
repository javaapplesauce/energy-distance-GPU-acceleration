"""Paired retrieval on identical cached embeddings with alternating AB/BA run order.

Timings remain provisional until the model's tiny/small/report50k equivalence
checks pass. Encoding and metric calculation are excluded from retrieval timing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from edgpu.data import load_subset, SUBSET_IDS
from edgpu.encode import embed_subset
from edgpu.retrieve import retrieve
from edgpu.timing import env_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',default='distilbert-base-uncased')
    parser.add_argument('--subset',nargs='+',choices=['tiny','small','report50k'],default=['tiny','small'])
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--reps',type=int,default=6)
    parser.add_argument('--batch-queries',type=int,default=128)
    parser.add_argument('--budget-gb',type=float,default=4.)
    parser.add_argument('--mmap-doc-clouds',action='store_true')
    parser.add_argument('--checkpoint-root',type=Path,help='persistent progress JSON, written outside timed intervals')
    args = parser.parse_args()
    if args.warmup < 0 or args.reps < 2 or args.reps % 2:
        parser.error('use nonnegative warmups and an even number of repetitions >= 2')
    if args.batch_queries < 1 or args.budget_gb <= 0:
        parser.error('batch size and memory budget must be positive')
    if not torch.cuda.is_available() or torch.device(args.device).type != 'cuda':
        parser.error('a CUDA GPU is required')
    torch.cuda.set_device(args.device)
    if args.out.exists():
        parser.error('output already exists')
    from benchmark_fused import source_info, backend_versions
    result=dict(label='Provisional paired retrieval; validate tiny/small/report50k equivalence before final claims',
                **source_info(),env=env_info(),model=args.model,max_seq_len=128,dtype='float32',
                device=args.device,kernel_backend_versions=backend_versions(),
                tf32_allowed=torch.backends.cuda.matmul.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision(),self_term_dtype='float64',
                threads=128,encoding_included=False,
                mmap_doc_clouds=args.mmap_doc_clouds,
                batch_queries=args.batch_queries,budget_gb=args.budget_gb,
                warmups_per_backend=args.warmup,reps_per_backend=args.reps,
                order=f'AB,BA repeated {args.reps//2} times',subsets=[])
    from fused_persistence import atomic_json
    result['status'] = 'running'
    def checkpoint():
        atomic_json(args.out, result)
        if args.checkpoint_root is not None:
            atomic_json(args.checkpoint_root / 'balanced_progress.json', result)
    checkpoint()
    for name in args.subset:
        subset=load_subset(name)
        emb=embed_subset(subset,args.model,args.device,128,doc_clouds=True,
                          mmap_doc_clouds=args.mmap_doc_clouds)
        def run(backend):
            return retrieve('ed-cloud',emb.queries,emb.doc_clouds,k=min(1000,len(emb.doc_clouds)),
                            device=args.device,batch_queries=args.batch_queries,budget_gb=args.budget_gb,cloud_backend=backend)
        for _ in range(args.warmup):
            for backend in ('torch','numba'):
                run(backend)
        times={b:[] for b in ('torch','numba')}
        peaks={b:[] for b in times}
        outputs, pairs = {}, []
        for rep in range(args.reps):
            order=('torch','numba') if rep%2==0 else ('numba','torch')
            for backend in order:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                outputs[backend]=run(backend)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                times[backend].append(elapsed)
                peaks[backend].append(torch.cuda.max_memory_allocated())
                pairs.append(dict(round=rep,backend=backend,seconds=elapsed))
                result['active_subset'] = dict(name=name,raw_s=times,peak_allocated_bytes=peaks,paired_order=pairs)
                checkpoint()  # clock has stopped and GPU has synchronized
        agreement=int((outputs['torch'][1][:,:10]==outputs['numba'][1][:,:10]).all(1).sum())
        row=dict(name=name,n_queries=len(emb.queries),n_docs=len(emb.doc_clouds),
                 k=min(1000,len(emb.doc_clouds)),
                 id_file_sha256=hashlib.sha256((SUBSET_IDS/f'{name}.ids.json').read_bytes()).hexdigest(),
                 raw_s=times,peak_allocated_bytes=peaks,
                 median_s={b:statistics.median(t) for b,t in times.items()},
                 paired_order=pairs,top10_identical_queries=agreement)
        # Exact identity is informative; FP32 near-ties need the separate FP64
        # equivalence check rather than being silently discarded or called errors.
        result['subsets'].append(row)
        result.pop('active_subset',None)
        checkpoint()
    result['status'] = 'complete'
    checkpoint()
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
