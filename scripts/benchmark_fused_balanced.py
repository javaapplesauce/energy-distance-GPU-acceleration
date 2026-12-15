"""Exploratory public base-model retrieval with alternating AB/BA run order."""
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
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output already exists')
    result=dict(label='Exploratory public base-model retrieval; trained/report50k gates pending',
                env=env_info(),model='distilbert-base-uncased',max_seq_len=128,dtype='float32',
                batch_queries=128,budget_gb=4.0,warmups_per_backend=3,reps_per_backend=6,
                order='AB,BA repeated 3 times',subsets=[])
    for name in ('tiny','small'):
        subset=load_subset(name)
        emb=embed_subset(subset,'distilbert-base-uncased','cuda:0',128,doc_clouds=True)
        def run(backend):
            return retrieve('ed-cloud',emb.queries,emb.doc_clouds,k=min(1000,len(emb.doc_clouds)),
                            device='cuda:0',batch_queries=128,budget_gb=4.,cloud_backend=backend)
        for _ in range(3):
            for backend in ('torch','numba'):
                run(backend)
        times={b:[] for b in ('torch','numba')}
        peaks={b:[] for b in times}
        outputs, pairs = {}, []
        for rep in range(6):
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
        agreement=int((outputs['torch'][1][:,:10]==outputs['numba'][1][:,:10]).all(1).sum())
        row=dict(name=name,n_queries=len(emb.queries),n_docs=len(emb.doc_clouds),
                 k=min(1000,len(emb.doc_clouds)),
                 id_file_sha256=hashlib.sha256((SUBSET_IDS/f'{name}.ids.json').read_bytes()).hexdigest(),
                 raw_s=times,peak_allocated_bytes=peaks,
                 median_s={b:statistics.median(t) for b,t in times.items()},
                 paired_order=pairs,top10_identical_queries=agreement)
        assert agreement==len(emb.queries)
        result['subsets'].append(row)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
