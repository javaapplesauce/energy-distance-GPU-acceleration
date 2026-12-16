"""Investigate synthetic long-cloud top-10 swaps against direct CPU FP64 scores."""
import argparse
import json
from pathlib import Path
import torch
from edgpu.encode import QueryCloud
from edgpu.energy import reference_scores
from edgpu.retrieve import retrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output already exists')
    generator = torch.Generator(device='cuda:0').manual_seed(42)
    x = torch.randn(16,128,768,generator=generator,device='cuda:0')
    y = torch.randn(128,128,768,generator=generator,device='cuda:0')
    qlen = torch.randint(64,129,(16,),generator=generator,device='cuda:0')
    dlen = torch.randint(64,129,(128,),generator=generator,device='cuda:0')
    xm = torch.arange(128,device='cuda:0')[None,:] < qlen[:,None]
    ym = torch.arange(128,device='cuda:0')[None,:] < dlen[:,None]
    queries = QueryCloud(x[xm].cpu(), qlen.cpu())
    docs = QueryCloud(y[ym].cpu(), dlen.cpu())
    rankings, dense = {}, {}
    for backend in ('torch','numba'):
        scores, idx = retrieve('ed-cloud',queries,docs,k=128,device='cuda:0',batch_queries=8,
                               budget_gb=.064,cloud_backend=backend)
        rankings[backend] = idx[:,:10]
        dense[backend] = torch.empty_like(scores).scatter_(1,idx,scores).double()
    changed = (rankings['torch'] != rankings['numba']).any(1).nonzero().flatten().tolist()
    qc, dc = queries.clouds(), docs.clouds()
    checks = []
    for q in changed:
        selected = sorted(set(rankings['torch'][q].tolist()+rankings['numba'][q].tolist()))
        ref = reference_scores([qc[q]],[dc[d] for d in selected])[0]
        errors = {b:float((dense[b][q,selected]-ref).abs().max()) for b in dense}
        values = dict(zip(selected,ref.tolist()))
        gap = max(abs(values[a]-values[b]) for a,b in zip(rankings['torch'][q].tolist(),rankings['numba'][q].tolist()))
        tolerance = 2 * sum(errors.values())
        checks.append({'query':q,'torch_top10':rankings['torch'][q].tolist(),
                       'numba_top10':rankings['numba'][q].tolist(), 'reference_candidate_docs':selected,
                       'reference_scores':ref.tolist(), 'max_abs_score_errors':errors,
                       'largest_swapped_reference_gap':gap, 'tie_tolerance':tolerance,
                       'explained_by_roundoff':gap <= tolerance})
    result = {'seed':42,'case':'long','dtype':'float32','reference':'direct CPU float64',
              'identical_queries':16-len(changed),'queries':16,'checks':checks,
              'real_mismatches':sum(not c['explained_by_roundoff'] for c in checks)}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    if result['real_mismatches']:
        raise SystemExit(1)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
