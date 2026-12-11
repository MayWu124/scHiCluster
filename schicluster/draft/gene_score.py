import cooler
import numpy as np
import pandas as pd
from scipy.sparse import triu, csr_matrix
from concurrent.futures import ProcessPoolExecutor, as_completed


def _oe_decay(D, max_off):
    """Mean contact at each diagonal offset 1..max_off (distance expected).

    Used for the observed/expected gene score. D is an upper-triangular sparse
    matrix; each diagonal's mean uses its full length (n - offset) so unimputed
    zeros count, matching the standard distance-decay definition.
    """
    n = D.shape[0]
    coo = D.tocoo()
    offset = coo.col - coo.row
    keep = (offset >= 1) & (offset <= max_off)
    sums = np.bincount(offset[keep], weights=coo.data[keep], minlength=max_off + 1)
    counts = np.maximum(n - np.arange(max_off + 1), 1)
    return sums / counts


def _window_score(data, offset, decay, oe_normalize, per_gene_mean, eps=1e-5):
    """Reduce one gene window's contacts to a scalar score.

    oe_normalize divides each contact by the distance-decay expectation at its
    offset (observed/expected, removing distance bias); per_gene_mean divides by
    the number of contacts in the window (removing the gene-length effect).
    """
    if data.size == 0:
        return 0.0
    vals = data / (decay[offset] + eps) if oe_normalize else data
    s = float(vals.sum())
    if per_gene_mean:
        s = s / data.size
    return s


def gene_score_raw(cell_path, chrom_sizes, gene_meta, resolution, chrom1, pos1,
                   chrom2, pos2, per_gene_mean=False):
    data = pd.read_csv(cell_path, sep='\t', index_col=None, header=None, comment='#')
    data = data.loc[(data[chrom1]==data[chrom2]) & data[chrom1].isin(chrom_sizes.index)]
    result = []
    for chrom in chrom_sizes.index:
        n_bins = int(chrom_sizes.loc[chrom, 1] // resolution) + 1
        chrfilter = (data[chrom1]==chrom)
        if chrfilter.sum()==0:
            D = csr_matrix((n_bins, n_bins))
        else:
            D = data.loc[chrfilter].copy()
            D[[pos1, pos2]] = (D[[pos1, pos2]] - 1) // resolution
            D = D.groupby(by=[pos1, pos2])[chrom1].count().reset_index()
            D = csr_matrix((D[chrom1].astype(np.int32), (D[pos1], D[pos2])), (n_bins, n_bins))
        gene = gene_meta.loc[gene_meta[0]==chrom, [1,2]].values
        for xx,yy in gene:
            sub = D[xx:(yy+1), xx:(yy+1)]
            if per_gene_mean:
                sub = sub.tocoo()
                result.append(float(sub.data.sum()) / sub.nnz if sub.nnz else 0.0)
            else:
                result.append(sub.sum())
    return result

TRANSFORMS = ('raw', 'oe', 'logoe')


def _band(D, K):
    """Dense band B[k, i] = D[i, i + k] for k = 0..K (upper triangle, upper-tri sparse D)."""
    n = D.shape[0]
    coo = D.tocoo()
    off = coo.col - coo.row
    keep = (off >= 0) & (off <= K)
    B = np.zeros((K + 1, n), dtype=np.float64)
    B[off[keep], coo.row[keep]] = coo.data[keep]
    return B


def _segment_sums(C, a, b, K):
    """S[k, g] = sum_{i=a_g}^{b_g-k} B[k, i] (pixels with offset k fully inside window [a_g, b_g]).

    C is the per-diagonal prefix sum of B with a leading zero column (shape K+1 x n+1).
    Returns S with shape (K+1, G); offsets larger than the window span contribute 0.
    """
    k = np.arange(K + 1)[:, None]
    hi = b[None, :] - k + 1                      # exclusive end index into C
    valid = hi > a[None, :]
    hi = np.where(valid, hi, a[None, :])
    S = C[k, hi] - C[k, a[None, :]]
    return np.where(valid, S, 0.0)


def gene_window_stats(cell_path, chrom_sizes, gene_meta, offset_ranges=((1, None),),
                      transforms=('raw',), flank=False, eps=1e-5):
    """Per-gene window statistics for one imputed cool, computed from diagonal prefix sums.

    Gene window (bins) = [start_bin - 1, end_bin + 1], all upper-triangle pixel pairs inside it
    (identical to the legacy gene_score_impute window). Flanks are the windows of the same
    width immediately left and right of the gene window (clipped at chromosome ends).

    offset_ranges : (min_offset, max_offset) in bins; max_offset None = whole window.
    transforms    : raw (imputed value), oe (value / mean of its diagonal),
                    logoe (log1p of oe).
    Returns dict of arrays with genes in chrom_sizes order:
      body_<t>[r], body_nnz[r], body_area[r]  (+ flank_<t>[r], flank_area[r] if flank)
      each shape (n_ranges, n_genes).
    """
    cool = cooler.Cooler(cell_path)
    out = {}
    def put(key, r, chunk):
        out.setdefault(key, [[] for _ in offset_ranges])[r].append(chunk)
    for chrom in chrom_sizes.index:
        g = gene_meta.loc[gene_meta[0] == chrom, [1, 2]].values
        if g.shape[0] == 0:
            continue
        D = triu(cool.matrix(balance=False, sparse=True).fetch(chrom), k=1).tocsr()
        n = D.shape[0]
        a = np.clip(g[:, 0] - 1, 0, n - 1).astype(np.int64)
        b = np.clip(g[:, 1] + 1, 0, n - 1).astype(np.int64)
        w = b - a + 1
        K = int(min(max(w.max() - 1, 1), n - 1))
        B = _band(D, K)
        decay = B.sum(1) / np.maximum(n - np.arange(K + 1), 1)
        mats = {}
        for t in transforms:
            if t == 'raw':
                mats[t] = B
            else:
                oe = np.where(B > 0, B / (decay[:, None] + eps), 0.0)
                mats[t] = oe if t == 'oe' else np.log1p(oe)
        mats['nnz'] = (B > 0).astype(np.float64)
        mats['area'] = np.ones_like(B)
        wins = {'body': (a, b)}
        if flank:
            la, lb = np.clip(a - w, 0, n - 1), np.clip(a - 1, 0, n - 1)
            ra, rb = np.clip(b + 1, 0, n - 1), np.clip(b + w, 0, n - 1)
            wins['left'] = (la, np.where(a > 0, lb, la - 1))      # empty if gene at chrom start
            wins['right'] = (ra, np.where(b < n - 1, rb, ra - 1))
        for name, M in mats.items():
            C = np.zeros((K + 1, n + 1)); np.cumsum(M, axis=1, out=C[:, 1:])
            for wname, (wa, wb) in wins.items():
                if wname != 'body' and name == 'nnz':
                    continue
                S = _segment_sums(C, wa, wb, K)          # (K+1, G)
                T = np.cumsum(S, axis=0)                 # cumulative over offset
                for r, (lo, hi) in enumerate(offset_ranges):
                    hi_ = K if hi is None else min(hi, K)
                    v = T[hi_] - (T[lo - 1] if lo >= 1 else 0.0)
                    put((wname, name), r, v)
    res = {}
    for (wname, name), lst in out.items():
        res[(wname, name)] = np.stack([np.concatenate(x) for x in lst])
    if flank:
        for name in list(transforms) + ['area']:
            res[('flank', name)] = res.pop(('left', name)) + res.pop(('right', name))
    return res


def score_from_stats(st, r=0, transform='raw', denom='none', flank_contrast=False, eps=1e-5):
    """Turn gene_window_stats output into one score vector (offset range index r).

    denom: none (sum) | nnz (legacy --per_gene_mean) | area (mean over all window pixels).
    flank_contrast: body mean / flank mean (raw, oe) or body mean - flank mean (logoe),
                    both means over window area.
    """
    body = st[('body', transform)][r]
    if flank_contrast:
        bm = body / np.maximum(st[('body', 'area')][r], 1)
        fa = st[('flank', 'area')][r]
        fm = np.where(fa > 0, st[('flank', transform)][r] / np.maximum(fa, 1), np.nan)
        if transform == 'logoe':
            return np.nan_to_num(bm - fm, nan=0.0)
        return np.nan_to_num(bm / (fm + eps), nan=1.0)
    if denom == 'nnz':
        nz = st[('body', 'nnz')][r]
        return np.where(nz > 0, body / np.maximum(nz, 1), 0.0)
    if denom == 'area':
        return body / np.maximum(st[('body', 'area')][r], 1)
    return body


def gene_score_impute(cell_path, chrom_sizes, gene_meta,
                      oe_normalize=False, per_gene_mean=False, mean_by='nnz', log_oe=False,
                      min_offset=1, max_offset=None, flank_contrast=False):
    transform = 'logoe' if log_oe else ('oe' if oe_normalize else 'raw')
    st = gene_window_stats(cell_path, chrom_sizes, gene_meta,
                           offset_ranges=((min_offset, max_offset),),
                           transforms=(transform,), flank=flank_contrast)
    denom = mean_by if per_gene_mean else 'none'
    return list(score_from_stats(st, 0, transform, denom, flank_contrast))


def gene_info(gene_meta, chrom_sizes, resolution, min_offset=1, max_offset=None):
    """Per-gene window size table (bins and upper-triangle pixel count in the offset range)."""
    rows = []
    for chrom in chrom_sizes.index:
        n = int(chrom_sizes.loc[chrom, 1] // resolution) + 1
        sub = gene_meta[gene_meta[0] == chrom]
        a = np.clip(sub[1].values - 1, 0, n - 1); b = np.clip(sub[2].values + 1, 0, n - 1)
        span = b - a
        hi = span if max_offset is None else np.minimum(span, max_offset)
        lo = min_offset
        npix = [int(sum(max(span[i] + 1 - k, 0) for k in range(lo, int(hi[i]) + 1))) for i in range(len(sub))]
        rows.append(pd.DataFrame({'chrom': chrom, 'start_bin': sub[1].values, 'end_bin': sub[2].values,
                                  'window_bins': span + 1, 'window_pixels': npix}, index=sub.index))
    return pd.concat(rows)

def gene_score(cell_table_path, gene_meta_path, resolution, output_hdf_path, chrom_size_path, 
               slop=0, cpu=10, mode='impute', chrom1=1, pos1=2, chrom2=5, pos2=6,
               oe_normalize=False, per_gene_mean=False, min_gene_bins=None,
               mean_by='nnz', log_oe=False, min_offset=1, max_offset=None, flank_contrast=False):
    chrom_sizes = pd.read_csv(chrom_size_path, sep='\t', header=None, index_col=0)
    gene_meta = pd.read_csv(gene_meta_path, sep='\t', header=None, index_col=3)
    gene_meta = gene_meta[gene_meta[0].isin(chrom_sizes.index)]
    gene_meta[1] = (gene_meta[1] - slop) // resolution
    gene_meta[2] = (gene_meta[2] + slop) // resolution
    # (C) widen very short genes to at least min_gene_bins bins (symmetric) to
    # stabilize their score; clip start to >=1 so the (xx-1) impute window is valid.
    if min_gene_bins and min_gene_bins > 1:
        span = gene_meta[2] - gene_meta[1]
        need = ((min_gene_bins - 1) - span).clip(lower=0)
        left = need // 2
        gene_meta[1] = (gene_meta[1] - left).clip(lower=1)
        gene_meta[2] = gene_meta[2] + (need - left)
    if mode == 'raw' and (oe_normalize or log_oe or flank_contrast or mean_by != 'nnz'
                          or min_offset != 1 or max_offset is not None):
        print("WARNING: oe_normalize/log_oe/flank_contrast/mean_by/min_offset/max_offset are "
              "only supported for mode='impute'; ignored for raw.")
    # the workers append gene results grouped by chrom in chrom_sizes.index order,
    # not in gene_meta file order, so the output columns must follow that same
    # order -- otherwise gene ids get misaligned with their values.
    gene_order = [gid for chrom in chrom_sizes.index
                  for gid in gene_meta.index[gene_meta[0] == chrom]]
    cell_table = pd.read_csv(cell_table_path, sep='\t', header=None, index_col=None).values
    with ProcessPoolExecutor(cpu) as exe:
        future_dict = {}
        for cell, cell_path in cell_table:
            if mode=='impute':
                future = exe.submit(gene_score_impute,
                                    cell_path=cell_path,
                                    chrom_sizes=chrom_sizes,
                                    gene_meta=gene_meta,
                                    oe_normalize=oe_normalize,
                                    per_gene_mean=per_gene_mean,
                                    mean_by=mean_by, log_oe=log_oe,
                                    min_offset=min_offset, max_offset=max_offset,
                                    flank_contrast=flank_contrast)
            elif mode=='raw':
                future = exe.submit(gene_score_raw,
                                    cell_path=cell_path,
                                    chrom_sizes=chrom_sizes,
                                    gene_meta=gene_meta, 
                                    resolution=resolution, 
                                    chrom1=chrom1, 
                                    pos1=pos1, 
                                    chrom2=chrom2, 
                                    pos2=pos2,
                                    per_gene_mean=per_gene_mean)
            else:
                print("ERROR : Mode must be one of impute/raw/diag")
                return 0
            future_dict[future] = cell

        result, cell_list = [], []
        for future in as_completed(future_dict):
            cell = future_dict[future]
            print(f'{cell} finished.')
            result.append(future.result())
            cell_list.append(cell)

    result = pd.DataFrame(result, index=cell_list, columns=gene_order)
    # restore the original gene_meta order for reproducibility (labels are now
    # correctly aligned, so this is a safe relabeling-free reorder)
    result = result.reindex(columns=gene_meta.index)
    result.to_hdf(output_hdf_path, key='data', complevel=9)
    # window size per gene, so short / low-information genes can be filtered or weighted
    info = gene_info(gene_meta, chrom_sizes, resolution, min_offset, max_offset)
    info.reindex(gene_meta.index).to_csv(output_hdf_path + '.gene_info.tsv', sep='\t',
                                          index_label='gene_id')

