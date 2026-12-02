import multiprocessing as mp
import os
import random

import numpy as np
import pandas as pd
import sceptr
import tidytcells as tt
import torch
from tqdm import trange

SEED = int(os.environ.get("SEED", 139))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.set_float32_matmul_precision("high")
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

N_CPUS = mp.cpu_count()


def get_distances(left_df, right_df):
    return sceptr.calc_cdist_matrix(left_df, right_df)


def compute_AUC(dp_raw, dn):
    dp = torch.sort(dp_raw, dim=1).values
    n_pos = dp.shape[1]
    n_neg = dn.shape[1]

    if n_pos == 0 or n_neg == 0:
        return torch.full((dp.shape[0],), float("nan"), device=dp.device)

    counts = torch.searchsorted(dp, dn, right=True)
    valid_pairs = counts.sum(dim=1, dtype=torch.float32)
    auc = valid_pairs / (n_pos * n_neg)

    return auc


def score(pos, neg, n_samples=10_000):
    print(f"Pos: {pos.shape[0]:12,d}")
    print(f"Neg: {neg.shape[0]:12,d}")
    n = pos.shape[0]
    m = neg.shape[0]
    n_s = min(min(n, m), n_samples)

    pos_idx = torch.rand(n).topk(n_s, largest=False, sorted=False)
    neg_idx = torch.rand(m).topk(n_s, largest=False, sorted=False)

    pos_samples = pos.iloc[pos_idx.indices]
    neg_samples = neg.iloc[neg_idx.indices]

    d_pos = get_distances(pos_samples, pos_samples)
    d_pos = torch.from_numpy(d_pos[np.triu_indices_from(d_pos, k=1)]).flatten()[None]

    d_neg = get_distances(pos_samples, neg_samples)
    d_neg = torch.from_numpy(d_neg).flatten()[None]

    print(f"Comparing {d_pos.shape[1]: 12,d} positive distances")
    print(f"       vs {d_neg.shape[1]: 12,d} negative distances")

    results = dict(auc_100=compute_AUC(d_pos, d_neg).item())
    print(f"{results['auc_100']:.3f}")

    return results


def score_against_others(pos, neg, other, n_samples=10_000):
    print(f"Pos: {pos.shape[0]:12,d}")
    print(f"Neg: {neg.shape[0]:12,d}")
    print(f"Oth: {other.shape[0]:12,d}")
    n = min(pos.shape[0], n_samples)
    m = min(neg.shape[0], n_samples)
    o = min(other.shape[0], n_samples)

    pos_idx = torch.rand(pos.shape[0]).topk(n, largest=False, sorted=False)
    neg_idx = torch.rand(neg.shape[0]).topk(m, largest=False, sorted=False)
    oth_idx = torch.rand(other.shape[0]).topk(o, largest=False, sorted=False)

    pos_samples = pos.iloc[pos_idx.indices]
    neg_samples = neg.iloc[neg_idx.indices]
    oth_samples = other.iloc[oth_idx.indices]

    d_pos = get_distances(pos_samples, oth_samples)
    d_pos = torch.from_numpy(d_pos).flatten()[None]

    d_neg = get_distances(pos_samples, neg_samples)
    d_neg = torch.from_numpy(d_neg).flatten()[None]

    print(f"Comparing {d_pos.shape[1]: 12,d} positive distances")
    print(f"       vs {d_neg.shape[1]: 12,d} negative distances")

    results = dict(auc_100=compute_AUC(d_pos, d_neg).item())
    print(f"{results['auc_100']:.3f}")

    return results


tcr_cols = ["cdr3.a", "cdr3.b", "v.segm.a", "v.segm.b"]
sceptr_cols = ["CDR3A", "CDR3B", "TRAV", "TRBV"]


def to_sceptr_format(df):
    out = (
        df[tcr_cols].drop_duplicates().rename(dict(zip(tcr_cols, sceptr_cols)), axis=1)
    )

    out[["TRAV", "TRBV"]] = out[["TRAV", "TRBV"]].map(
        lambda x: tt.tr.standardize(
            x,
            enforce_functional=True,
            precision="allele",
            log_failures=False,
        )
    )
    return out


vdjdb = pd.read_csv("../vdjdb_full_df.csv")

own_binders = pd.read_csv("../binder_clones.csv")
own_cc_binders = own_binders[
    own_binders["cdr2.b"].eq("SVGAGI") & own_binders["cdr2.a"].eq("IQSSQRE")
].copy()
own_non_binders = pd.read_csv("../non_binder_clones.csv")
own_cc_non_binders = own_non_binders[
    own_non_binders["cdr2.b"].eq("SVGAGI") & own_non_binders["cdr2.a"].eq("IQSSQRE")
].copy()
ref_mask = vdjdb["reference.id"].eq("PMID:40498839")
paper_binders = vdjdb[ref_mask].copy()
cluster = paper_binders["cluster"].iloc[0]
vdjdb_non_binders = vdjdb[~vdjdb["cluster"].eq(cluster)].copy()

vdjdb_other_binders = vdjdb[vdjdb["cluster"].eq(cluster) & ~ref_mask].copy()

own_binders = to_sceptr_format(own_binders)
own_cc_binders = to_sceptr_format(own_cc_binders)
own_non_binders = to_sceptr_format(own_non_binders)
own_cc_non_binders = to_sceptr_format(own_cc_non_binders)
paper_binders = to_sceptr_format(paper_binders)
vdjdb_non_binders = to_sceptr_format(vdjdb_non_binders)
vdjdb_other_binders = to_sceptr_format(vdjdb_other_binders)

print(f"{vdjdb_non_binders.shape[0]:,d}")
print(f"{own_cc_non_binders.shape[0]:,d}")

n_trials = 100

all_binders = pd.concat((own_cc_binders, vdjdb_other_binders), axis=0)

group_1 = [
    score(all_binders, vdjdb_non_binders) for _ in trange(n_trials, desc="Group 1")
]
pd.DataFrame(group_1).to_csv("results/sceptr_group1.csv")

group_2 = [
    score(own_cc_binders, own_cc_non_binders) for _ in trange(n_trials, desc="Group 2")
]
pd.DataFrame(group_2).to_csv("results/sceptr_group2.csv")

group_3 = [
    score_against_others(own_cc_binders, own_cc_non_binders, other=vdjdb_other_binders)
    for _ in trange(n_trials, desc="Group 3")
]
pd.DataFrame(group_3).to_csv("results/sceptr_group3.csv")
