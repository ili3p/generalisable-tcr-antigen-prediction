# flake8: noqa: E402
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from pathlib import Path

def process(file):
    dtype = {
        "barcode": "object",
        "f_read_num": "int64",
        "f_filter_flag": "object",
        "f_ctrl_num": "int64",
        "r_read_num": "int64",
        "r_filter_flag": "object",
        "r_ctrl_num": "int64",
        "f_tag": "object",
        "r_tag": "object",
        "f_phred": "object",
        "r_phred": "object",
        "f_nt": "object",
        "r_nt": "object",
        "merged": "object",
        "f_aa": "object",
        "r_aa": "object",
        "merged_aa": "object",
        "cdr3_aa": "object",
        "has_f_cdr1": "bool",
        "has_r_cdr1": "bool",
        "has_f_cdr2_wt": "bool",
        "has_r_cdr2_wt": "bool",
        "has_f_cdr2_c5": "bool",
        "has_r_cdr2_c5": "bool",
        "is_productive": "bool",
    }

    raw = pd.read_csv(file, engine="pyarrow", dtype=dtype)

    # less strict, at least one read got the right CDR1 and CDR2
    df_wt = raw[
        raw["is_productive"]
        & (raw["has_f_cdr1"] | raw["has_r_cdr1"])
        & (raw["has_f_cdr2_wt"] | raw["has_r_cdr2_wt"])
        & raw["cdr3_aa"].fillna("").str.len().gt(0)
    ]
    df_c5 = raw[
        raw["is_productive"]
        & (raw["has_f_cdr1"] | raw["has_r_cdr1"])
        & (raw["has_f_cdr2_c5"] | raw["has_r_cdr2_c5"])
        & raw["cdr3_aa"].fillna("").str.len().gt(0)
    ]

    # we can be strict and consider a clone if the whole chain in AA or NT is equal
    # but I am ok with matching at least the CDR loops as we already filter out the 1-clones.

    clones_wt = (
        df_wt["cdr3_aa"]
        .value_counts()
        .loc[lambda x: x > 1]
        .reset_index()
        .rename({"cdr3_aa": "cdr3.b"}, axis=1)
    )
    clones_wt["cdr2.b"] = "SVGAGI"

    clones_c5 = (
        df_c5["cdr3_aa"]
        .value_counts()
        .loc[lambda x: x > 1]
        .reset_index()
        .rename({"cdr3_aa": "cdr3.b"}, axis=1)
    )
    clones_c5["cdr2.b"] = "SVSVGM"

    clones = pd.concat((clones_wt, clones_c5), axis=0).sort_values(
        "count", ascending=False
    )

    clones["cdr1.b"] = "MNHEY"

    clones["cdr1.a"] = "DSAIYN"
    clones["cdr2.a"] = "IQSSQRE" if file.stem.find("C53") == -1 else "ITPWQRE"
    clones["cdr3.a"] = "CAVRPTSGGSYIPTF"

    clones["v.segm.a"] = "TRAV21*01"  # but the cdr2 loop might be different
    clones["j.segm.a"] = "TRAJ6*01"

    clones["v.segm.b"] = "TRBV6-5*01"  # but the cdr2 loop might be different
    clones["j.segm.b"] = "TRBJ2-2*01"

    filename = f"csvs/{file.stem.split('_')[0]}_clones.csv"
    clones.to_csv(filename, index=False)

    return filename


files = sorted(Path("csvs/").glob("*_df.csv"))

with mp.Pool() as pool:
    tbar = tqdm(pool.imap_unordered(process, files), total=len(files))
    tbar.set_description_str("Processing files")
    for filename in tbar:
        tbar.set_description_str(f"Saved {filename}")

print("grouping all of them")

ins = sorted(Path("csvs/").glob("Input*_clones.csv"))
outs = sorted(Path("csvs/").glob("Output*_clones.csv"))

gr_cols = [
    "cdr1.a",
    "cdr1.b",
    "cdr2.a",
    "cdr2.b",
    "cdr3.a",
    "cdr3.b",
    "v.segm.a",
    "j.segm.a",
    "v.segm.b",
    "j.segm.b",
]

in_clones = (
    pd.concat([pd.read_csv(i) for i in ins], axis=0)
    .groupby(gr_cols)["count"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

out_clones = (
    pd.concat([pd.read_csv(i) for i in outs], axis=0)
    .groupby(gr_cols)["count"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

in_clones.to_csv("csvs/input_clones.csv", index=False)
out_clones.to_csv("csvs/output_clones.csv", index=False)

mask = pd.merge(in_clones, out_clones.drop("count", axis=1), how="left", indicator=True)
non_binders = in_clones[mask["_merge"].eq("left_only")]

non_binders.to_csv("csvs/non_binder_clones.csv", index=False)
