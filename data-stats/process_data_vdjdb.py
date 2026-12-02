from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
import requests

OUT = Path('vdjdb')
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_table('./datasets/vdjdb-2026-06-03.txt.xz', engine='pyarrow')
filters = df["complex.id"].gt(0) & df["species"].eq("HomoSapiens")
paired = df[filters].copy()
paired = paired.set_index(["complex.id", "gene"]).unstack()
paired.columns = [f"{c}.{g.lower()[-1]}" for c, g in paired.columns]
paired = paired[~(paired["reference.id.a"].isna() | paired["reference.id.b"].isna())].copy()
paired = (
    paired.drop("reference.id.b", axis=1)
    .rename({"reference.id.a": "reference.id"}, axis=1)
    .copy()
)
single = df[df['complex.id'].eq(0) & df['species'].eq('HomoSapiens')].copy()
# Cumulative frequencies and raw counts for the chart panels.
hlas = pd.concat((single[['mhc.a', 'mhc.b']].apply(lambda x:' : '.join(x), axis=1), paired[['mhc.a.a', 'mhc.b.a']].apply(lambda x:' : '.join(x), axis=1)), axis=0)
hlas.value_counts(normalize=True).cumsum().to_csv('vdjdb/hla_stats_all.csv')
hlas.value_counts().to_csv('vdjdb/hla_stats_raw_counts_all.csv')
antigen = pd.concat((single['antigen.species'], paired['antigen.species.a']) ,axis=0)
antigen.value_counts().to_csv('vdjdb/epitope_stats_raw_counts_all.csv')
antigen.value_counts(normalize=True).cumsum().to_csv('vdjdb/epitope_stats_all.csv')
paired[['mhc.a.a', 'mhc.b.a']].apply(lambda x:' : '.join(x), axis=1).value_counts(normalize=True).cumsum().to_csv('vdjdb/hla_stats_paired.csv')
paired['antigen.species.a'].value_counts(normalize=True).cumsum().to_csv('vdjdb/epitope_stats_paired.csv')
refs = pd.concat((single['reference.id'], paired['reference.id']) ,axis=0)
refs.value_counts(normalize=True).cumsum().to_csv('vdjdb/ref_stats_all.csv')
refs.value_counts().to_csv('vdjdb/ref_stats_raw_counts_all.csv')

# Epitope-HLA group sizes, retaining the original deduplication rules.
sizes = pd.DataFrame(np.vstack((paired.drop_duplicates(subset=['cdr3.a', 'cdr3.b', 'v.segm.a', 'v.segm.b', 'j.segm.a', 'j.segm.b', 'mhc.a.a', 'mhc.b.a', 'antigen.epitope.a']).groupby(['antigen.epitope.a', 'mhc.a.a', 'mhc.b.a']).size().reset_index().values,
           single.drop_duplicates(subset=['antigen.epitope', 'cdr3', 'v.segm', 'j.segm', 'mhc.a', 'mhc.b']).groupby(['antigen.epitope', 'mhc.a', 'mhc.b']).size().reset_index().values)), 
             columns=['antigen.epitope', 'mhc.a', 'mhc.b', 'count']).groupby(['antigen.epitope', 'mhc.a', 'mhc.b']).sum()['count']
result_df = pd.DataFrame({'Size': np.arange(1, sizes.max() + 2)})
result_df['Proportion <= Size'] = result_df['Size'].apply(lambda x: sizes.le(x).mean())
result_df.to_csv('vdjdb/group_sizes_all.csv')
sizes.sort_values().to_csv('vdjdb/group_sizes_raw_counts_all.csv')
sizes = paired.drop_duplicates(subset=['cdr3.a', 'cdr3.b', 'v.segm.a', 'v.segm.b', 'j.segm.a', 'j.segm.b', 'mhc.a.a', 'mhc.b.a', 'antigen.epitope.a']).groupby(['antigen.epitope.a', 'mhc.a.a', 'mhc.b.a']).size()

result_df = pd.DataFrame({'Size': np.arange(1, sizes.max() + 2)})
result_df['Proportion <= Size'] = result_df['Size'].apply(lambda x: sizes.le(x).mean())
result_df.to_csv('vdjdb/group_sizes_paired.csv')
# Reference years: query PubMed using the PMID identifiers in the source data.

def get_pubmed_years_batch(pmid_list: list[str | int], chunk_size: int = 450) -> dict[str, str | None]:
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    results = {}

    # Split PMIDs into chunks of up to 400 (safe limit is <= 500)
    for i in range(0, len(pmid_list), chunk_size):
        chunk = [str(x) for x in pmid_list[i:i + chunk_size]]
        
        # Pass parameters via 'data' (HTTP POST) to avoid URL length limits
        payload = {
            "db": "pubmed",
            "id": ",".join(chunk),
            "retmode": "json"
        }
        
        response = requests.post(url, data=payload, timeout=30)
        response.raise_for_status()
        
        data = response.json().get("result", {})
        
        for pmid in chunk:
            item = data.get(pmid)
            if item:
                date_str = item.get("sortpubdate") or item.get("pubdate", "")
                match = re.search(r"\b(18|19|20)\d{2}\b", date_str)
                results[pmid] = match.group(0) if match else None
            else:
                results[pmid] = None
        
        # NCBI asks for max 3 requests/sec without API key (sleep 0.35s between batches)
        time.sleep(0.35)

    return results
refs = pd.concat((single['reference.id'], paired['reference.id']), axis=0).dropna()
refs = refs[refs.str.startswith('PMID')]
uni_refs = refs.value_counts().reset_index()['reference.id']
uni_pmid_refs = uni_refs[uni_refs.str.startswith("PMID")]
ref_years = get_pubmed_years_batch([i.strip() for i in uni_pmid_refs.str[5:].tolist()])
ref_with_year = pd.merge(refs.apply(lambda x:x[5:].strip()), pd.Series(ref_years, name='year'), right_index=True, left_on='reference.id', how='left')
ref_year = ref_with_year['year'].value_counts().sort_index().reset_index()
ref_year['pct'] = ref_year['count'] / ref_year['count'].sum()
ref_year.to_csv('vdjdb/ref_year.csv')


