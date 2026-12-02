from pathlib import Path

import numpy as np
import pandas as pd

DATA = './datasets/receptor_table_export_1784710619.csv.xz'
REFERENCES = './datasets/reference_full_v3.csv.xz'

OUT = Path('main')
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, engine='pyarrow')

paired_columns = [
    'Chain 1 - Curated J Gene', 'Chain 1 - Curated V Gene', 'Chain 1 - CDR3 Curated',
    'Chain 2 - Curated J Gene', 'Chain 2 - Curated V Gene', 'Chain 2 - CDR3 Curated',
]
paired = df.dropna(subset=paired_columns).copy()

# Cumulative proportions and raw counts used by generate_charts.py.
for column, prefix in [
    ('Epitope - Source Organism', 'epitope'),
    ('Assay - MHC Allele Names', 'hla'),
    ('Reference - IEDB IRI', 'ref'),
]:
    counts = df[column].value_counts()
    counts.div(counts.sum()).cumsum().rename('proportion').to_csv(
        OUT / f'{prefix}_stats_all.csv'
    )
    counts.rename('count').to_csv(
        OUT / f'{prefix}_stats_raw_counts_all.csv'
    )

# Paired-chain cumulative proportions.
for column, prefix in [
    ('Epitope - Source Organism', 'epitope'),
    ('Assay - MHC Allele Names', 'hla'),
]:
    paired[column].value_counts(normalize=True).cumsum().rename('proportion').to_csv(
        OUT / f'{prefix}_stats_paired.csv'
    )

# Epitope-HLA group-size distributions and largest-group counts.
keys = ['Epitope - Name', 'Assay - MHC Allele Names']
dedup_keys = keys + ['Chain 1 - CDR3 Curated', 'Chain 2 - CDR3 Curated']

for subset, suffix in [(df, 'all'), (paired, 'paired')]:
    sizes = subset.drop_duplicates(subset=dedup_keys).groupby(keys).size()
    result = pd.DataFrame({'Size': np.arange(1, sizes.max() + 2)})
    result['Proportion <= Size'] = (
        np.searchsorted(
            np.sort(sizes.to_numpy()),
            result['Size'],
            side='right'
        ) / len(sizes)
    )
    result.to_csv(OUT / f'group_sizes_{suffix}.csv')

    if suffix == 'all':
        sizes.sort_values().to_csv(
            OUT / 'group_sizes_raw_counts_all.csv'
        )

# Publication-year proportions.
references = pd.read_csv(REFERENCES, skiprows=1)
record_refs = df[['Reference - IEDB IRI']].copy()
record_refs['Reference - IEDB IRI'] = (
    record_refs['Reference - IEDB IRI']
    .str.replace('https', 'http', regex=False)
)
merged = record_refs.merge(
    references,
    left_on='Reference - IEDB IRI',
    right_on='IEDB IRI',
    how='left'
)
years = merged['Date'].value_counts().sort_index().reset_index()
years['pct'] = years['count'] / years['count'].sum()
years.to_csv(OUT / 'ref_year.csv')

