from pathlib import Path
import numpy as np
import pandas as pd

output_dir = Path('y21')
output_dir.mkdir(parents=True, exist_ok=True)

# Match the original notebook's reference-year filtering (2021 onwards).
df = pd.read_csv('./datasets/receptor_table_export_1784710619.csv.xz', engine='pyarrow')
ref_df = pd.read_csv('./datasets/reference_full_v3.csv.xz', skiprows=1)
df['Reference - IEDB IRI'] = df['Reference - IEDB IRI'].str.replace('https', 'http')
df_meta = df.merge(ref_df, left_on='Reference - IEDB IRI', right_on='IEDB IRI', how='left')
df = df[df_meta['Date'].ge(2021)].copy()

paired_columns = [
    'Chain 1 - Curated J Gene', 'Chain 1 - Curated V Gene',
    'Chain 1 - CDR3 Curated', 'Chain 2 - Curated J Gene',
    'Chain 2 - Curated V Gene', 'Chain 2 - CDR3 Curated',
]
paired = df[~df[paired_columns].isna().any(axis=1)].copy()

# Cumulative category proportions and raw record counts.
for column, prefix in [
    ('Epitope - Source Organism', 'epitope'),
    ('Assay - MHC Allele Names', 'hla'),
    ('Reference - IEDB IRI', 'ref'),
]:
    df[column].value_counts(normalize=True).cumsum().to_csv(output_dir / f'{prefix}_stats_all.csv')
    df[column].value_counts().to_csv(output_dir / f'{prefix}_stats_raw_counts_all.csv')

for column, prefix in [
    ('Epitope - Source Organism', 'epitope'),
    ('Assay - MHC Allele Names', 'hla'),
]:
    paired[column].value_counts(normalize=True).cumsum().to_csv(output_dir / f'{prefix}_stats_paired.csv')

# Publication years: retain the original CSV layout, including the index.
df_meta = df.merge(ref_df, left_on='Reference - IEDB IRI', right_on='IEDB IRI', how='left')
ref_year = df_meta['Date'].value_counts().sort_index().reset_index()
ref_year['pct'] = ref_year['count'] / ref_year['count'].sum()
ref_year.to_csv(output_dir / 'ref_year.csv')

# Unique TCR counts per epitope-HLA group, using the original deduplication keys.
keys = ['Epitope - Name', 'Assay - MHC Allele Names']
tcr_keys = keys + ['Chain 1 - CDR3 Curated', 'Chain 2 - CDR3 Curated']

for subset, suffix in [(df, 'all'), (paired, 'paired')]:
    sizes = subset.drop_duplicates(subset=tcr_keys).groupby(keys).size()
    result = pd.DataFrame({'Size': np.arange(1, sizes.max() + 2)})
    result['Proportion <= Size'] = result['Size'].apply(lambda x: sizes.le(x).mean())
    result.to_csv(output_dir / f'group_sizes_{suffix}.csv')
    if suffix == 'all':
        sizes.sort_values().to_csv(output_dir / 'group_sizes_raw_counts_all.csv')

