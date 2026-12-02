import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set publication style matching top journals (Nature / Cell style)
plt.rcParams['font.sans-serif'] = 'Helvetica'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['xtick.color'] = '#333333'
plt.rcParams['ytick.color'] = '#333333'

sns.set_theme(style='ticks', palette='muted')

# Load CSV files and merge raw counts for Epitopes
epitope_all = pd.read_csv('vdjdb/epitope_stats_all.csv')
epitope_counts = pd.read_csv('vdjdb/epitope_stats_raw_counts_all.csv')
epitope_all = epitope_all.merge(epitope_counts, on='Unnamed: 0', how='left')
epitope_all.rename(columns={'count': 'raw_count'}, inplace=True)

epitope_paired = pd.read_csv('vdjdb/epitope_stats_paired.csv')

# Load CSV files and merge raw counts for HLAs
hla_all = pd.read_csv('vdjdb/hla_stats_all.csv')
hla_counts = pd.read_csv('vdjdb/hla_stats_raw_counts_all.csv')
hla_all = hla_all.merge(hla_counts, on='Unnamed: 0', how='left')
hla_all.rename(columns={'count': 'raw_count'}, inplace=True)

# Load CSV files and merge raw counts for References
ref_all = pd.read_csv('vdjdb/ref_stats_all.csv')
ref_counts = pd.read_csv('vdjdb/ref_stats_raw_counts_all.csv')
ref_all = ref_all.merge(ref_counts, on='reference.id', how='left')
ref_all.rename(columns={'count': 'raw_count'}, inplace=True)

hla_paired = pd.read_csv('vdjdb/hla_stats_paired.csv')
groups_all = pd.read_csv('vdjdb/group_sizes_all.csv')
groups_paired = pd.read_csv('vdjdb/group_sizes_paired.csv')

fig, axes = plt.subplots(3, 2, figsize=(14, 16.5))
plt.subplots_adjust(wspace=0.32, hspace=0.45)

# Color Palette definition
PRIMARY = '#2b5c8f'
SECONDARY = '#4682b4'
TERTIARY = '#5fa8d3'  # Another shade of blue for Panel D
ACCENT = '#d95f02'
PAIRED_COLOR = '#e74c3c'
LIGHT_GREY = '#e0e0e0'
DARK_GREY = '#a3a3a3'
GREEN_DARK = '#2d6a4f' 
GREEN_MID = '#52b788'
ORANGE_WARN = '#f39c12'
RED_ERROR = '#e74c3c'

# --- Panel A: Epitope Skewness ---
ax_a = axes[0, 0]
total_epitopes = len(epitope_all)

# Take top 10
ep_combined = epitope_all.iloc[:10].copy()

name_map = {
    'Human herpesvirus 4 (Epstein Barr virus)': 'EBV (HHV-4)',
    'Human herpesvirus 5 (Human cytomegalovirus)': 'CMV (HHV-5)',
    'Human herpesvirus 5 strain AD169 (Human cytomegalovirus (strain AD169))': 'CMV-AD169 (HHV-5)',
    'Human T-cell leukemia virus type I (Human T cell leukemia virus type 1)': 'HTLV-1',
    'Influenza A virus': 'Influenza A',
    'Homo sapiens (human)': 'Homo sapiens',
    'HomoSapiens':'Homo Sapiens',
    'InfluenzaA':'Influenza A',
    'M.tuberculosis': 'M. tuberculosis',
    'Hepatitis B virus (Human hepatitis B virus)': 'HBV',
    'Yellow fever virus (Flavivirus febricis)': 'Yellow fever',
    'Mycobacterium tuberculosis': 'M. tuberculosis',
    'SARS coronavirus Tor2 (Severe acute respiratory syndrome-related coronavirus Tor2)': 'SARS-CoV (Tor2)',
    'Triticum aestivum (Canadian hard winter wheat)': 'T. aestivum',
    'Influenza A virus (A/California/07/2009(H1N1))': 'IAV (H1N1-Cal09)',
}
ep_combined['short_name'] = ep_combined['Unnamed: 0'].replace(name_map)
# Fallback for empty/NaN
ep_combined['short_name'] = ep_combined['short_name'].fillna('Lowest Rank Item')
ep_combined['short_name'] = ep_combined['short_name'].str[:55]

y_pos_a = list(range(ep_combined.shape[0]))
bars_a = ax_a.barh(
    y_pos_a, ep_combined['raw_count'], color=PRIMARY, alpha=0.85, height=0.9
)
ax_a.set_yticks(y_pos_a)
ax_a.set_yticklabels(ep_combined['short_name'], fontsize=12)
ax_a.invert_yaxis()

ax_a.text(-0.025, 0.01, f"(Total: {total_epitopes:,})", va='bottom', ha='right', 
          transform=ax_a.transAxes, fontsize=10, fontweight='bold', color='#333333')

ax_a.set_xlabel('Number of Records', fontsize=10, fontweight='bold')
ax_a.set_title('A. Epitope Source Organism Skewness (All Data)', fontsize=12, fontweight='bold', pad=5)

max_count_a = ep_combined['raw_count'].max()

for i, bar in enumerate(bars_a):
    width = bar.get_width()
    cum_val = ep_combined['proportion'].iloc[i] * 100
    ax_a.text(width + (max_count_a * 0.025), bar.get_y() + bar.get_height() / 2, 
              f'{int(width):,} (cum: {cum_val:.1f}%)', va='center', ha='left', fontsize=10)

ax_a.axhline(3.55, color=ACCENT, linestyle='--', linewidth=1)
ax_a.text(max_count_a * 0.35, 3.45, 'Top 4 Epitopes = 84.1% of Data', color=ACCENT, fontweight='bold', fontsize=10)
ax_a.set_xlim(0, max_count_a * 1.45)
sns.despine(ax=ax_a)


# --- Panel B: HLA Restrictions Skewness ---
ax_b = axes[0, 1]
total_hla = len(hla_all)

hla_combined = hla_all.iloc[:10].copy()

y_pos_b = list(range(10))
bars_b = ax_b.barh(
    y_pos_b, hla_combined['raw_count'], color=SECONDARY, alpha=0.85, height=0.9
)
ax_b.set_yticks(y_pos_b)
labels_b = list(hla_combined['Unnamed: 0'].fillna('Lowest Rank Item').str.replace(' : B2M','').str.replace(' : ', '\n'))
ax_b.set_yticklabels(labels_b, fontsize=12)
ax_b.invert_yaxis()

ax_b.text(-0.025, 0.01, f"(Total: {total_hla:,})", va='bottom', ha='right', 
          transform=ax_b.transAxes, fontsize=10, fontweight='bold', color='#333333')

ax_b.set_xlabel('Number of Records', fontsize=10, fontweight='bold')
ax_b.set_title('B. HLA Restriction Skewness (All Data)', fontsize=12, fontweight='bold', pad=5)

max_count_b = hla_combined['raw_count'].max()

for i, bar in enumerate(bars_b):
    width = bar.get_width()
    cum_val = hla_combined['proportion'].iloc[i] * 100
    ax_b.text(width + (max_count_b * 0.025), bar.get_y() + bar.get_height() / 2, 
              f'{int(width):,} (cum: {cum_val:.1f}%)', va='center', ha='left', fontsize=10)

ax_b.axhline(3.55, color=ACCENT, linestyle='--', linewidth=1)
ax_b.text(max_count_b * 0.35, 3.45, 'Top 4 HLA Categories = 83.1% of Data', color=ACCENT, fontweight='bold', fontsize=10)
ax_b.set_xlim(0, max_count_b * 1.55)
sns.despine(ax=ax_b)


# --- Panel C: Epitope-HLA Group Size Distribution ---
ax_c = axes[1, 0]

# Extract data up to size 20
groups_all_sub = groups_all[groups_all['Size'] <= 20]
groups_paired_sub = groups_paired[groups_paired['Size'] <= 20]

ax_c.plot(groups_all_sub['Size'].astype(int), groups_all_sub['Proportion <= Size'] * 100,
          marker='o', color=PRIMARY, label='All Data', linewidth=2, markersize=5)
ax_c.plot(groups_paired_sub['Size'], groups_paired_sub['Proportion <= Size'] * 100,
          marker='s', color=PAIRED_COLOR, label='Paired-chain Subset', linewidth=2, linestyle='--', markersize=5)

# Format the customized x-ticks
xticks_c = list(range(1, 21, 1))
xticklabels_c = [str(x) for x in range(1, 21, 1)]
ax_c.set_xticks(xticks_c)
ax_c.set_xticklabels(xticklabels_c)

psz10 = groups_paired_sub[groups_paired_sub['Size'].eq(10)]['Proportion <= Size'].item() * 100 
asz10 = groups_all_sub[groups_all_sub['Size'].eq(10)]['Proportion <= Size'].item() * 100 

ax_c.axvline(10, color='#555555', linestyle=':', linewidth=1.2)
ax_c.axhline(asz10, color=PRIMARY, linestyle=':', linewidth=0.9)
ax_c.axhline(psz10, color=PAIRED_COLOR, linestyle=':', linewidth=0.9)

ax_c.scatter([10], [asz10], color=PRIMARY, s=50, zorder=5)
ax_c.scatter([10], [psz10], color=PAIRED_COLOR, s=50, zorder=5)

ax_c.annotate(f'{asz10:.1f}% $\leq$ 10 TCRs\n(All Data)', xy=(10, asz10), xytext=(10.5, 76),
              arrowprops=dict(facecolor=PRIMARY, shrink=0.08, width=1, headwidth=5),
              fontsize=8.5, color=PRIMARY, fontweight='bold')
ax_c.annotate(f'{psz10:.1f}% $\leq$ 10 TCRs\n(Paired-chain Subset)', xy=(10, psz10), xytext=(10.5, 93.5),
              arrowprops=dict(facecolor=PAIRED_COLOR, shrink=0.08, width=1, headwidth=5),
              fontsize=8.5, color=PAIRED_COLOR, fontweight='bold')

ax_c.set_xlabel('Epitope-HLA Group Size (Number of TCRs)', fontsize=10, fontweight='bold')
ax_c.set_ylabel('Cumulative Proportion of Groups (%)', fontsize=10, fontweight='bold')
ax_c.set_title('C. Epitope-HLA Group Size Distribution', fontsize=12, fontweight='bold', pad=5)
ax_c.set_xlim(0.5, 20.5)
ax_c.set_ylim(35, 102)
ax_c.legend(loc='upper left', frameon=True, fontsize=10)
sns.despine(ax=ax_c)

# Load raw counts for Top 5
group_sizes_raw = pd.read_csv('vdjdb/group_sizes_raw_counts_all.csv')
group_sizes_raw.rename(columns={group_sizes_raw.columns[-1]: 'count'}, inplace=True)
top5_raw = group_sizes_raw.nlargest(5, 'count').copy()
top5_raw['label'] = top5_raw['antigen.epitope'].astype(str).str[:3] + " " + top5_raw['mhc.a'].astype(str)

# Add Top 5 Inset Chart at bottom right
ax_inset = ax_c.inset_axes([0.72, 0.08, 0.30, 0.35])
y_pos_inset = list(range(5))
ax_inset.barh(y_pos_inset, top5_raw['count'], color=PRIMARY, alpha=0.85, height=0.9)
ax_inset.set_yticks(y_pos_inset)
ax_inset.set_yticklabels(top5_raw['label'], fontsize=9)
ax_inset.invert_yaxis()
ax_inset.set_title("Top 5 Largest Groups (All Data)", fontsize=9, fontweight='bold', loc='right')
ax_inset.tick_params(axis='y', labelsize=8)
ax_inset.tick_params(axis='x', labelsize=7.5)
ax_inset.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{int(x):,}"))
bars = ax_inset.barh(y_pos_inset, top5_raw['count'], color=PRIMARY, alpha=0.85, height=0.9)
ax_inset.bar_label(bars, fmt='{:,}', label_type='center', color='white', fontsize=8, fontweight='bold')
sns.despine(ax=ax_inset)


# --- Panel D: Reference Skewness ---
ax_d = axes[1, 1]
total_refs = len(ref_all)

# Take top 10
ref_combined = ref_all.iloc[:10].copy()

# Map full URLs to shortened 'IEDB:ID' representation
ref_combined['short_name'] = ref_combined['reference.id'].apply(lambda x:'10X (A new way...)' if x.find('10xge') != -1 else x)

y_pos_d = list(range(ref_combined.shape[0]))
bars_d = ax_d.barh(
    y_pos_d, ref_combined['raw_count'], color=TERTIARY, alpha=0.85, height=0.9
)
ax_d.set_yticks(y_pos_d)
ax_d.set_yticklabels(ref_combined['short_name'], fontsize=12)
ax_d.invert_yaxis()

ax_d.text(-0.025, 0.01, f"(Total: {total_refs:,})", va='bottom', ha='right', 
          transform=ax_d.transAxes, fontsize=10, fontweight='bold', color='#333333')

ax_d.set_xlabel('Number of Records', fontsize=10, fontweight='bold')
ax_d.set_title('D. Publication Reference Skewness (All Data)', fontsize=12, fontweight='bold', pad=5)

max_count_d = ref_combined['raw_count'].max()

for i, bar in enumerate(bars_d):
    width = bar.get_width()
    cum_val = ref_combined['proportion'].iloc[i] * 100
    ax_d.text(width + (max_count_d * 0.025), bar.get_y() + bar.get_height() / 2, 
              f'{int(width):,} (cum: {cum_val:.1f}%)', va='center', ha='left', fontsize=10)

top4_prop = ref_combined['proportion'].iloc[3] * 100
ax_d.axhline(3.55, color=ACCENT, linestyle='--', linewidth=1)
ax_d.text(max_count_d * 0.35, 3.45, f'Top 4 References = {top4_prop:.1f}% of Data', color=ACCENT, fontweight='bold', fontsize=10)
ax_d.set_xlim(0, max_count_d * 1.55)
sns.despine(ax=ax_d)


# --- Panel E: Data Completeness & Chain Pairing ---
"""
  single:  88.6%
    both:  11.4% (cdr3 only 5.8)
    full:   5.6%
    beta:  68.3%
   alpha:  20.2%
   y 21
  single:  88.2%
    both:  11.8%
    full:  11.4%
    beta:  55.3%
   alpha:  32.7%

    vdjdb
   BOTH    0.462370
    TRB    0.381464
    TRA    0.156166

"""

ax_e = axes[2, 1]
categories_e = [#'',',',',',',',
    'Complete Info (46.2%)\n(V, J & CDR3 pair)',
    'Paired CDR3 Only (0.0%)\n(Missing V or J)',
    'Alpha Only\n(15.6%)',
    'Beta Only\n(38.1%)',
]
proportions_e = [46.2, 0.0, 15.6, 38.1]
colors_panel_e = [GREEN_DARK, GREEN_MID, LIGHT_GREY, DARK_GREY]

wedges_e, texts_e, autotexts_e = ax_e.pie(
    proportions_e,
    labels=categories_e,
    autopct='%1.1f%%',
    startangle=120,
    colors=colors_panel_e,
    wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2),
    pctdistance=0.72,
)

for t in texts_e:
    t.set_fontsize(12)
    t.set_fontweight('bold')
for at in autotexts_e:
    at.set_fontsize(12)
    at.set_color('white')
    at.set_fontweight('bold')
autotexts_e[2].set_color('#333333')  # Dark text for incomplete grey wedge

ax_e.set_title('F. IEDB Data Completeness & Chain Pairing', fontsize=12, fontweight='bold', pad=5)




# --- Panel F: Publication Year Distribution ---
ax_f = axes[2, 0]
ref_year = pd.read_csv('vdjdb/ref_year.csv')

# Sort to make the pie chart look cleaner
ref_year = ref_year.sort_values('pct', ascending=False)

labels_f = ref_year['year'].astype(int).astype(str).tolist()
# Multiply by 100 so matplotlib calculates them correctly as 100% total
proportions_f = (ref_year['pct'] * 100).tolist()

colors_f = sns.color_palette('colorblind', len(labels_f))

wedges_f, texts_f, autotexts_f = ax_f.pie(
    proportions_f,
    labels=labels_f,
    autopct='%1.1f%%',
    startangle=140,
    colors=colors_f,
    wedgeprops=dict(width=0.50, edgecolor='white', linewidth=1),
    pctdistance=0.78,
)

# Hide labels for tiny slices to avoid text overlap
for t, at, p in zip(texts_f, autotexts_f, proportions_f):
    if p < 1.5:
        t.set_text('')
        at.set_text('')
    else:
        t.set_fontsize(12)
        t.set_fontweight('bold')
        at.set_fontsize(12)
        at.set_color('white')
        at.set_fontweight('bold')

ax_f.set_title('E. References by Year', fontsize=12, fontweight='bold', pad=5)


plt.tight_layout()
plt.savefig('vdjdb/iedb_data_skewness.png', dpi=300, bbox_inches='tight')
plt.savefig('vdjdb/iedb_data_skewness.pdf', bbox_inches='tight')
