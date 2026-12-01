"""
===============================================================================
Title:      Figure 1C
Outline:    Double horizontal (stacked) barplot of the number of interactions
            and proteins per protein family.
Author:     Alejandro Sánchez Cano
Date:       01/12/2026
===============================================================================
"""

# Built-in modules
import json
from collections import defaultdict, Counter

# Third-party modules
import pandas as pd
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Custom modules
from misc import paths
from misc import style
from misc import config
from misc.logger import logger
from cluster.domtblout import Domtblout
from cluster.domain_architecture import DomainArchitecture
logger.info('Importing modules completed')

NFAMS = 24

###############################################################################
#######                           LOAD DATA                             #######
###############################################################################

# Load HMMER results
json_file = paths.CLUSTER / 'accession2architecture.json'
with open(json_file, 'r') as handle:
    accession2architecture = json.load(handle)

# Load clustering results
json_file = paths.CLUSTER / 'accession2representative.json'
with open(json_file, 'r') as handle:
    accession2representative = json.load(handle)

# Invert mapping: representative -> accessions
representative2accessions = defaultdict(list)
for accession, representative in accession2representative.items():
    representative = DomainArchitecture(representative)
    representative2accessions[representative].append(accession)

# Load interactions
file_path = paths.CLUSTER / 'interactions.txt'
df = pd.read_csv(file_path, sep='\t')

###############################################################################
#######                         ARRANGE DATA                            #######
###############################################################################

# Initialize
data = {
    'Accession A': [],
    'Accession B': [],

    'Architecture A': [],
    'Architecture B': [],

    'Representative A': [],
    'Representative B': [],

    'Intra/Inter': [],
}

# Build master dataframe
iterator = tqdm(
    df.itertuples(index=False, name=None),
    total=len(df),
    desc='Processing interactions'
)
for row in iterator:
    # Extract accessions
    accession_a = row[0]
    accession_b = row[1]
    # Convert to architectures
    architecture_a = DomainArchitecture(accession2architecture[accession_a])
    architecture_b = DomainArchitecture(accession2architecture[accession_b])
    architecture_a = architecture_a.prettify()
    architecture_b = architecture_b.prettify()
    # Convert to representatives
    representative_a = DomainArchitecture(accession2representative[accession_a])
    representative_b = DomainArchitecture(accession2representative[accession_b])
    representative_a = representative_a.prettify()
    representative_b = representative_b.prettify()
    # Determine if intra- or inter-family
    if representative_a == representative_b:
        intra_inter = 'Intra-family'
    else:
        intra_inter = 'Inter-family'
    # Add data
    data['Accession A'].append(accession_a)
    data['Accession B'].append(accession_b)
    data['Architecture A'].append(architecture_a)
    data['Architecture B'].append(architecture_b)
    data['Representative A'].append(representative_a)
    data['Representative B'].append(representative_b)
    data['Intra/Inter'].append(intra_inter)

df = pd.DataFrame(data) 

# Distribution of protein domain architectures per representative
protein_architectures = defaultdict(list)
for representative, accessions in tqdm(representative2accessions.items()):
    representative = representative.prettify()
    for accession in accessions:
        architecture = accession2architecture[accession]
        architecture = [ 
            sorted(group)
            for group in architecture
        ]
        architecture = DomainArchitecture(architecture).prettify()
        protein_architectures[representative].append(architecture)

# Distribution of interaction domain architectures per representative
interaction_architectures = defaultdict(list)
for row in tqdm(df.itertuples(), total=len(df)):
    # Allow access to columns by name
        row = dict(zip(df.columns, row[1:]))
        # Group interactions by family
        # Intra-family interactions only count once!
        if row['Intra/Inter'] == 'Inter-family':
            interaction_architectures[row['Representative A']].append(row['Architecture A'])
            interaction_architectures[row['Representative B']].append(row['Architecture B'])
        else:
            interaction_architectures[row['Representative A']].append(row['Architecture A'])

# Sort by abundance of interactions
interaction_architectures = dict(
    sorted(
        interaction_architectures.items(),
        key= lambda x: len(x[1]),
        reverse=True
    )
)    

###############################################################################
#######                         PLOT DATA                               #######
###############################################################################

# Subplots
fig, (ax1, ax2, ax3) = plt.subplots(
    ncols=3,
    sharey=True,
    figsize=(8, 8),
    gridspec_kw={'width_ratios': [1, 0, 1]}
)

# Colors
def get_color(architecture):
    if architecture == 'Actin':
        return 'silver'
    doms = architecture.count('|')
    palette = ['#F5D6C6', '#E89B82', '#B95755'] # red
    #palette = ['#DCE9F2', '#82A9C3', '#315A78'] # blue
    #palette = ['#E9D4D0', '#A16F8D', '#2D223A'] # purple
    return palette[doms % len(palette)]


# Names
architecture2name = {
    'Actin': 'HSP70',
    'PK_Tyr_Ser-Thr, Pkinase': ' Kinase',
    'Arf, Roc, Ras': 'GTPase',
    '7tm_1': 'GPCR',
    'Sugar_tr, MFS_1': 'Transporter',
    'RRM_1': 'RRM',
    'Cpn60_TCP1': 'Chaperonin',
    '14-3-3': '14-3-3',
    'bZIP_2, bZIP_1': 'bZIP',
    'DEAD | Helicase_C': 'Helicase',
    'Homeodomain': 'Homeodomain',
    'RRM_1 | RRM_1': 'RRM',
    'Tubulin | Tubulin_C': 'Tubulin',
    'KR, adh_short, adh_short_C2': 'SDR',
    'UQ_con': 'E2 enzyme',
    'Thioredoxin': 'Thioredoxin',
    'Histone, CBFD_NFYB_HMF': 'Histone',
    'HLH': 'HLH',
    'LSM': 'LSM',
    'Aminotran_1_2': 'Aminotransferase',
    'zf-C3HC4_3': 'Zinc finger',
    'Methyltransf_16': 'Methyltransferase',
    'EF-hand_7': 'EF-hand',
    'Mito_carr | Mito_carr | Mito_carr': 'Mitochondrial carrier',
}

# Stacked barplot
for idx in range(NFAMS - 1, -1, -1):

    # Select representative
    representative = list(interaction_architectures.keys())[idx]
    
    # Count architectures (per protein)
    protein_counter = Counter(protein_architectures[representative])
    protein_counter = dict(sorted(
        protein_counter.items(),
        key=lambda x: x[1],
        reverse=True
    ))

    # Count architectures (per interaction)
    interaction_counter = Counter(interaction_architectures[representative])
    interaction_counter = dict(sorted(
        interaction_counter.items(),
        key=lambda x: x[1],
        reverse=True
    ))

    # Handle 'Actin'
    if representative == 'Actin':
        value = protein_counter.pop('Actin')
        protein_counter['Actin'] = value
        value = interaction_counter.pop('Actin')
        interaction_counter['Actin'] = value

    # Initial point for bar
    initial_ax1 = 0
    initial_ax3 = 0

    # Stacked left barplot
    for architecture, value in interaction_counter.items():

        # Plot bar
        ax1.barh(
            representative,
            value,
            left=initial_ax1,
            height=0.6,
            color=get_color(architecture),
            edgecolor=get_color(architecture),
            linewidth=0.5
        )

        # Reposition next bar
        initial_ax1 += value

    # Stacked right barplot
    for architecture, value in protein_counter.items():

        # Plot bar
        ax3.barh(
            representative,
            value,
            left=initial_ax3,
            height=0.6,
            color=get_color(architecture),
            edgecolor=get_color(architecture),
            linewidth=0.5
        )

        # Reposition next bar
        initial_ax3 += value

# Middle labels
ax2.set_xlim(0, 1)
for idx in range(NFAMS):
    label = list(interaction_architectures.keys())[NFAMS - 1 - idx]
    label = architecture2name.get(label, label)
    ax2.text(0.5, idx, label, ha='center', va='center', fontsize=10)

# Legend
legend_elements = [
    Patch(facecolor=get_color(''), label='1'),
    Patch(facecolor=get_color('|'), label='2'),
    Patch(facecolor=get_color('||'), label='3')
]
ax1.legend(
    handles=legend_elements,
    title='Number of domains',
    loc='lower left',
    bbox_to_anchor=(0, 0.020)
)

# Turn off axes
ax2.axis('off')

# Horizontal line
ax1.axhline(
    y=NFAMS - 4.5, 
    color='black', 
    linewidth=1, 
    linestyle='-'
)
ax3.axhline(
    y=NFAMS - 4.5, 
    color='black', 
    linewidth=1, 
    linestyle='-'
)

# Invert x-axis for left plot
ax1.invert_xaxis()

# Remove extra space
ax1.margins(y=0.03)
ax3.margins(y=0.03)

# Ticks
ax1.tick_params(axis='y', direction='out')
ax1.yaxis.tick_right()
ax1.set_yticklabels([])
ax3.tick_params(axis='y', direction='out')
ax3.set_yticklabels([])

# Titles
ax1.set_title('Number of interactions', fontsize=12)
ax2.set_title('Protein families', fontsize=12)
ax3.set_title('Number of proteins', fontsize=12)

plt.tight_layout()
plt.savefig(paths.PLOTS / '1C.svg')