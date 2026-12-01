"""
===============================================================================
Title:      Figure 1B
Outline:    Distribution of Pfam hits per protein.
Author:     Alejandro Sánchez Cano
Date:       23/11/2026
===============================================================================
"""

# Third-party modules
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Custom modules
from misc import paths
from misc import style
from misc import config
from tool.fasta import Fasta
from misc.logger import logger
from cluster.domtblout import Domtblout
logger.info('Importing modules completed')

###############################################################################
#######                           LOAD DATA                             #######
###############################################################################

# Read the domtblout file
file_path = paths.CLUSTER / 'hmmscan.domtblout'
df = pd.read_csv(file_path, sep='\t')

# Read sequence file
fasta_path = paths.INTACT / config.INTACT_VERSION / 'sequences.fasta'
fasta = Fasta.from_file(fasta_path)

###############################################################################
#######                         ARRANGE DATA                            #######
###############################################################################

# Find missing queries
queries = [header.split()[0] for header in fasta.headers]
present_queries = df['query_name'].unique()
missing_queries = set(queries) - set(present_queries)
logger.info(f"Total number of queries: {len(set(queries))}")
logger.info(f"Number of queries present in the DataFrame: {len(present_queries)}")
logger.info(f"Number of queries missing in the DataFrame: {len(missing_queries)}")

# Add missing queries
query_counts = df.groupby('query_name').size()
query_counts = query_counts.reindex(
    query_counts.index.union(missing_queries),
    fill_value=0
)

###############################################################################
#######                         PLOT DATA                               #######
###############################################################################

# Distribution of PFAM hits per protein
plt.figure(figsize=(6, 4))
bins = np.arange(
    -0.5, 
    query_counts.max() + 1.5, 
    1
)
ax = sns.histplot(
    query_counts, 
    bins=bins,
    edgecolor='black',
)
ax.set_yscale("log")
plt.title('Distribution of Pfam hits per protein', fontsize=14)
plt.xlabel('Number of Pfam hits', fontsize=12)
plt.ylabel('Number of proteins', fontsize=12)
plt.tight_layout()
plt.savefig(paths.PLOTS / '1B.svg')