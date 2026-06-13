import pandas as pd

# Load files
isolates = pd.read_csv("isolates (1).tsv", sep="\t")
asts = pd.read_csv("asts (1).tsv", sep="\t")

# Rename columns to make merging easier
isolates = isolates.rename(columns={
    "#Organism group": "organism_group",
    "BioSample": "biosample",
    "Isolate": "isolate",
    "Location": "location",
    "Isolation source": "isolation_source",
    "Isolation type": "isolation_type",
    "SNP cluster": "snp_cluster",
    "AMR genotypes": "amr_genotypes"
})

asts = asts.rename(columns={
    "#BioSample": "biosample",
    "Organism group": "organism_group_ast",
    "Scientific name": "scientific_name",
    "Isolate": "isolate_ast",
    "Antibiotic": "antibiotic",
    "Resistance phenotype": "resistance_phenotype"
})

# Keep ciprofloxacin only
asts = asts[asts["antibiotic"].str.lower() == "ciprofloxacin"]

# Drop duplicate AST rows by BioSample
# In your file, a few BioSamples have repeated AST tests, but no conflicting labels.
asts = asts.drop_duplicates(subset=["biosample", "antibiotic", "resistance_phenotype"])

# Merge AST labels with isolate genotype/metadata
df = asts.merge(
    isolates,
    on="biosample",
    how="inner"
)

# Keep E. coli / Shigella group for first task
df = df[df["organism_group_ast"] == "E.coli and Shigella"].copy()

# Keep only resistant/susceptible
df = df[df["resistance_phenotype"].isin(["resistant", "susceptible"])].copy()

# Create binary target
df["ciprofloxacin_resistant"] = df["resistance_phenotype"].map({
    "resistant": 1,
    "susceptible": 0
})

# Save merged file
df.to_csv("ecoli_ciprofloxacin_merged.csv", index=False)

print(df.shape)
print(df["ciprofloxacin_resistant"].value_counts())