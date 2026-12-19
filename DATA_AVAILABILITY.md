# Data Availability and Provenance

## 1. Data Sources

This research uses data derived from publicly documented biomedical resources:

- **ClinVar:** Genetic variant information and associated clinical conditions. https://www.ncbi.nlm.nih.gov/clinvar/
- **Online Mendelian Inheritance in Man (OMIM):** Genetic disorder identifiers and disease-related information. https://www.omim.org/
- **Human Phenotype Ontology (HPO):** Standardized descriptions of phenotypic abnormalities associated with diseases. https://hpo.jax.org/

Users must comply with the applicable access, citation, and redistribution conditions of each resource.

## 2. Dataset Preparation

The experimental workflow constructs disease- and gene-associated phenotype representations from the source data.

The processed dataset was divided into training, validation, and test partitions.

| Partition | Number of records |
|---|---:|
| Training | 4,706 |
| Validation | 1,026 |
| Test | 865 |
| **Total** | **6,597** |

The partitioning procedure was designed to avoid overlap in disease-group identifiers between the training, validation, and test sets.

These records represent processed biomedical associations, not individual patient observations.

## 3. Rehabilitation Therapy Labels

Nine rehabilitation therapy categories were considered.

The therapy labels were assigned using predefined phenotype-based rules and keyword matching.

**These labels are computationally generated proxies, not independently verified clinical treatment recommendations or clinician-annotated ground truth.**

The labeling rules are implemented in the accompanying research code and should be examined when interpreting model performance.

## 4. Functional Assessment Features

Three functional features were included in certain experimental models:

- Memory score
- Balance score
- Reaction score

These values were simulated for computational experimentation.

They do not represent clinical measurements collected from patients.

## 5. Text Representations and Graph Construction

BioBERT was used to generate biomedical text embeddings.

Graph representations were constructed using combinations of semantic similarity, shared gene information, and condition relationships, depending on the experimental model.

The repository contains scripts describing the preprocessing, feature generation, graph construction, training, and evaluation procedures.

## 6. Data Redistribution

The complete source and processed datasets are not currently distributed through this repository.

In particular, OMIM-derived material may be subject to access and redistribution restrictions. Source data should be obtained from the respective providers under their applicable terms.

Permissible derived data, identifiers, and reconstruction instructions may be released separately after a licensing and disclosure review.

## 7. Code Availability

Research source code is available at:

https://github.com/vandanamonappa07/knowledge-guided-gat-rehabilitation

The repository currently provides Python scripts and dependency information. Complete reproducibility also requires access to the appropriate source data, environment specifications, and preprocessing configurations.

## 8. Intended Use and Limitations

This dataset and associated code support exploratory computational research.

The framework has not been independently validated using patient-level rehabilitation outcomes and must not be used to make clinical treatment decisions.
