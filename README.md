# RB-ELSAD Construction Codebase
This repository contains the complete source code for constructing RB-ELSAD (Rice Breeding Entity-Literature Semantic Association Dataset).

## Project Name: Source Code for Constructing RB-ELSAD
## Dataset URL: https://doi.org/10.5281/zenodo.18254039
## Authors: Ma Weilu, Xian Guojian, Lin Qiao, Hu Zhijie, Li Ruiting, Huang Yongwen
## Contact: 18553295196@163.com
## Release Date: 2026-01-16

## Project Introduction
The core objective of this project is to utilize the Multi-Pathway Hybrid Retrieval and Supervised Discrimination framework to bridge the "semantic gap" between structured entities and unstructured literature in the field of rice breeding.
Key functions include:
1.  **Graph Initialization**: Construct the domain layer based on NebulaGraph.
2.  **Data Acquisition**: Aggregate literature metadata from Solr and MySQL.
3.  **Entity Linking**: Multi-pathway retrieval fusing FlashText (Rule-based), Elasticsearch (Index-based), and SBERT (Vector-based).
4.  **Model Training**: Association discrimination using LightGBM and precision-oriented dynamic thresholding.
5.  **Quality Validation**: Consistency and incremental validation based on authoritative databases like FunRiceGenes.

## Directory Structure
RB-ELSAD_Codebase/
├── Graph_Setup/             # Graph Database Initialization
│   ├── gen_nebula_schema.py # Generate nGQL Schema
│   └── nebula_import.py     # Data import script
├── Data_Acquisition/        # Data Acquisition
│   └── fetch_papers.py      # Literature metadata aggregation script
├── Entity_Linking/          # Core Algorithm: Entity Linking
│   ├── prepare_entities.py  # Entity cleaning and extraction
│   └── match_main.py        # the Multi-Pathway Hybrid Retrieval and Supervised Discrimination framework main program
├── Model_Training/          # Model Training
│   └── train_lightgbm.py    # LightGBM training and threshold optimization
├── Validation/              # Validation & Evaluation
│   └── validate_frg.py      # Validation script based on FunRiceGenes
├── requirements.txt         # List of dependencies
├── LICENSE                  # MIT License
└── README.md                # Project documentation

## Prerequisites
Python 3.8+
NebulaGraph v3.x
Elasticsearch 8.x

## Installation
pip install -r requirements.txt

## Usage Pipeline
1.  **Data Preparation**: Before running the code, create a data/ folder in the project root directory and place the raw data files (nodes.csv, relationships.csv from RB_ELSAD_Dataset_v1.0) into it. The scripts will automatically detect relative paths.
2.  **Graph Environment Setup**: Initialize graph space structure and import base data.
Note: Please configure your NebulaGraph connection information (IP/Port/Password) in the script first.
# Generate schema creation statements
    python Graph_Setup/gen_nebula_schema.py
# Execute import
    python Graph_Setup/nebula_import.py
3.  **Data Acquisition**: Aggregate paper metadata from data sources.
    python Data_Acquisition/fetch_papers.py
4.  **Entity Linking**: Execute the first stage of the Multi-Pathway Hybrid Retrieval and Supervised Discrimination framework: Multi-pathway Retrieval.
# (1) Extract entities for matching
    python Entity_Linking/prepare_entities.py
# (2) Execute hybrid matching (FlashText + ES + SBERT)
# Output results will be saved in the data/candidates/ directory
    python Entity_Linking/match_main.py
5.  **Model Training & Filtering**: Execute the second and third stages of the framework: Feature Extraction and Supervised Discrimination.
This script will automatically perform 5-fold cross-validation and calculate the Optimal Threshold.
    python Model_Training/train_lightgbm.py
6.  **Validation**: Run the validation script to reproduce the technical validation results presented in the paper.
    python Validation/validate_frg.py

## Configuration
To protect privacy, database connection information (Host, Password, etc.) in the code has been set to default values or configured to read from environment variables. Before running, please ensure you check the following files and fill in your actual environment configuration.

## Citation
If you use this codebase or the generated dataset, please cite our paper/dataset:
https://doi.org/10.5281/zenodo.18254039

## License
This project is licensed under the MIT License. See the LICENSE file for details.