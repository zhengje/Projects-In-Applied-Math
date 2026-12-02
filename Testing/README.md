Steam Hybrid Recommender System

A hybrid Steam game recommender system combining four models—KNN, Cosine Similarity, Implicit Matrix Factorization (ALS), and LightGCN (GNN)—using Reciprocal Rank Fusion (RRF) and Jaccard weighting.

1. Files Overview

Core Models & Fusion

Combined4Models.py: Runs all four models on sample seed games, computes Jaccard similarity matrices, and compares Inverse Jaccard vs. Balanced Consensus RRF rankings.

FinalKNNMethod.py: Content-based Euclidean KNN using TF-IDF game tags/genres and normalized ratings, reviews, and price.

FinalSimilarityMatrixMethod.py: Content-based Cosine Similarity Matrix model.

FinalIMFMethod.py: Collaborative filtering using Implicit ALS Matrix Factorization.

FinalGNNMethod.py: 3-hop LightGCN model trained with BPR loss on the user–game interaction graph.

Evaluation & Plotting Scripts

JaccardTest.py: Runs an 80/20 train/test split evaluation across 1,000 users (australian_users_items_filtered.csv), comparing HitRate@10, Precision@10, Recall@10, and NDCG@10.

JaccardTestRRFK.py: Runs a sensitivity sweep over rrf_k values ([5, 10, 20, 30, 60]) comparing Balanced vs. Inverse Jaccard weighting.

JaccardTestNumGames.py: Evaluates performance across different minimum user library sizes (min_user_games = [10, 20, 30, 40, 50]).

plot_results.py & plot_results2.py: Generates PNG charts from the rrf_k and min_user_games benchmark results.

Data Preprocessing

australian_user_items.py: Cleans australian_users_items.json and matches titles to Data_Objective.csv to produce australian_users_items_filtered.csv.

Required Data & Pretrained Files

Place these in the same root directory as the Python scripts:

Data_Objective.csv: Game metadata catalog (app_id, title, tags, genres, ratings, reviews, price).

australian_users_items_filtered.csv: Filtered user interaction test set (needed for JaccardTest*.py scripts).

Pretrained Models (included so you don't need to retrain):

implicit_mf_model.pkl

gnn_recommender.pt, gnn_mappings.pkl, gnn_cached_embs.pt

Data_Subjective.csv: Raw user–game interaction data (only needed if retraining IMF or GNN from scratch).

2. Quick Setup

Install the required Python packages (Python 3.9–3.11):

pip install numpy pandas scipy scikit-learn implicit torch torch-geometric matplotlib tqdm


3. How to Run

Make sure all .py scripts, CSV datasets, and pretrained .pkl/.pt files are in the same folder, then run any of the following:

Generate Sample Recommendations & Jaccard Matrices:

python Combined4Models.py


Run 80/20 User Benchmark (HitRate, Precision, Recall, NDCG):

python JaccardTest.py


Run Parameter & Scaling Sweeps:

python JaccardTestRRFK.py
python JaccardTestNumGames.py


Generate  Plots:

python plot_results.py
python plot_results2.py


4. Changing Test Games or Parameters

To test different seed games or fusion settings in Combined4Models.py, edit the variables near the top of the file:

input_games = ["Slay the Spire", "Hades", "Into the Breach"]
CANDIDATES_PER_MODEL = 100
FINAL_TOP_N = 10
RRF_K = 60
JACCARD_ALPHA = 0.20
