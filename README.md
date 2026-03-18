# M25CSA022_CSL7110_Assignment_3

## Overview
This assignment implements and evaluates multiple recommender system techniques using the MovieLens dataset. The notebook covers content-based filtering, collaborative filtering, matrix factorization, hybrid models, deep learning approaches, reinforcement learning, and explainability methods.

---

## Dataset
We use the MovieLens (ml-latest-small) dataset, which includes:
- movies.csv (movie metadata and genres)
- ratings.csv (user ratings)

The dataset is automatically downloaded within the notebook.

---

## Tasks Covered
The notebook includes the following tasks:

1. Content-Based Filtering (TF-IDF)
2. User Profile-Based Recommendations
3. User-Based Collaborative Filtering
4. Item-Based Collaborative Filtering
5. Matrix Factorization (SVD)
6. SVD using Surprise Library
7. Hybrid Recommendation Model
8. Neural Network-Based Recommender
9. Reinforcement Learning (MAB + Q-Learning)
10. Feature-Based Explainability (SHAP)
11. Neighborhood-Based Explainability
12. Model-Agnostic Explainability (LIME)

---

## Requirements

### Python Version
- Python 3.8 or higher

### Required Libraries
Install all dependencies using:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
pip install scikit-surprise
pip install tensorflow
pip install shap lime
```

---

## How to Run the Notebook

### Option 1: Google Colab (Recommended)

1. Upload the notebook to Google Colab
2. Run all cells sequentially
3. The dataset will be downloaded automatically
4. No additional setup is required

---

### Option 2: Local Machine

1. Download or clone the project
2. Install the required dependencies
3. Open Jupyter Notebook:

```bash
jupyter notebook
```

4. Open the `.ipynb` file
5. Run all cells from top to bottom

---

## Key Outputs

The notebook produces:

- Top-N movie recommendations for users
- Evaluation metrics:
  - RMSE
  - Precision@K
  - Recall@K
- Comparison across multiple models
- Reinforcement learning exploration vs exploitation analysis
- Explainability outputs using:
  - SHAP (feature contributions)
  - LIME (local explanations)
  - k-NN (neighborhood-based explanations)

---

## Notes

- Some models (especially Item-CF and RL) may take longer to run
- GPU acceleration (Colab) is recommended for neural network training
- Results may vary slightly due to randomness in training

---

## Conclusion

This assignment demonstrates:
- Differences between content-based and collaborative filtering methods
- Benefits of matrix factorization techniques
- Trade-offs between accuracy and diversity in recommendations
- Importance of explainability in understanding model behavior
- Role of reinforcement learning in long-term engagement

---

## Author

Name: Prapti Halder  
Course: CSL7110 - Machine Learning with Big Data
