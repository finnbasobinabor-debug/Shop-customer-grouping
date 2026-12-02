# Shop Customer Grouping

A machine learning group project that segments shop customers with K-Means clustering, so a shop owner can target each group with the right offers.

## Dataset
Mall Customers dataset (200 customers, 5 columns: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)).
Source: https://www.kaggle.com/vjchoudhary7/customer-segmentation-tutorial-in-python

## Files
- `shop_customer_segmentation.py` - full pipeline (preprocessing, model selection, training, evaluation, interpretation, prediction)
- `Mall_Customers.csv` - the dataset
- `*.ipynb` - the Colab notebook with outputs and plots

## Method
1. **Preprocessing:** check missing values and duplicates, encode gender, scale Age, Income and Spending Score with StandardScaler.
2. **Choosing k:** elbow method and silhouette score for k = 2 to 10 (k = 6 had the best silhouette).
3. **Model:** K-Means (`n_init=10`, `random_state=42`).
4. **Evaluation:** Silhouette, Davies-Bouldin and Calinski-Harabasz scores, plus a comparison with Hierarchical clustering and DBSCAN.

## Results
| Metric | Value |
|---|---|
| Silhouette score | 0.428 |
| Davies-Bouldin index | 0.825 |
| Calinski-Harabasz score | 135.1 |
| Hierarchical silhouette | 0.42 |
| DBSCAN silhouette | 0.273 |

K-Means scored highest, so it was selected as the final model.

## Customer segments
| Segment | Customers | Avg age | Income (k$) | Spend score | Suggested action |
|---|---|---|---|---|---|
| VIP shoppers | 39 | 32.7 | 86.5 | 82.1 | Reward and retain |
| Wealthy savers | 33 | 41.9 | 88.9 | 17.0 | Target with promotions |
| Young big spenders | 23 | 25.0 | 25.3 | 77.6 | Loyalty offers |
| Budget-conscious | 21 | 45.5 | 26.3 | 19.4 | Discount deals |
| Young average shoppers | 39 | 26.8 | 57.1 | 48.1 | Grow with offers |
| Older average shoppers | 45 | 56.3 | 54.3 | 49.1 | Keep satisfied |

## How to run
1. Open the notebook in Google Colab, or run the `.py` file in Python 3.
2. Place `Mall_Customers.csv` in the same folder (in Colab, upload it first).
3. Run the cells in order.

Requirements: pandas, numpy, matplotlib, seaborn, scikit-learn.

## Team roles
Presenter, Developers, Requirements gathering, Dataset collection, Data preprocessing, Algorithm selection, Model testing and evaluation, Documentation and report writing.

## AI assistance
AI tools (Claude by Anthropic) were used to help write and debug the code and to draft this README. The team ran the code and reviewed the results.
