```markdown
# FraudLens: Anomaly Detection Through Transaction Graph Embeddings

## Overview

FraudLens is a project focused on credit card fraud detection. It aims to predict fraudulent credit card transactions by identifying anomalous spending patterns using graph neural networks on transaction data. By representing transaction relationships as a graph and leveraging graph embeddings, FraudLens can uncover complex patterns indicative of fraudulent activity that traditional methods might miss.

## How to Run

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd FraudLens
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the main script:**
    ```bash
    python main.py
    ```

## Example Output

After running `main.py`, the script will output the model's performance metrics on a test dataset. This typically includes metrics like accuracy, precision, recall, F1-score, and AUC-ROC.  You can expect to see output similar to this:

```
Accuracy: 0.985
Precision: 0.85
Recall: 0.92
F1-Score: 0.88
AUC-ROC: 0.99
```

The script may also save the trained model and/or visualizations of the graph embeddings for further analysis.  Details about specific file outputs will be printed during the execution of `main.py`.
```