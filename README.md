# Credit Risk Scoring

This project provides an analysis and scoring model for credit risk using the UCI Credit Card dataset.

## Project Structure

- `credit_scoring_analysis.py`: Main Python script for data analysis, preprocessing, modeling, and evaluation.
- `requirements.txt`: List of Python dependencies required to run the project.
- `data/UCI_Credit_Card.csv`: Dataset used for credit risk analysis. This is the UCI Credit Card dataset, which contains information about credit card clients and their default payments.
- `.gitignore`: Standard Python and environment ignores.

## Dataset

The dataset (`UCI_Credit_Card.csv`) contains the following information:
- Demographic features (e.g., age, gender, education, marital status)
- Credit history and payment records
- Bill statements and payment amounts
- Default payment status (target variable)

## Getting Started

1. **Clone the repository**
2. **Create a virtual environment** (already set up as `.venv`):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the analysis**:
   ```bash
   `python credit_scoring_analysis.py`
   ```

## Requirements

All required packages are listed in `requirements.txt`.

## Usage

Modify or extend `credit_scoring_analysis.py` to:
- Explore the dataset
- Preprocess data
- Train and evaluate credit risk models
- Visualize results

## License

This project is for educational and research purposes.
