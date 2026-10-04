"""
Integrate TargetScan predictions and other external interaction databases.
Produces: results/targetscan_predictions.csv with miRNA->mRNA predictions and confidence scores.

Usage:
    python src/preprocessing/integrate_targetscan.py [--score-cutoff 0.5]
"""
import pandas as pd
from pathlib import Path
import os

from src.utils.ids import normalize_id

RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULTS_DIR / "targetscan_predictions.csv"

def fetch_targetscan_from_file(input_csv=None, score_cutoff=0.5):
    """
    Parse TargetScan predictions from a local CSV if provided.
    Expected format: miRNA, Gene, Score (or similar).
    
    If no file is provided, returns empty dataframe (user must provide TargetScan file).
    
    Args:
        input_csv: path to TargetScan CSV (default None)
        score_cutoff: minimum score to retain (0-1)
    
    Returns:
        pd.DataFrame with columns: mirna, gene_symbol, score, source
    """
    if input_csv is None:
        print("[integrate_targetscan] No input CSV provided. Skipping TargetScan fetch.")
        print("To use TargetScan, download from http://www.targetscan.org/ and provide CSV path.")
        return pd.DataFrame(columns=['mirna', 'gene_symbol', 'score', 'source'])
    
    input_path = Path(input_csv)
    if not input_path.exists():
        print(f"[integrate_targetscan] File not found: {input_csv}")
        return pd.DataFrame(columns=['mirna', 'gene_symbol', 'score', 'source'])
    
    try:
        df = pd.read_csv(input_path)
        print(f"[integrate_targetscan] Loaded {len(df)} raw predictions from {input_csv}")
        
        # Normalize column names (assume standard TargetScan format)
        # Typical: miRNA, Gene Symbol, Cumulative Score
        col_map = {
            'miRNA': 'mirna',
            'Gene Symbol': 'gene_symbol',
            'Cumulative Score': 'score',
            'score': 'score',
            'cumulative_score': 'score',
        }
        
        for old, new in col_map.items():
            if old in df.columns:
                df.rename(columns={old: new}, inplace=True)
        
        if 'mirna' not in df.columns or 'gene_symbol' not in df.columns or 'score' not in df.columns:
            print("[integrate_targetscan] ERROR: Expected columns (mirna, gene_symbol, score) not found.")
            print(f"Available columns: {list(df.columns)}")
            return pd.DataFrame(columns=['mirna', 'gene_symbol', 'score', 'source'])
        
        # Filter by score cutoff
        df = df[df['score'] >= score_cutoff]
        df['source'] = 'TargetScan'
        
        print(f"[integrate_targetscan] After filtering (score >= {score_cutoff}): {len(df)} predictions")
        return df[['mirna', 'gene_symbol', 'score', 'source']]
    
    except Exception as e:
        print(f"[integrate_targetscan] Error parsing {input_csv}: {e}")
        return pd.DataFrame(columns=['mirna', 'gene_symbol', 'score', 'source'])

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Integrate TargetScan predictions")
    parser.add_argument('--input', type=str, default=None, help='Path to TargetScan CSV')
    parser.add_argument('--score-cutoff', type=float, default=0.5, help='Minimum prediction score (0-1)')
    args = parser.parse_args()

    predictions_df = fetch_targetscan_from_file(args.input, args.score_cutoff)

    # No real predictions means no TargetScan edges: never write a placeholder file,
    # because build_graph.py reads whatever is at OUTPUT_PATH into the graph.
    if len(predictions_df) == 0:
        raise SystemExit(
            "[integrate_targetscan] No TargetScan predictions loaded; nothing written. "
            "Download predictions from https://www.targetscan.org/ and pass --input."
        )

    predictions_df.to_csv(OUTPUT_PATH, index=False)
    print(f"[integrate_targetscan] Saved {len(predictions_df)} predictions to {OUTPUT_PATH}")

if __name__ == '__main__':
    main()
