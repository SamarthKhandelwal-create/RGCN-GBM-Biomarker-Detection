"""
Fetch real miRNA-target interactions from ENCORI (starBase) API.
ENCORI provides experimentally validated ceRNA interactions.

API Documentation: http://starbase.sysu.edu.cn/
"""
import pandas as pd
from pathlib import Path
import os
import json
from typing import List, Dict, Optional
import urllib.request
import urllib.error

from src.utils.ids import normalize_id

RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULTS_DIR / "encori_interactions.csv"

def fetch_encori_mirna_targets(mirna_list: List[str], timeout=10) -> pd.DataFrame:
    """
    Fetch miRNA-target interactions from ENCORI API.
    
    Args:
        mirna_list: List of miRNA names (e.g., ['hsa-miR-21', 'hsa-miR-155'])
        timeout: Request timeout in seconds
    
    Returns:
        DataFrame with columns: mirna, gene_symbol, gene_ensembl, interaction_type, score
    """
    all_interactions = []
    
    # ENCORI API endpoint
    api_base = "http://starbase.sysu.edu.cn/api/ceRNAInteraction/"
    
    for mirna in mirna_list:
        try:
            print(f"[ENCORI] Fetching targets for {mirna}...")
            
            # Query format: http://starbase.sysu.edu.cn/api/ceRNAInteraction/?mirna=hsa-miR-21&mRNA=all
            url = f"{api_base}?mirna={mirna}&mRNA=all"
            
            with urllib.request.urlopen(url, timeout=timeout) as response:
                data = json.loads(response.read().decode('utf-8'))
                
                if isinstance(data, dict) and 'data' in data:
                    targets = data['data']
                elif isinstance(data, list):
                    targets = data
                else:
                    targets = []
                
                for target in targets:
                    # Parse response (ENCORI format)
                    gene_symbol = target.get('geneName') or target.get('symbol') or target.get('target')
                    gene_ensembl = target.get('geneID') or target.get('ensembl_id')
                    score = target.get('score') or target.get('clipNum') or 0.8  # Default high confidence
                    interaction_type = target.get('interactionType') or 'miRNA-mRNA'
                    
                    if gene_symbol:
                        all_interactions.append({
                            'mirna': mirna,
                            'gene_symbol': str(gene_symbol),
                            'gene_ensembl': str(gene_ensembl) if gene_ensembl else '',
                            'interaction_type': str(interaction_type),
                            'score': float(score) if isinstance(score, (int, float)) else 0.8,
                            'source': 'ENCORI'
                        })
        
        except urllib.error.URLError as e:
            print(f"[ENCORI] Warning: Failed to fetch {mirna}: {e}")
        except json.JSONDecodeError:
            print(f"[ENCORI] Warning: Invalid JSON response for {mirna}")
        except Exception as e:
            print(f"[ENCORI] Warning: Error fetching {mirna}: {e}")
    
    if all_interactions:
        df = pd.DataFrame(all_interactions)
        print(f"[ENCORI] Successfully fetched {len(df)} interactions")
        return df
    else:
        print("[ENCORI] No interactions fetched. API may be unavailable.")
        return pd.DataFrame(columns=['mirna', 'gene_symbol', 'gene_ensembl', 'interaction_type', 'score', 'source'])

def fetch_encori_from_actual_interactions(interactions_path: Path) -> pd.DataFrame:
    """
    Fetch ENCORI data for miRNAs that are already in the interactions file.
    This ensures we only query for miRNAs we know exist in our network.
    
    Args:
        interactions_path: Path to results/interactions.csv
    
    Returns:
        DataFrame with ENCORI interactions
    """
    if not interactions_path.exists():
        print(f"[ENCORI] Interactions file not found: {interactions_path}")
        return pd.DataFrame(columns=['mirna', 'gene_symbol', 'gene_ensembl', 'interaction_type', 'score', 'source'])
    
    # Load existing interactions and extract miRNAs
    interactions_df = pd.read_csv(interactions_path)
    col_a = 'gene_A' if 'gene_A' in interactions_df.columns else 'A'
    col_b = 'gene_B' if 'gene_B' in interactions_df.columns else 'B'
    
    all_ids = set(interactions_df[col_a].astype(str).str.strip()) | set(interactions_df[col_b].astype(str).str.strip())
    mirnas = [id for id in all_ids if 'mir' in str(id).lower() or 'let' in str(id).lower()]
    
    print(f"[ENCORI] Found {len(mirnas)} miRNAs in interactions file")
    print(f"[ENCORI] Querying ENCORI API for targets...")
    
    # Fetch ENCORI data
    encori_df = fetch_encori_mirna_targets(mirnas[:25])  # Limit to first 25 to avoid rate limiting
    
    return encori_df

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fetch ENCORI miRNA-target interactions")
    parser.add_argument('--output', type=str, default=str(OUTPUT_PATH), help='Output CSV path')
    args = parser.parse_args()

    output_path = Path(args.output)

    print("[ENCORI] Fetching from ENCORI API...")
    encori_df = fetch_encori_from_actual_interactions(RESULTS_DIR / "interactions.csv")

    # build_graph.py reads whatever is at OUTPUT_PATH into the graph, so an API
    # failure must leave no file rather than a hand-written substitute.
    if len(encori_df) == 0:
        raise SystemExit("[ENCORI] No interactions fetched from the API; nothing written.")

    encori_df.to_csv(output_path, index=False)
    print(f"[ENCORI] Saved {len(encori_df)} interactions to {output_path}")

if __name__ == '__main__':
    main()
