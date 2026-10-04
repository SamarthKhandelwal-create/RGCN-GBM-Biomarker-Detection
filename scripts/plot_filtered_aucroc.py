import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from src.training.biomarker_labels import load_node_labels
from src.training.train_baselines import load_graph, build_node_matrix, HierarchicalNNClassifier


def oof_scores(model_name, X_all, labels, folds_idx, seed=42):
    y_true_all, y_score_all = [], []
    for train_idx, test_idx in folds_idx:
        X_train, y_train = X_all[train_idx], labels[train_idx]
        X_test, y_test = X_all[test_idx], labels[test_idx]

        if model_name == 'Random Forest':
            model = RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=-1, random_state=seed)
        elif model_name == 'KNN':
            model = KNeighborsClassifier(n_neighbors=15, weights='distance', n_jobs=-1)
        elif model_name == 'Hierarchical NN':
            model = HierarchicalNNClassifier(input_dim=X_all.shape[1], epochs=80, seed=seed)
        else:
            raise ValueError(model_name)

        model.fit(X_train, y_train)
        y_score = model.predict_proba(X_test)[:, 1]
        y_true_all.append(y_test)
        y_score_all.append(y_score)

    return np.concatenate(y_true_all), np.concatenate(y_score_all)


def main():
    seed = 42
    folds = 10

    data = load_graph('results/hetero_graph_GBM.pt')
    labels, _ = load_node_labels()
    labels = labels.astype(int)
    num_nodes = len(labels)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    folds_idx = list(skf.split(np.arange(num_nodes), labels))

    X_all = build_node_matrix(data, include_structural=False, node2vec_emb=None)

    model_scores = {}
    # Produced by train_cnv_fusion_models.py and train_cross_validation.py --model {rgcn,gat,gcn}.
    saved_models = {
        'Late Fusion RGCN+RF': Path('results/cnv_fusion_results/late'),
        'RGCN': Path('results/cv_results_rgcn'),
        'GAT': Path('results/cv_results_gat'),
        'GCN': Path('results/cv_results_gcn'),
    }

    for name, p in saved_models.items():
        if not (p / 'all_fold_scores.npy').exists():
            raise FileNotFoundError(f"Missing OOF scores for {name}: {p}")
        model_scores[name] = (np.load(p / 'all_fold_labels.npy'), np.load(p / 'all_fold_scores.npy'))

    for name in ['Random Forest', 'KNN', 'Hierarchical NN']:
        model_scores[name] = oof_scores(name, X_all, labels, folds_idx, seed)

    curves = []
    for name, (y, s) in model_scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        curves.append((name, name, fpr, tpr, float(auc(fpr, tpr))))
    curves.sort(key=lambda x: x[4], reverse=True)

    outdir = Path('results/publication_figures')
    outdir.mkdir(parents=True, exist_ok=True)
    out_png = outdir / 'final_aucroc_filtered_models.png'
    out_pdf = outdir / 'final_aucroc_filtered_models.pdf'
    out_csv = outdir / 'final_aucroc_filtered_models.csv'

    plt.figure(figsize=(11.6, 8.4))
    for name, display_name, fpr, tpr, a in curves:
        if name == 'Late Fusion RGCN+RF':
            plt.plot(fpr, tpr, lw=4.2, color='#d62728', label=f'{display_name} (AUC={a:.3f})', zorder=8)
        else:
            plt.plot(fpr, tpr, lw=2.4, alpha=0.95, label=f'{display_name} (AUC={a:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1.2, alpha=0.6, label='Random Classifier')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('AUC-ROC Curves: Selected Models')
    plt.grid(alpha=0.22)
    plt.legend(loc='lower right', fontsize=10, frameon=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    pd.DataFrame([{'model': dn, 'auc_roc': a} for _, dn, _, _, a in curves]).to_csv(out_csv, index=False)

    print('Saved:', out_png)
    print('Saved:', out_pdf)
    print('Saved:', out_csv)
    print('Models included:', ', '.join([c[1] for c in curves]))


if __name__ == '__main__':
    main()
