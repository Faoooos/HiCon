# HiCon: Hierarchy-Aware Contrastive Learning for Multi-Class Tabular Data

Official implementation of **HiCon**, a backbone-agnostic, hierarchy-aware contrastive
learning framework for multi-class tabular classification.

HiCon automatically discovers a **two-level latent hierarchy** (intra-class sub-modes
$\to$ classes $\to$ macro-clusters) and exploits it in both representation learning and
decision-boundary optimization. It integrates four coupled components on the unit
hypersphere:

1. Dynamic Optimal Transport (OT) clustering: multi-prototype class modeling with  Sinkhorn-Knopp transport, producing a row-normalized Topological Overlap Matrix (TOM);
2. Hierarchical Supervised Contrastive Learning (H-SupCon): dynamic positive pull and TOM-attenuated, mean-preserving negative push;
3. Scale-invariant cosine classifier with cluster-aware adaptive margins;
4. Homoscedastic uncertainty weighting for end-to-end joint optimization.

Because it operates purely in the latent space, HiCon is a plug-and-play module for any tabular backbone; this repository provides the MLP and ResNet backbones used in the paper's main experiments.
