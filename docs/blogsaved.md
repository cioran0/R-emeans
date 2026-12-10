
Swann Bessa
Blog post
Playground
Video
Paper

Code
Release
Balanced
Balanced playground
e-means
Meta FAIR École nationale des ponts et chaussées
e-means: outperforming k-means in one-tenth the epochs

We are excited to open-source e-means: a modern, robust k-means algorithm developed at Meta FAIR. A replacement of Lloyd's algorithm, e-means delivers a ~10× speedup in both epochs and wall-clock time while achieving lower loss.

Try e-means in your browser

[Paper] · [Code] · [Cite]

New e-means-balanced: lightning fast balanced clustering →

Use e-means with the latest Faiss version 1.16.1 →

Swann Bessa, Pierre-Emmanuel Mazaré, Gergely Szilvasy, Loïc Cabannes, Hugo Touvron, David Picard, Matthijs Douze and Hervé Jégou
Lloyd (full batch)
Training MSE 0.02975 after 3 epochs
e-means (batch and step from the scaling laws)
Training MSE 0.02445
Training MSE
e-means
Lloyd
▶︎
epochs: 3.3

100,000 datapoints in 200 clusters, two wide Gaussians and three small ones, cut off at a box, on a light uniform background. Lloyd has 1 update against 97 per epoch for e-means.
An order of magnitude less epochs

Across a large range of scales and datasets, e-means reaches a test loss below Lloyd's at 25 epochs, in 1 to 2.6 epochs on 13 of 15 settings (two DINO settings do not reach it within 5 epochs). That is an estimated 17–32× wall-clock reduction on GPU against the state-of-the-art Lloyd implementation (Flash-KMeans[2]), and 8–12× on CPU against Faiss[1]. Speed and quality usually trade against each other in k-means, while e-means achieves both better speed and loss.
e-means against Lloyd’s k-means, in epochs and estimated CPU and GPU time
The k-means problem

Given a fixed dataset of n points X = {x1, ..., xn} ⊂ Rd and an integer k, the k-means problem is to find k centroids C = (c1, ..., ck) minimizing the mean squared distance between each point and its nearest centroid:
MSE(X,C)=1n∑i=1n∥xi−ca(i)∥2,a(i)=arg⁡min⁡j∈{1,…,k}∥xi−cj∥2
MSE(X,C)=n1​i=1∑n​∥xi​−ca(i)​∥2,a(i)=argj∈{1,…,k}min​∥xi​−cj​∥2

It's a static dataset, unlike codebook learning inside VQ-VAEs, where the distribution to cluster is constantly moving.
The e-means project

The goal of e-means is to provide a modern optimization rule for the k-means problem. We started this project from the following observations:

    k-means is one of the rare problems in machine learning where full-batch optimization is still widely used.
    Mini-batch k-means methods in the literature exist[3],[4],[5], but are mostly based on the MacQueen update rule, released in 1967.
    Modern deep learning offers optimization tools that can enhance mini-batch methods.

For e-means, we chose to do mini-batch updates with exponential moving averages[6], which we found to be most efficient for the k-means problem. Contrary to previous mini-batch approaches, e-means requires no hyperparameter tuning because it automatically sets the batch size and step size with scaling laws (see Automatic hyperparameter tuning with scaling laws). In addition, e-means improves the initialization and the dead-cluster revival strategy, adds a cosine-scheduled decay rate, and introduces a finalization stage that reduces the training loss for a negligible runtime penalty at the end of training. e-means is highly parallelizable, and comes with specialized kernels that translate its algorithmic advantage into wall-clock speedups.
Moving-average updates

Each mini-batch updates every cluster's count and sum. The centroid is their ratio.
old centroidnew centroidbatch mean
No hyperparameter tuning

Everything is derived from scaling laws.
log n, log k, log T
Start and finish

Novel initialization and finalization methods. The run ends on each cluster's exact last-epoch mean.
startexact mean
Cosine scheduling

The step α anneals from α0 to 0.1α0, as a learning rate does.
α₀0.1 α₀
Dead-cluster revival

Dead clusters are revived by splitting an existing cluster.
dead clusterexisting clustersplit in two
Specialized kernels

GPU kernels fuse the nearest-centroid assignment, turning the epoch savings above into matching wall-clock speedups.
naive PyTorchfused kernel
The centroid update rules

The centroid update rule is the central component of e-means. This section aims to provide an overview of update rules for k-means clustering. All methods maintain, for each cluster j, a sum Sj and a count Nj of the points assigned to it, and take the centroid as their ratio:
cj=Sj/Nj
cj​=Sj​/Nj​

They differ only in how Sj and Nj are updated. Below, sj and nj denote the sum and the count of the points in the current batch that are assigned to cluster j (both zero if none are).

Lloyd’s algorithm[7] assigns every point to its nearest centroid and recomputes the statistics from scratch, using the full dataset as the batch:
Sj←sj,Nj←nj
Sj​←sj​,Nj​←nj​

so cj is the exact mean of the points currently assigned to it. Each update costs one full pass over the data, and the procedure is repeated a fixed number of times (typically 20 to 50 iterations).

MacQueen’s update[3] accumulates the statistics without ever discarding them:
Sj←Sj+sj,Nj←Nj+nj
Sj​←Sj​+sj​,Nj​←Nj​+nj​

so cj is the uniform mean of every point assigned to cluster j since the start of training, including points assigned under earlier, possibly poor, centroid positions. This was later partially addressed by Staleness-Reduction Mini-Batch K-Means[8], a hybrid method between k-means and MacQueen. They obtained important speedups, but only on very low numbers of clusters.

e-means works on mini-batches and replaces this sum with an exponential moving average:
Sj←(1−α) Sj+α sj,Nj←(1−α) Nj+α nj
Sj​←(1−α)Sj​+αsj​,Nj​←(1−α)Nj​+αnj​

so older assignments are forgotten at rate α, and the centroid tracks recent assignments rather than the whole history. This update rule is typically used for moving distributions, hence their adoption for training VQ-VAEs[6]. What we found is that it’s also extremely efficient for static datasets if it’s combined with e-means’ other components, and hyperparameters are properly tuned.
Why exponential moving average updates and not gradient descent?

Test error against the effective step for exponential moving averages and plain gradient descent, at a large batch

Lloyd is a special case of e-means: hyperparameter study

Validation loss for every batch size and constant step at 5 epochs; the lowest losses lie on a diagonal band, and Lloyd, at full batch and step 1, sits in the top-right corner 2.0% above the best

e-means better escapes local minima

To better understand why e-means reaches better losses than Lloyd at convergence, we plotted a few trainings on toy datasets to evaluate their ability to escape local minima. Repeating trainings over 200 seeds, we found that e-means is much less likely to fall in pathological configurations compared to Lloyd.
Lloyd (full batch)
Training MSE 0.9452 after 0 epochs
e-means (mini-batches of 256)
Training MSE 0.9452 after 0.00 epochs
▶︎
Two blobs of very different sizes, k = 8. Lloyd puts two centroids on the small blob and leaves the large one short. e-means briefly leaves the small blob empty, then recovers, ending with seven centroids on the large blob and one on the small. Over 200 starts Lloyd stays stuck on 27% of starts, while e-means stays stuck on 5% of times.
Lloyd (full batch)
Training MSE 0.2332 after 0 epochs
e-means (mini-batches of 256)
Training MSE 0.2332 after 0.00 epochs
▶︎
Nine blobs in a 3×3 grid with heavier corners, k = 10. Lloyd leaves the centre blob without a centroid and crowds three into a corner. e-means, from the same start, never takes that arrangement and gives every blob a centroid within its first epoch. Over 200 starts Lloyd stays stuck more than 1% worse on 59% of starts, while e-means is more than 1% worse on 0%.
Lloyd (full batch)
Training MSE 2.046 after 0 epochs
e-means (mini-batches of 256)
Training MSE 2.046 after 0.00 epochs
▶︎
Four blobs on a square around a heavier centre blob, k = 5. Lloyd puts two centroids on one corner blob and strands one in the gap between two others, which then share it. e-means, from the same start, gives every blob one. Over 200 starts Lloyd stays stuck on 15.5% of starts, while e-means stays stuck on 0%.
Lloyd (full batch)
Training MSE 0.2269 after 0 epochs
e-means (mini-batches of 256)
Training MSE 0.09426 after 0.19 epochs
▶︎
Five blobs on a line, k = 5. Lloyd leaves a light middle blob without a centroid and gives an end blob two. e-means, from the same start, gives every blob one. Over 200 starts Lloyd stays stuck on 62.5% of starts, while e-means stays stuck on 0%.

One explanation is that mini-batches provide more noisy updates that are more likely to explore the optimization landscape and escape local minima. Lloyd, with its always decreasing loss, is more likely to exploit found local minima and never escape them.
Automatic hyperparameter tuning with scaling laws

An essential property of e-means is that practitioners don't need to set any additional hyperparameter compared to Lloyd's algorithm. We fitted two scaling laws to set the batch size B and step size α0 from any problem's characteristics (n, k, T), and found them to exhibit strong generalization on unseen datasets and problem scales.
B=cB kbk nbn TbT
B=cB​kbk​nbn​TbT​
α0=min⁡ ⁣(cα kak BaB nan TaT,  1)
α0​=min(cα​kak​BaB​nan​TaT​,1)
law	constant	exponent of	regret,
held-out datasets	regret,
held-out size	R²
k	B	n	T
step α0	0.824	−0.46	0.90	−0.45	−0.11	0.07%	0.07%	0.95
batch B, default	0.035	0.13	n/a	0.88	0.81	0.19%	0.20%	0.96
batch B, quality law	0.0044	0.13	n/a	0.88	0.81	0.07%	0.06%	n/a

Regret = (MSE with the law − best MSE over the grid) / best MSE, median over configurations. Held-out datasets: SIFT, SPACEV, and the VIBE[9] datasets arXiv and AG-News. Held-out size: one value of n left out of the fit and predicted.

We propose two equations to choose the batch, the default law and the quality law. The “quality law” trades off throughput for better clustering quality against the “default” law. Below we plot the training data for our scaling laws: validation MSE against step size α0 (left) and batch size B (right).
The two scaling laws fit on deep1b
The importance of dead-cluster revival
Revival off
dead clusters: 0 of 25
Revival on (e-means)
dead clusters: 0 of 25
centroid
dead cluster (no points)
cluster boundaries
▶︎
epochs: 0.00 · update 0 of 157

Toy example showing the importance of dead-cluster revival.

The main issue with mini-batch k-means is that it is prone to “dead” clusters, centroids that end up with zero assigned points during optimization. This reduces the effective size of the codebook, which is especially problematic for the large codebooks increasingly used today.

A common mitigation is to reinitialize clusters that fall below a certain size threshold, as done in EnCodec[10], where dead centroids are simply replaced by random samples drawn from the incoming batch. While this helps, it does not fully resolve the issue. Instead of sampling arbitrary points from the batch, we revive clusters by splitting an existing one when the estimated gain exceeds the cost of removing a centroid. We found this approach to be more effective at eliminating dead clusters and preserving codebook capacity.
dataset	revival policy	dead clusters	of codebook	imbalance	test MSE
DEEP	e-means	19	0.1%	1.211	0.38612
resample from batch (EnCodec)	2,361	14.4%	1.414	0.39058
off	4,272	26.1%	1.649	0.39423
SIFT	e-means	5	0.03%	1.171	0.19570
resample from batch (EnCodec)	805	4.9%	1.221	0.19674
off	2,082	12.7%	1.400	0.19809

1 million vectors, k = 16,384, 5 epochs, mean over 5 seeds; only the revival policy varies. A cluster counts as dead when fewer than ten vectors are assigned to it at the end. Imbalance: how uneven the cluster sizes are (1 = all equal). Using the revival ablation setting from the paper.
Extensive experimental validation

We validated e-means on 24 different embedding and synthetic datasets and configurations (see paper). For the video we ran 234 configurations of e-means against k-means (16 datasets, 100k to 100M points): explore every curve in the results map.
Convergence curves vs Lloyd at 25 iterations
Test MSE, divided by Lloyd’s after 25 epochs. Initialized from random vectors.
Test error against wall-clock time on GPU, 10 million vectors, k=65,536
Test MSE against wall-clock time on one H100, 10 million vectors, 65,536 clusters. 25 epochs of a plain PyTorch Lloyd (data on the GPU, bf16) take 142 to 155 seconds, against 11 to 22 seconds for Flash-KMeans[2]. Labels on the curves mark the number of epochs. The e-means times are estimates obtained by scaling earlier timings by runtime ratios measured on an H100.
Epochs e-means needs to reach Lloyd's 25-epoch test error on the 11 VIBE embedding datasets: 1.0 to 1.4
Epochs e-means needs to reach the test error Lloyd reaches in 25 epochs, on the 11 datasets of the VIBE embedding benchmark (text, code, image and multimodal embeddings, d = 200 to 3,072, k = 8,192 or 16,384). Budgets spaced 0.2 epochs apart, median over five seeds. Every dataset needs between 1.0 and 1.4 epochs, against Lloyd’s 25.
e-means-balanced

Some uses of clustering, such as the lists of a search index, need clusters of equal size. e-means-balanced adds one learned bias per cluster to e-means: the bias drops when a cluster gets too many points and rises when it gets too few, so the clusters come out the same size, at about the cost of plain e-means. As a search index, it beats Lloyd's recall on all 30 settings we tried and makes query time predictable. Read the e-means-balanced post → or try it in your browser.
Library and code
from faiss.contrib.e_means import Emeans  # NumpyEmeans for NumPy

em = Emeans(d, k, nepochs=T)     # T epochs (5 by default)
centroids, labels = em.train(x)  # x: a PyTorch tensor (n, d)
# labels: each vector's cluster in the last epoch

Repo: faiss/contrib/e_means.
Citing this work

If you use e-means, please cite the paper (arXiv:2611.09501):
@misc{bessa2026emeansoutperformingkmeansin,
      title={e-means: outperforming k-means (in one-tenth the epochs)}, 
      author={Swann Bessa and Pierre-Emmanuel Mazaré and Gergely Szilvasy and Hugo Touvron and David Picard and Matthijs Douze and Hervé Jégou},
      year={2026},
      eprint={2611.09501},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.09501}, 
}
References

    M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini, H. Jégou. "The Faiss library." arXiv:2401.08281, 2024. ↑
    S. Yang, H. Xi, Y. Zhao, M. Li, X. Fan, J. Zhang, H. Cai, Y. Lin, X. Li, K. Keutzer, S. Han, C. Xu, I. Stoica. "Flash-KMeans: Fast and Memory-Efficient Exact K-Means." arXiv:2603.09229, 2026. ↑
    J. MacQueen. "Some Methods for Classification and Analysis of Multivariate Observations." Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1:281–297, 1967. ↑
    D. Sculley. "Web-Scale K-Means Clustering." WWW, 2010. ↑
    J. Newling, F. Fleuret. "Nested Mini-Batch K-Means." NeurIPS, 2016. ↑
    A. van den Oord, O. Vinyals, K. Kavukcuoglu. "Neural Discrete Representation Learning." NeurIPS, 2017. ↑
    S. Lloyd. "Least squares quantization in PCM." IEEE Transactions on Information Theory, 28(2):129–137, 1982 (circulated as a Bell Labs technical note since 1957). ↑
    X. Zhu, J. Sun, Z. He, J. Jiang, Z. Wang. "Staleness-Reduction Mini-Batch K-Means." IEEE Transactions on Neural Networks and Learning Systems, 35(10):14424–14436, 2024. ↑
    E. Jääsaari, V. Hyvönen, M. Ceccarello, T. Roos, M. Aumüller. "VIBE: Vector Index Benchmark for Embeddings." arXiv:2505.17810, 2025. ↑
    A. Défossez, J. Copet, G. Synnaeve, Y. Adi. "High Fidelity Neural Audio Compression." Transactions on Machine Learning Research, 2023. arXiv:2210.13438. ↑

