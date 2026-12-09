# Contribution statement

The work was distributed between the two members as follows.

**Muhammad Burhan Raza (23F-0703)**
- Data cleaning and label normalisation: merging the episode files, mapping Qwen's and the annotators' emotion names to one 12-class set, and the 12 → 7 class mapping.
- Task 1: the embedding pipeline for XLM-RoBERTa (mean and CLS pooling), multilingual MiniLM and Word2Vec, run on the Colab GPU and cached. Also the autoencoder vs PCA visualisation and the original-vs-corrected transcript study.
- Task 2: the logistic-regression and PyTorch MLP emotion classifiers, trained on Qwen labels and on human labels, the Cohen's kappa and Qwen-vs-human confusion analysis, and the 12-class vs 7-class comparison.
- Advanced component A: the focal loss and class-balanced sampler, written from scratch.
- Task 5: the Streamlit app, its deployment on Streamlit Community Cloud, and the test on an unseen episode.

**Haisam Khaleeq (23F-0567)**
- The episode-level, genre-stratified train/validation/test splits and the evaluation protocol: 3 seeds, macro-F1 and UAR.
- Task 3: clip-level genre classification and episode-level aggregation (majority vote and mean probability), per-genre F1 and confusions.
- Task 4: the 5-minute emotion trends with bootstrap confidence intervals, transition matrices, permutation tests with Holm correction, and the Qwen-vs-human trend comparison.
- Advanced components B and C: the noise-transition forward correction and the attention model over neighbouring clips, including the trend-error comparison.
- The error analysis of 15 misclassified clips, and the 4-page IEEE report.

**Done together:** the hypotheses and the Day-7 plan, the choice of baseline and ablations, the reading of the results and the notebook discussion. Both members can explain every part of the code in the viva.

**App:** https://urdu-podcast-emotion-app-dhxphw76ykmr9qgelgbndc.streamlit.app/ (code: https://github.com/Burhan-Raza/urdu-podcast-emotion-app)
