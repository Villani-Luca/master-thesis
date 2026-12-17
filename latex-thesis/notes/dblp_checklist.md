# References from dblp: checklist

The supervisor's rule: references in computer-science style, numbered as in papers, with the BibTeX taken from
[dblp.org](https://dblp.org). `main.tex` already prints them that way (`biblatex` with `style=numeric-comp`:
citations like [3, 7–9], initials for given names, every author, no URLs).

dblp blocks automated downloads, so the entries have to be replaced by hand. For each entry below:

1. open the link (a dblp search for the title) and click the right record, the published version rather than
   the CoRR/arXiv one when both exist;
2. click the download arrow next to the record → **BibTeX** → **condensed** (short venue names, as in papers);
3. paste it into `bibliography.bib` in place of the old entry, and **rename the key** from `DBLP:conf/...` back to
   the key shown here, so that no `\cite` in the chapters has to change;
4. tick the box.

Entries marked **not in dblp?** are in venues dblp may not index (economics, statistics, law journals). If the
search finds nothing, keep the current entry and check it against the publisher's page (DOI).

All the entries are cited in the text (46 checked on 2026-12-07; 50 after the four entries added on 2026-12-16, listed at the end), so `\nocite{*}` was removed from `main.tex`: from now on
an entry that is not cited does not appear in the bibliography.

## Forecasting, data and benchmark

- [ ] `cavalcante2016computational` (Expert Systems with Applications): [Computational Intelligence and Financial Markets: A Survey and Future Directions](https://dblp.org/search?q=Computational%20Intelligence%20and%20Financial%20Markets%3A%20A%20Survey%20and%20Future%20Directions)
- [ ] `yang2020qlib` (arXiv): [Qlib: An AI-oriented Quantitative Investment Platform](https://dblp.org/search?q=Qlib%3A%20An%20AI-oriented%20Quantitative%20Investment%20Platform)
- [ ] `pederzoli2026finbench` (KDD '26; may not be indexed yet): [FinBench: A Benchmarking Framework for Stock Market Prediction and Portfolio Allocation](https://dblp.org/search?q=FinBench%3A%20A%20Benchmarking%20Framework%20for%20Stock%20Market%20Prediction%20and%20Portfolio%20Allocation)
- [ ] `gu2020empirical` (Review of Financial Studies, **not in dblp?**): [Empirical Asset Pricing via Machine Learning](https://dblp.org/search?q=Empirical%20Asset%20Pricing%20via%20Machine%20Learning)

## Models

- [ ] `li2024master` (AAAI): [MASTER: Market-Guided Stock Transformer for Stock Price Forecasting](https://dblp.org/search?q=MASTER%3A%20Market-Guided%20Stock%20Transformer%20for%20Stock%20Price%20Forecasting)
- [ ] `cao2024matcc` (CIKM '24): [MATCC: A Novel Approach for Robust Stock Price Prediction Incorporating Market Trends and Cross-time Correlations](https://dblp.org/search?q=MATCC%3A%20A%20Novel%20Approach%20for%20Robust%20Stock%20Price%20Prediction)
- [ ] `duan2022factorvae` (AAAI): [FactorVAE: A Probabilistic Dynamic Factor Model Based on Variational Autoencoder for Predicting Cross-Sectional Stock Returns](https://dblp.org/search?q=FactorVAE%3A%20A%20Probabilistic%20Dynamic%20Factor%20Model)
- [ ] `xu2021hist` (arXiv): [HIST: A Graph-based Framework for Stock Trend Forecasting via Mining Concept-Oriented Shared Information](https://dblp.org/search?q=HIST%3A%20A%20Graph-based%20Framework%20for%20Stock%20Trend%20Forecasting)
- [ ] `hou2024discovering` (IEEE TKDE): [Discovering Predictable Latent Factors for Time Series Forecasting](https://dblp.org/search?q=Discovering%20Predictable%20Latent%20Factors%20for%20Time%20Series%20Forecasting)
- [ ] `zu2023finformer` (IEEE BigData 2023): [Finformer: A Static-dynamic Spatiotemporal Framework for Stock Trend Prediction](https://dblp.org/search?q=Finformer%3A%20A%20Static-dynamic%20Spatiotemporal%20Framework%20for%20Stock%20Trend%20Prediction)
- [ ] `vaswani2017attention` (NeurIPS; currently typed as `@article`, dblp gives `@inproceedings`): [Attention is All you Need](https://dblp.org/search?q=Attention%20is%20all%20you%20need%20Vaswani)
- [ ] `peng2023rwkv` (Findings of EMNLP 2023): [RWKV: Reinventing RNNs for the Transformer Era](https://dblp.org/search?q=RWKV%3A%20Reinventing%20RNNs%20for%20the%20Transformer%20Era)
- [ ] `kingma2014auto` (ICLR): [Auto-Encoding Variational Bayes](https://dblp.org/search?q=Auto-Encoding%20Variational%20Bayes)

## Explainability

- [ ] `ribeiro2016lime` (KDD '16): ["Why Should I Trust You?": Explaining the Predictions of Any Classifier](https://dblp.org/search?q=Why%20Should%20I%20Trust%20You%20Explaining%20the%20Predictions%20of%20Any%20Classifier)
- [ ] `lundberg2017shap` (NeurIPS): [A Unified Approach to Interpreting Model Predictions](https://dblp.org/search?q=A%20Unified%20Approach%20to%20Interpreting%20Model%20Predictions)
- [ ] `shapley1953value` (Contributions to the Theory of Games, **not in dblp?**): [A Value for n-Person Games](https://dblp.org/search?q=A%20Value%20for%20n-Person%20Games)
- [ ] `sundararajan2017axiomatic` (ICML): [Axiomatic Attribution for Deep Networks](https://dblp.org/search?q=Axiomatic%20Attribution%20for%20Deep%20Networks)
- [ ] `shrikumar2017learning` (ICML): [Learning Important Features Through Propagating Activation Differences](https://dblp.org/search?q=Learning%20Important%20Features%20Through%20Propagating%20Activation%20Differences)
- [ ] `simonyan2014deep` (ICLR workshop / arXiv): [Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps](https://dblp.org/search?q=Deep%20Inside%20Convolutional%20Networks%3A%20Visualising%20Image%20Classification%20Models%20and%20Saliency%20Maps)
- [ ] `kokhlikyan2020captum` (arXiv): [Captum: A unified and generic model interpretability library for PyTorch](https://dblp.org/search?q=Captum%3A%20A%20unified%20and%20generic%20model%20interpretability%20library%20for%20PyTorch)
- [ ] `breiman2001random` (Machine Learning): [Random Forests](https://dblp.org/search?q=Random%20Forests%20Breiman)
- [ ] `fisher2019all` (JMLR): [All Models are Wrong, but Many are Useful](https://dblp.org/search?q=All%20Models%20are%20Wrong%2C%20but%20Many%20are%20Useful%3A%20Learning%20a%20Variable%27s%20Importance)
- [ ] `breiman2001statistical` (Statistical Science, **not in dblp?**): [Statistical Modeling: The Two Cultures](https://dblp.org/search?q=Statistical%20Modeling%3A%20The%20Two%20Cultures)
- [ ] `jain2019attention` (NAACL-HLT): [Attention is not Explanation](https://dblp.org/search?q=Attention%20is%20not%20Explanation)
- [ ] `wiegreffe2019attention` (EMNLP-IJCNLP): [Attention is not not Explanation](https://dblp.org/search?q=Attention%20is%20not%20not%20Explanation)

## Explainability for time series, evaluation, counterfactuals

- [ ] `theissler2022explainable` (IEEE Access): [Explainable AI for Time Series Classification: A Review, Taxonomy and Research Directions](https://dblp.org/search?q=Explainable%20AI%20for%20Time%20Series%20Classification%3A%20A%20Review%2C%20Taxonomy%20and%20Research%20Directions)
- [ ] `ismail2020benchmarking` (NeurIPS): [Benchmarking Deep Learning Interpretability in Time Series Predictions](https://dblp.org/search?q=Benchmarking%20Deep%20Learning%20Interpretability%20in%20Time%20Series%20Predictions)
- [ ] `tonekaboni2020went` (NeurIPS): [What Went Wrong and When? Instance-wise Feature Importance for Time-series Black-box Models](https://dblp.org/search?q=What%20Went%20Wrong%20and%20When%3F%20Instance-wise%20Feature%20Importance)
- [ ] `crabbe2021explaining` (ICML): [Explaining Time Series Predictions with Dynamic Masks](https://dblp.org/search?q=Explaining%20Time%20Series%20Predictions%20with%20Dynamic%20Masks)
- [ ] `bento2021timeshap` (KDD '21): [TimeSHAP: Explaining Recurrent Models through Sequence Perturbations](https://dblp.org/search?q=TimeSHAP%3A%20Explaining%20Recurrent%20Models%20through%20Sequence%20Perturbations)
- [ ] `leung2023temporal` (ICLR): [Temporal Dependencies in Feature Importance for Time Series Prediction](https://dblp.org/search?q=Temporal%20Dependencies%20in%20Feature%20Importance%20for%20Time%20Series%20Prediction)
- [ ] `adebayo2018sanity` (NeurIPS): [Sanity Checks for Saliency Maps](https://dblp.org/search?q=Sanity%20Checks%20for%20Saliency%20Maps)
- [ ] `hooker2019benchmark` (NeurIPS): [A Benchmark for Interpretability Methods in Deep Neural Networks](https://dblp.org/search?q=A%20Benchmark%20for%20Interpretability%20Methods%20in%20Deep%20Neural%20Networks)
- [ ] `samek2017evaluating` (IEEE TNNLS): [Evaluating the Visualization of What a Deep Neural Network Has Learned](https://dblp.org/search?q=Evaluating%20the%20Visualization%20of%20What%20a%20Deep%20Neural%20Network%20Has%20Learned)
- [ ] `yeh2019fidelity` (NeurIPS): [On the (In)fidelity and Sensitivity of Explanations](https://dblp.org/search?q=On%20the%20%28In%29fidelity%20and%20Sensitivity%20of%20Explanations)
- [ ] `alvarezmelis2018robustness` (arXiv): [On the Robustness of Interpretability Methods](https://dblp.org/search?q=On%20the%20Robustness%20of%20Interpretability%20Methods)
- [ ] `krishna2024disagreement` (TMLR): [The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective](https://dblp.org/search?q=The%20Disagreement%20Problem%20in%20Explainable%20Machine%20Learning)
- [ ] `webber2010similarity` (ACM TOIS): [A Similarity Measure for Indefinite Rankings](https://dblp.org/search?q=A%20Similarity%20Measure%20for%20Indefinite%20Rankings)
- [ ] `wachter2018counterfactual` (Harvard JOLT, **not in dblp?**; dblp has the arXiv version): [Counterfactual Explanations without Opening the Black Box](https://dblp.org/search?q=Counterfactual%20Explanations%20without%20Opening%20the%20Black%20Box)
- [ ] `mothilal2020explaining` (FAT* '20): [Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations](https://dblp.org/search?q=Explaining%20Machine%20Learning%20Classifiers%20through%20Diverse%20Counterfactual%20Explanations)
- [ ] `ates2021counterfactual` (ICAPAI 2021): [Counterfactual Explanations for Multivariate Time Series](https://dblp.org/search?q=Counterfactual%20Explanations%20for%20Multivariate%20Time%20Series)

## Explainability in finance

- [ ] `weber2024applications` (Management Review Quarterly, **not in dblp?**): [Applications of Explainable Artificial Intelligence in Finance](https://dblp.org/search?q=Applications%20of%20Explainable%20Artificial%20Intelligence%20in%20Finance%20Systematic%20Review)
- [ ] `cerneviciene2024explainable` (Artificial Intelligence Review): [Explainable Artificial Intelligence (XAI) in Finance: A Systematic Literature Review](https://dblp.org/search?q=Explainable%20Artificial%20Intelligence%20%28XAI%29%20in%20Finance%3A%20A%20Systematic%20Literature%20Review)
- [ ] `promkaewngarm2025explainable` (ICSEC 2025): [Explainable Artificial Intelligence in Portfolio Management: A Literature Review](https://dblp.org/search?q=Explainable%20Artificial%20Intelligence%20in%20Portfolio%20Management)
- [ ] `muhammad2024explainable` (Heliyon, **not in dblp?**): [An Explainable Deep Learning Approach for Stock Market Trend Prediction](https://dblp.org/search?q=An%20Explainable%20Deep%20Learning%20Approach%20for%20Stock%20Market%20Trend%20Prediction)
- [ ] `goswami2026significance` (Annals of Operations Research): [Significance of Predictors: Revisiting Stock Return Predictions Using Explainable AI](https://dblp.org/search?q=Significance%20of%20Predictors%3A%20Revisiting%20Stock%20Return%20Predictions)

## Added on 2026-12-16 (not yet verified on dblp)

These entries were written by hand from the publications and have **not** been checked against a dblp record. Replace them
as above when you download the records manually.

- [ ] `cho2014learning` (EMNLP 2014): [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://dblp.org/search?q=Learning%20Phrase%20Representations%20using%20RNN%20Encoder-Decoder%20for%20Statistical%20Machine%20Translation)
- [ ] `chung2014empirical` (arXiv): [Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://dblp.org/search?q=Empirical%20Evaluation%20of%20Gated%20Recurrent%20Neural%20Networks%20on%20Sequence%20Modeling)
- [ ] `kullback1951information` (Annals of Mathematical Statistics, **not in dblp?**): [On Information and Sufficiency](https://dblp.org/search?q=On%20Information%20and%20Sufficiency%20Kullback)
- [ ] `lin1989concordance` (Biometrics, **not in dblp?**): [A Concordance Correlation Coefficient to Evaluate Reproducibility](https://dblp.org/search?q=A%20Concordance%20Correlation%20Coefficient%20to%20Evaluate%20Reproducibility)
