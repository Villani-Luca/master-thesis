# Note di revisione · Tesi_Luca_Villani.pdf

Aggiornate il 16/12/26, 14:20. 67 note, 67 aperte. Le pagine si riferiscono alla versione del PDF su cui è stata scritta la nota; il testo citato serve a ritrovare il punto nei .tex.

## (prima dell’indice)

### #1 · p. 5 · Correzione

> 88

Ti avevo detto di prendere le ref da dblp. Queste non sono in formato dblp.

## Introduction

### #2 · p. 6 · Correzione

> Introduction

Prima dell'introduction ci va l'abstract. Di solito è come un "capitolo" ma non numerato, un po' come nei paper. Mi puoi ricordare se discuti in italiano o in inglese? Ad ogni modo a febbraio ti vengo a vedere, tanto sono in italia.

## Introduction › Motivation

### #3 · p. 6 · Correzione

> Motivation

Metterei qui che l'implementazione è disponibile su Github.

### #4 · p. 6 · Correzione

> Yet t

Questo è esattamente un watermarker di claude. Sono d'accordo ovviamente nell'usare l'ai, ma ecco quando la frase è così è proprio esplicito e magari maschererei un po'. Lo so perchè sto scrivendo paper anche io con claude e questa è una struttura tipica che utilizza.

### #5 · p. 6 · Correzione

> recent

Di solito non si scrive mai recent nei paper. Perchè non è preciso. 6 mesi? 3 anni? 1 anno? Meglio non metterlo direttamente.

### #6 · p. 6 · Correzione

> benchmark

basta che scrivi FinBench [27]. Bench è auto esplicativo. Vale anche in seguito.

## Introduction › Research Questions

### #7 · p. 7 · Correzione

> Do different architectures trained on the same data rely on the same features, and are their explanations stable across random seeds?

Di solito quando si fanno le domande di ricerca sono puntuali, non ci sono degli and. Se metti gli and diventano 2 domande. Credo che qui sia sufficiente la prima parte.

### #8 · p. 7 · Correzione

> Is the instability data-driven, shared by all models because the inputs carry a weak and changing signal, or model-driven, due to architectures that reach similar accuracy through different internal logic?

Si riesce rendere più chiara? Se uno la legge non capisce subito cosa vuol dire. Secondo me si può riformulare.

### #9 · p. 7 · Correzione

> How do attributions translate into allocation decisions, and how fragile is the composition of a top-𝑘 portfolio with respect to small changes in the predictions?

Stessa cosa di prima. Evita gli and.

## Introduction › Contributions

### #10 · p. 7 · Correzione

> Contributions

Secondo me tutta questa sezione la puoi sviluppare un po' meglio e renderla un po'più corposa.

### #11 · p. 7 · Correzione

> FinBench’s

la ref

### #12 · p. 7 · Correzione

> Evidence on reproducibility: training is bit-identical on the same GPU, except for one model with non-deterministic kernels, but across GPU models it differs as much as a change of seed

Lo puoi togliere. Ignorerei questo aspetto. Anche perchè non è una contributions

## Introduction › Structure of the Thesis

### #13 · p. 8 · Correzione

> Structure of the Thesis

Valuterei di unire tutto in un unico testo e rendere tutto molto più discorsivo. Non ha senso per me mettere una sezione per 5 righe.

### #14 · p. 8 · Correzione

> The experiments come next: the data, the training of 1242 models and its verification against FinBench, the portfolio backtest and the checks on the explanations. The results are then reported and discussed, and the last chapter answers the research questions and discusses limitations and future work

Ci sta indicare la struttura della tesi, ma la devi scrivere come "è divisa in X capitoli dove il primo affronta..." Così è troppo generico

## Background

### #15 · p. 9 · Correzione

> : how machine learning is used to forecast stock returns,

Non è meglio scrivere "the problem definition"? e "the six model considered for the analysis". Rendila un po' pù formale.

## Background › Machine Learning for Stock Forecasting › The Forecasting Pipeline

### #16 · p. 9 · Correzione

> he survey by Cavalcante et al. [8]

Qua secondo me ci va anche FinBench

### #17 · p. 9 · Correzione

> investment universe

devi definire che cos'è un investment universe e dopo allora puoi mettere l'esempio.

### #18 · p. 9 · Correzione

> The universe matters:

tipici watermarker di claude. Toglili.

## Background › Machine Learning for Stock Forecasting › Task Formulation

### #19 · p. 10 · Correzione

> 𝑖,𝑡

non credo sia corretta questa notazione. Controlla nei paper di riferimento.

### #20 · p. 10 · Correzione

> andardised across the stocks of the same day

Va bene, ma aggiungi anche come si chiama questa normalizzazione

### #21 · p. 10 · Correzione

> Forecasts are finally turned into portfolios; the simplest strategy, and the one this thesis focuses on, is a long-only top-𝑘 portfolio that holds, with equal weights, the 𝑘 stocks with the highest predicted return and is rebalanced every 𝐿 days

Riformulare. È troppo complessa questa frase,

### #22 · p. 10 · Correzione

> A relevant precedent comes from empirical asset pricing: c

Claude watermarker, togli.

### #23 · p. 10 · Correzione

> A relevant precedent comes from empirical asset pricing: comparing linear models, tree ensembles and neural networks trained on the same stock characteristics, Gu et al. [14] found that all methods agree on a small set of dominant predictive signals, namely variations of momentum, liquidity and volatility.

In questa frase non riesco a capire che cosa vuoi dire.

## Background › Machine Learning for Stock Forecasting › Benchmarking: FinBench

### #24 · p. 11 · Correzione

> EURO STOXX 50

C'è da definire la sigla direi.

## Background › Forecasting Models

### #25 · p. 11 · Correzione

> recent

come all'inizio

### #26 · p. 11 · Correzione

> MASTER, MATCC and FactorVAE

Le ref?

### #27 · p. 11 · Correzione

> IST, DiscoverPLF and FinFormer

Le ref?

### #28 · p. 12 · Correzione

> Model Features Temporal encoder Cross-sectional mechanism Loss Built-in interpretable s

Secondo me ti sei dimenticato di mettere !ht nel latex perchè di solito le tabelle devono stare in alto nella pagina, così come le immagini. Anche la caption mi sembra strano che sia li, di solito sta sopra nelle tabelle.

### #29 · p. 12 · Correzione

> Temporal encoder

Se metti GRU devi mettere la ref, così come per tutte altre architetture. Ad ogni modo non metterei qua il riassunto della architetture quando prima non le introduci. Semmai va alla fine.

## Background › Forecasting Models › Common Building Blocks

### #30 · p. 12 · Correzione

> gated recurrent unit (GRU) r

Da dove saltano fuori queste formule? La ref? Non le hai inventate tu.

### #31 · p. 13 · Correzione

> ullback–Leibler

La ref?

### #32 · p. 14 · Correzione

> machinery

Cosa vuol dire?

### #33 · p. 14 · Correzione

> FactorVAE and DiscoverPLF, use this machinery to infer latent factors that drive the returns or the inputs. At inference time both replace the sample by its mean, so that their predictions are deterministi

Qua stai spiegando le cose in generale. Se ci sono degli adattamenti particolari andranno dentro la sezione del modello. Non ha senso scriverli qui.

## Background › Forecasting Models › MASTER

### #34 · p. 15 · Correzione

> s implemented in FinBench.

Lo puoi togliere. Ad ogni modo per me va bene se fai fede all'implementazione originale in questa parte, così com'è nel paper.

### #35 · p. 15 · Correzione

> Implementation.

Stai parlando del background. Questi sono dettagli implementativi.

## Background › Forecasting Models › MATCC

### #36 · p. 16 · Correzione

> MATCC [7] adopts the problem formulation of MASTER

Cosa vuol dire? Non c'è la problem formulation nella sezione prima e poi il task semmai è sempre forecasting.

### #37 · p. 16 · Correzione

> Its authors argue

Non usare queste forme.

### #38 · p. 16 · Correzione

> Unlike the attention of MASTER,

togli

### #39 · p. 16 · Correzione

> as in MASTER

ripetizione.

### #40 · p. 17 · Correzione

> s implemented in FinBench.

uguale a prima

### #41 · p. 17 · Correzione

> Implementation.

uguale a prima

## Background › Forecasting Models › FactorVAE

### #42 · p. 19 · Correzione

> mplementation.

Vedi prima

## Background › Forecasting Models › HIST

### #43 · p. 21 · Correzione

> Implementation

Vedi prima.

## Background › Forecasting Models › DiscoverPLF

### #44 · p. 22 · Correzione

> as implemented in FinBench

togli

### #45 · p. 22 · Correzione

> Implementation

Vedi prima

## Background › Forecasting Models › FinFormer

### #46 · p. 24 · Correzione

> s implemented in FinBench.

vedi prima

### #47 · p. 24 · Correzione

> Implementation

vedi prima

## Background › Forecasting Models › Summary of the Models

### #48 · p. 25 · Correzione

> Summary of the Models

Qua direi che puoi mettere la tabella riassuntiva

### #49 · p. 25 · Correzione

> 2.2.8

in generale, nelle figure mi pare che tu non abbia indicato le loss. Secondo me si possono inserire. È una cavolata, nel senso che secondo me da valore alla figura.

## Background › Explainable Artificial Intelligence

### #50 · p. 25 · Correzione

> i.e. built into the model structure, or post-hoc, i.e. computed after training; local, i.e. referring to a single prediction, or global, i.e. describing the model as a whole; and model-agnostic, i.e. treating the model as a black box, or model-specific.

Cambia il i.e. ripetuto tutte le volte. diventa una frase pesantissima da leggere.

## Background › Explainable Artificial Intelligence › Perturbation-Based and Surrogate Methods

### #51 · p. 26 · Correzione

> KernelSHAP

La ref?

## Background › Explainable Artificial Intelligence › Gradient-Based Attribution

### #52 · p. 27 · Correzione

> GradientSHAP

La ref? un link?

### #53 · p. 27 · Correzione

> Gradient-based methods for PyTorch models are available in the Captum library [20].

ok, questo spostalo sopra dato che lo avevi già scritto.

## Background › Explainable Artificial Intelligence › Attention as Explanation

### #54 · p. 27 · Correzione

> Many financial models

è vago.

## Background › Counterfactual Explanations

### #55 · p. 29 · Correzione

> Counterfactual Explanations

Da capire se dopo è affrontato, altrimenti è da togliere.

## Design of the Study › Model Selection

### #56 · p. 33 · Correzione

> but they are not directly comparabl

questo non è vero. All'inizio tu scrivi che FinBench standardizza il processo di valutazione, ma qui dici di no. è da riformulare questa frase.

### #57 · p. 33 · Correzione

> (Table 3.1).

Secondo me puoi togliere questa tabelle perchè non dice nulla di particolarmente informativo e si può scrivere a parole eventualmente.

## Design of the Study › The xaifin Framework

### #58 · p. 34 · Correzione

> he notebooks, one per step of the work, which import the package, run it and produce the figures and tables of this thesis

Non c'è bisogno. Concentrati sul package

## Design of the Study › The xaifin Framework › The Model Adapter Interface

### #59 · p. 34 · Correzione

> how FinBench trains it: t

se metti i due punti prima non puoi metterlo anche qua.

## Design of the Study › The xaifin Framework › Data Pipelines

### #60 · p. 35 · Correzione

> follows the calendar.

Cosa vuol dire?

## Design of the Study › Explaining the Models › Methods

### #61 · p. 37 · Correzione

> Question answere

Secondo me manca il ? alla fine delle domande

## Experiments › Issues in the Reference Implementations

### #62 · p. 54 · Correzione

> Issues in the Reference Implementations

Questo lo rivediamo inseme. Non lo metterei così.

### #63 · p. 55 · Correzione

> The label is computed over the lookback 𝑇 instead of the horizon 𝐿, i.e. a 20-day return for (𝑇, 𝐿) = (20, 5)

Questo l'ho avevo già sistemato. Quindi puoi toglierlo.

## Experiments › Training the Grid and Reproducing FinBench

### #64 · p. 57 · Correzione

> Training the Grid and Reproducing FinBenc

Riduci drasticamente questa sezione. Assumi che sono stati runnati su una sola macchina e va bene così. Non c'è bisogno che riporti le differenze.  Metti i tuoi risultati e va bene così. O al massimo una frase che i risultati delle run sono in linea con quelli riportati nel paper.

## Results and Discussion › How Well Do the Models Predict?

### #65 · p. 67 · Correzione

> All the models are evaluated on the test years of the rolling protocol with the rank information coefficient (RankIC), the daily Spearman correlation between the scores and the realised returns, averaged over the test yea

Metti le definizioni delle metriche.

### #66 · p. 68 · Correzione

> Figure 5.1:

Cavolata mia, metti le due fgure sotto allineate al centro.

## Conclusions › Answers to the Research Questions

### #67 · p. 85 · Correzione

> 6.1 Answers to the Research Questions

Deve essere discorsiva per me la conclusione. Piuttosto riprendi le domande dove rispondi nelle sezioni precedenti, ma qui al massimo metterei come unico testo riassuntivo.
