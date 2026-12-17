# Note di revisione · main.pdf

Aggiornate il 16/12/26, 19:52. 104 note, 4 aperte. Le pagine si riferiscono alla versione del PDF su cui è stata scritta la nota; il testo citato serve a ritrovare il punto nei .tex.

## (prima dell’indice)

### #1 · p. 1 · Correzione · ✓ risolta

_Nota su un punto della pagina (77% da sinistra, 68% dall’alto)._

Matr.

### #2 · p. 2 · Correzione · ✓ risolta

> oglio dedicare questo traguardo a tutti i miei cari che non possono essere qui con me oggi, ma che so che mi sono vicini.

in inglese

### #3 · p. 2 · Correzione · ✓ risolta

_Nota su un punto della pagina (36% da sinistra, 10% dall’alto)._

Voglio dedicare questo traguardo a tutti i miei cari/amati che non possono essere qui con me oggi ma che so che mi sono vicini.

### #4 · p. 5 · Correzione

> 88

Ti avevo detto di prendere le ref da dblp. Queste non sono in formato dblp.

## Introduction

### #5 · p. 6 · Correzione · ✓ risolta

> Introduction

Prima dell'introduction ci va l'abstract. Di solito è come un "capitolo" ma non numerato, un po' come nei paper. Mi puoi ricordare se discuti in italiano o in inglese? Ad ogni modo a febbraio ti vengo a vedere, tanto sono in italia.

### #6 · p. 6 · Correzione · ✓ risolta

_Nota su un punto della pagina (28% da sinistra, 12% dall’alto)._

La list of figures non serve

## Introduction › Motivation

### #7 · p. 6 · Correzione · ✓ risolta

> Motivation

Metterei qui che l'implementazione è disponibile su Github.

### #8 · p. 6 · Correzione · ✓ risolta

> recent

Di solito non si scrive mai recent nei paper. Perchè non è preciso. 6 mesi? 3 anni? 1 anno? Meglio non metterlo direttamente.

### #9 · p. 6 · Correzione · ✓ risolta

> Yet t

Questo è esattamente un watermarker di claude. Sono d'accordo ovviamente nell'usare l'ai, ma ecco quando la frase è così è proprio esplicito e magari maschererei un po'. Lo so perchè sto scrivendo paper anche io con claude e questa è una struttura tipica che utilizza.

Scriviamo: The signal the models try to extract is weak. In the data of this thesis the share of stocks whose five-day return is positive lies between 48% and 59%, so predicting that a stock will rise is barely better than a coin toss.

### #10 · p. 6 · Correzione · ✓ risolta

> benchmark

basta che scrivi FinBench [27]. Bench è auto esplicativo. Vale anche in seguito.

## Introduction › Research Questions

### #11 · p. 7 · Correzione · ✓ risolta

> Do different architectures trained on the same data rely on the same features, and are their explanations stable across random seeds?

Di solito quando si fanno le domande di ricerca sono puntuali, non ci sono degli and. Se metti gli and diventano 2 domande. Credo che qui sia sufficiente la prima parte.

Scriviamo: Do different architectures that are trained on the same data also rely over the same features?

### #12 · p. 7 · Correzione · ✓ risolta

> Is the instability data-driven, shared by all models because the inputs carry a weak and changing signal, or model-driven, due to architectures that reach similar accuracy through different internal logic?

Si riesce rendere più chiara? Se uno la legge non capisce subito cosa vuol dire. Secondo me si può riformulare.

### #13 · p. 7 · Correzione · ✓ risolta

> How do attributions translate into allocation decisions, and how fragile is the composition of a top-𝑘 portfolio with respect to small changes in the predictions?

Stessa cosa di prima. Evita gli and.

La dividiamo. Fai la modifica anche in fondo se serve perche' abbiamo le risposte alle domande.

## Introduction › Contributions

### #14 · p. 7 · Correzione · ✓ risolta

> Contributions

Secondo me tutta questa sezione la puoi sviluppare un po' meglio e renderla un po'più corposa.

### #15 · p. 7 · Tagliare · ✓ risolta

> ogether with the documentation of several issues of the reference implementations, among them a label leakage in the evaluation of FactorVAE and errors in the market data.

rimuovi.

### #16 · p. 7 · Correzione · ✓ risolta

> FinBench’s

la reference [27]

### #17 · p. 7 · Correzione · ✓ risolta

> Evidence on reproducibility: training is bit-identical on the same GPU, except for one model with non-deterministic kernels, but across GPU models it differs as much as a change of seed

Rimuoviamo

## Introduction › Structure of the Thesis

### #18 · p. 8 · Correzione

> Structure of the Thesis

Valuterei di unire tutto in un unico testo e rendere tutto molto più discorsivo. Non ha senso per me mettere una sezione per 5 righe.

Prova a propormi una struttura.

### #19 · p. 8 · Correzione · ✓ risolta

_Nota su un punto della pagina (26% da sinistra, 13% dall’alto)._

La list of code non serve

### #20 · p. 8 · Correzione · ✓ risolta

> The experiments come next: the data, the training of 1242 models and its verification against FinBench, the portfolio backtest and the checks on the explanations. The results are then reported and discussed, and the last chapter answers the research questions and discusses limitations and future work

Ci sta indicare la struttura della tesi, ma la devi scrivere come "è divisa in X capitoli dove il primo affronta..." Così è troppo generico

## Background

### #21 · p. 9 · Correzione · ✓ risolta

> : how machine learning is used to forecast stock returns,

Non è meglio scrivere "the problem definition"? e "the six model considered for the analysis". Rendila un po' pù formale.

## Background › Machine Learning for Stock Forecasting › The Forecasting Pipeline

### #22 · p. 9 · Correzione · ✓ risolta

> he survey by Cavalcante et al. [8]

Qui ci va anche FinBench

### #23 · p. 9 · Correzione · ✓ risolta

> investment universe

devi definire che cos'è un investment universe e dopo allora puoi mettere l'esempio.

### #24 · p. 9 · Correzione · ✓ risolta

> The universe matters:

tipici watermarker di claude. Toglili.

## Background › Machine Learning for Stock Forecasting › Task Formulation

### #25 · p. 10 · Correzione · ✓ risolta

> 𝑖,𝑡

non credo sia corretta questa notazione. Controlla nei paper di riferimento.

### #26 · p. 10 · Correzione · ✓ risolta

> andardised across the stocks of the same day

Va bene, ma aggiungi anche come si chiama questa normalizzazione

### #27 · p. 10 · Correzione · ✓ risolta

> Forecasts are finally turned into portfolios; the simplest strategy, and the one this thesis focuses on, is a long-only top-𝑘 portfolio that holds, with equal weights, the 𝑘 stocks with the highest predicted return and is rebalanced every 𝐿 days

Riformulare. È troppo complessa questa frase,

### #28 · p. 10 · Correzione · ✓ risolta

> A relevant precedent comes from empirical asset pricing: comparing linear models, tree ensembles and neural networks trained on the same stock characteristics, Gu et al. [14] found that all methods agree on a small set of dominant predictive signals, namely variations of momentum, liquidity and volatility.

In questa frase non riesco a capire che cosa vuoi dire.

### #29 · p. 10 · Correzione · ✓ risolta

> A relevant precedent comes from empirical asset pricing: c

Claude watermarker, togli.

## Background › Machine Learning for Stock Forecasting › Benchmarking: FinBench

### #30 · p. 11 · Correzione · ✓ risolta

_Nota su un punto della pagina (70% da sinistra, 10% dall’alto)._

all the GPU in the thesis needs to be RTX 5090 32gb DDDR7

### #31 · p. 11 · Correzione · ✓ risolta

> EURO STOXX 50

C'è da definire la sigla direi.

## Background › Forecasting Models

### #32 · p. 11 · Correzione · ✓ risolta

> recent

come all'inizio

### #33 · p. 11 · Correzione · ✓ risolta

> MASTER, MATCC and FactorVAE

Le ref?

### #34 · p. 11 · Correzione · ✓ risolta

> IST, DiscoverPLF and FinFormer

Le ref?

### #35 · p. 12 · Correzione · ✓ risolta

> Temporal encoder

Se metti GRU devi mettere la ref, così come per tutte altre architetture. Ad ogni modo non metterei qua il riassunto della architetture quando prima non le introduci. Semmai va alla fine.

### #36 · p. 12 · Correzione · ✓ risolta

> Model Features Temporal encoder Cross-sectional mechanism Loss Built-in interpretable s

Secondo me ti sei dimenticato di mettere !ht nel latex perchè di solito le tabelle devono stare in alto nella pagina, così come le immagini. Anche la caption mi sembra strano che sia li, di solito sta sopra nelle tabelle.

### #37 · p. 12 · Correzione · ✓ risolta

_Nota su un punto della pagina (35% da sinistra, 24% dall’alto)._

da Section 2.1 etc puoi eliminare, deve essere poco AI, voglio che sia piu simile ad un umano e non serve mettere tutte le descrizioni di tutti i punti.

### #38 · p. 12 · Correzione · ✓ risolta

_Nota su un punto della pagina (24% da sinistra, 25% dall’alto)._

metti a posto la tabella, i punti si accavallano.

### #39 · p. 12 · Correzione · ✓ risolta

_Nota su un punto della pagina (16% da sinistra, 28% dall’alto)._

tutte le reference le voglio di fianco la nome del modello. e il nome del modello centrale nella riga.

## Background › Forecasting Models › Common Building Blocks

### #40 · p. 12 · Correzione · ✓ risolta

> gated recurrent unit (GRU) r

Da dove saltano fuori queste formule? La ref? Non le hai inventate tu.

### #41 · p. 13 · Correzione · ✓ risolta

> ullback–Leibler

La ref?

### #42 · p. 14 · Correzione · ✓ risolta

> FactorVAE and DiscoverPLF, use this machinery to infer latent factors that drive the returns or the inputs. At inference time both replace the sample by its mean, so that their predictions are deterministi

Qua stai spiegando le cose in generale. Se ci sono degli adattamenti particolari andranno dentro la sezione del modello. Non ha senso scriverli qui.

### #43 · p. 14 · Correzione · ✓ risolta

> machinery

Cosa vuol dire?

## Background › Forecasting Models › MASTER

### #44 · p. 14 · Correzione · ✓ risolta

_Nota su un punto della pagina (44% da sinistra, 77% dall’alto)._

puoi togliere l'ultima sentence

### #45 · p. 15 · Correzione · ✓ risolta

_Nota su un punto della pagina (17% da sinistra, 18% dall’alto)._

in generale evitiamo tutti questi tipi di collegamenti, deve essere piu umano, va bene mettere i riferimenti alla bibliografia ma per il resto cerchiamo di scrivere tutto.

### #46 · p. 15 · Correzione · ✓ risolta

> s implemented in FinBench.

Lo puoi togliere. Ad ogni modo per me va bene se fai fede all'implementazione originale in questa parte, così com'è nel paper.

### #47 · p. 15 · Correzione · ✓ risolta

> Implementation.

Stai parlando del background. Questi sono dettagli implementativi.

## Background › Forecasting Models › MATCC

### #48 · p. 16 · Correzione · ✓ risolta

> MATCC [7] adopts the problem formulation of MASTER

Cosa vuol dire? Non c'è la problem formulation nella sezione prima e poi il task semmai è sempre forecasting.

### #49 · p. 16 · Correzione · ✓ risolta

> Its authors argue

Non usare queste forme.

### #50 · p. 16 · Correzione · ✓ risolta

_Nota su un punto della pagina (53% da sinistra, 21% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

### #51 · p. 16 · Correzione · ✓ risolta

> Unlike the attention of MASTER,

togli

### #52 · p. 16 · Correzione · ✓ risolta

> as in MASTER

ripetizione.

### #53 · p. 17 · Correzione · ✓ risolta

> s implemented in FinBench.

uguale a prima

### #54 · p. 17 · Correzione · ✓ risolta

> Implementation.

uguale a prima

## Background › Forecasting Models › FactorVAE

### #55 · p. 18 · Correzione · ✓ risolta

_Nota su un punto della pagina (49% da sinistra, 31% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

### #56 · p. 19 · Correzione · ✓ risolta

> mplementation.

Vedi prima

## Background › Forecasting Models › HIST

### #57 · p. 20 · Correzione · ✓ risolta

_Nota su un punto della pagina (45% da sinistra, 13% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

### #58 · p. 21 · Correzione · ✓ risolta

> Implementation

Vedi prima.

## Background › Forecasting Models › DiscoverPLF

### #59 · p. 22 · Correzione · ✓ risolta

_Nota su un punto della pagina (43% da sinistra, 14% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

### #60 · p. 22 · Correzione · ✓ risolta

> as implemented in FinBench

togli

### #61 · p. 22 · Correzione · ✓ risolta

> Implementation

Vedi prima

## Background › Forecasting Models › FinFormer

### #62 · p. 24 · Correzione · ✓ risolta

_Nota su un punto della pagina (61% da sinistra, 26% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

### #63 · p. 24 · Correzione · ✓ risolta

> s implemented in FinBench.

vedi prima

### #64 · p. 24 · Correzione · ✓ risolta

> Implementation

vedi prima

## Background › Forecasting Models › Summary of the Models

### #65 · p. 25 · Correzione · ✓ risolta

> 2.2.8

in generale, nelle figure mi pare che tu non abbia indicato le loss. Secondo me si possono inserire. È una cavolata, nel senso che secondo me da valore alla figura.

### #66 · p. 25 · Correzione · ✓ risolta

> Summary of the Models

Qua direi che puoi mettere la tabella riassuntiva

## Background › Explainable Artificial Intelligence

### #67 · p. 25 · Correzione · ✓ risolta

> i.e. built into the model structure, or post-hoc, i.e. computed after training; local, i.e. referring to a single prediction, or global, i.e. describing the model as a whole; and model-agnostic, i.e. treating the model as a black box, or model-specific.

Cambia il i.e. ripetuto tutte le volte. diventa una frase pesantissima da leggere.

## Background › Explainable Artificial Intelligence › Perturbation-Based and Surrogate Methods

### #68 · p. 26 · Correzione · ✓ risolta

_Nota su un punto della pagina (57% da sinistra, 22% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

### #69 · p. 26 · Correzione · ✓ risolta

> KernelSHAP

La ref?

## Background › Explainable Artificial Intelligence › Gradient-Based Attribution

### #70 · p. 27 · Correzione · ✓ risolta

> GradientSHAP

La ref? un link?

### #71 · p. 27 · Correzione · ✓ risolta

> Gradient-based methods for PyTorch models are available in the Captum library [20].

ok, questo spostalo sopra dato che lo avevi già scritto.

## Background › Explainable Artificial Intelligence › Attention as Explanation

### #72 · p. 27 · Correzione · ✓ risolta

> Many financial models

è vago.

## Background › Counterfactual Explanations

### #73 · p. 29 · Correzione · ✓ risolta

> Counterfactual Explanations

Da capire se dopo è affrontato, altrimenti è da togliere.

## Design of the Study

### #74 · p. 32 · Correzione · ✓ risolta

> ection 3.1 derives from the research questions the condition that every comparison must satisfy, and the outcomes that would tell a datadriven instability from a model-driven one. The remaining sections explain how the condition is met and how the models are explained. Section 3.2 motivates the choice of the six models, Section 3.3 presents the framework that trains, explains and evaluates them in the same way, Section 3.4 defines what is explained and with which methods, and Section 3.5 introduces the measures that connect the explanations to the allocation decisions

Voglio che smetti di fare questi incipit in cui metti i le section con i numeri e spieghi, non e' una roba da essere umano. sii piu conciso ma spiega in breve

## Design of the Study › Design Rationale

### #75 · p. 32 · Tagliare · ✓ risolta

> (Section 1.2

rimuovi

## Design of the Study › Model Selection

### #76 · p. 33 · Correzione · ✓ risolta

> but they are not directly comparabl

questo non è vero. All'inizio tu scrivi che FinBench standardizza il processo di valutazione, ma qui dici di no. è da riformulare questa frase.

### #77 · p. 33 · Correzione · ✓ risolta

> (Table 3.1).

Secondo me puoi togliere questa tabelle perchè non dice nulla di particolarmente informativo e si può scrivere a parole eventualmente.

### #78 · p. 33 · Tagliare · ✓ risolta

> Having two groups also allows a second comparison, across feature sets, at the level of the feature families, sources and horizons of Section

rimuovi

## Design of the Study › The xaifin Framework

### #79 · p. 34 · Correzione · ✓ risolta

> he notebooks, one per step of the work, which import the package, run it and produce the figures and tables of this thesis

Non c'è bisogno. Concentrati sul package

## Design of the Study › The xaifin Framework › The Model Adapter Interface

### #80 · p. 34 · Correzione · ✓ risolta

> how FinBench trains it: t

se metti i due punti prima non puoi metterlo anche qua.

## Design of the Study › The xaifin Framework › Data Pipelines

### #81 · p. 35 · Correzione · ✓ risolta

> follows the calendar.

Cosa vuol dire?

## Design of the Study › Explaining the Models › Methods

### #82 · p. 37 · Correzione · ✓ risolta

> Question answere

Secondo me manca il ? alla fine delle domande

## Experiments › Data › Investment Universes

### #83 · p. 45 · Correzione · ✓ risolta

_Nota su un punto della pagina (76% da sinistra, 21% dall’alto)._

vengono chiamate extended grid perche i training sono stati fatti su tutto ma per un problema di risorse (GPU) non siamo riusciti a fare XAI sugli universi dell'extend grid se non per qualche piccolo results

## Experiments › Data › Data Quality

### #84 · p. 51 · Correzione · ✓ risolta

_Nota su un punto della pagina (49% da sinistra, 20% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

## Experiments › Issues in the Reference Implementations

### #85 · p. 54 · Correzione

> Issues in the Reference Implementations

Questo lo rivediamo inseme. Non lo metterei così.

### #86 · p. 55 · Correzione

> The label is computed over the lookback 𝑇 instead of the horizon 𝐿, i.e. a 20-day return for (𝑇, 𝐿) = (20, 5)

Questo l'ho avevo già sistemato. Quindi puoi toglierlo.

### #87 · p. 55 · Correzione · ✓ risolta

_Nota su un punto della pagina (60% da sinistra, 30% dall’alto)._

proviamo a metterlo centrato e nella pagina prima

## Experiments › Training the Grid and Reproducing FinBench

### #88 · p. 57 · Correzione · ✓ risolta

> Training the Grid and Reproducing FinBenc

Riduci drasticamente questa sezione. Assumi che sono stati runnati su una sola macchina e va bene così. Non c'è bisogno che riporti le differenze.  Metti i tuoi risultati e va bene così. O al massimo una frase che i risultati delle run sono in linea con quelli riportati nel paper.

### #89 · p. 57 · Correzione · ✓ risolta

> ompares the regression error of these runs with the results published by FinBench at the main horizon; Tables A.1–A.3 in the appendix do the same for the three horizons. Since FinBench’s numbers are averages of its own runs, partly unseeded and, for FactorVAE, computed on leaky predictions, only the order of magnitude is expected to agree. At 𝐿 = 5, 17 of the 30 model–universe pairs agree within 5%, including HIST and DiscoverPLF almost everywhere. Fou

questa roba qui deve essere tutta unita con la tabella nella pagina. non definiamola table 4.9 ma in the table below, se proprio

### #90 · p. 58 · Correzione · ✓ risolta

> are better: MASTER on the DJI (−21%) and on the EURO STOXX 50 (−8%), FactorVAE on the DJI (−8.5%), even though FinBench’s FactorVAE predictions see the labels, and DiscoverPLF on the DJI (−7%). Nine are worse: FinFormer in every universe (+36% to +87%) and MATCC on the DJI (+33%), the S&P 500 (+12%), the EURO STOXX 50 (+10%) and the STOXX Europe 600 (+6.5%). The other horizons give the same picture: 20 of 30 pairs within 5% at 𝐿 = 1 and 18 at 𝐿 = 20, MASTER below FinBench’s error and FinFormer above it at every horizon

fa riferimento al commento 25

### #91 · p. 58 · Correzione · ✓ risolta

_Nota su un punto della pagina (22% da sinistra, 59% dall’alto)._

mettiamo a posto, che sia tutto piu leggibile

### #92 · p. 59 · Correzione · ✓ risolta

_Nota su un punto della pagina (42% da sinistra, 33% dall’alto)._

fa riferimento al commento 25

## Experiments › Benchmarks and Performance Measures

### #93 · p. 62 · Correzione · ✓ risolta

_Nota su un punto della pagina (81% da sinistra, 96% dall’alto)._

va oltre lo spazio consentito.

## Results and Discussion › How Well Do the Models Predict?

### #94 · p. 67 · Correzione · ✓ risolta

> All the models are evaluated on the test years of the rolling protocol with the rank information coefficient (RankIC), the daily Spearman correlation between the scores and the realised returns, averaged over the test yea

Metti le definizioni delle metriche.

### #95 · p. 68 · Correzione · ✓ risolta

> Figure 5.1:

Cavolata mia, metti le due fgure sotto allineate al centro.

## Results and Discussion › What Drives the Predictions?

### #96 · p. 71 · Correzione · ✓ risolta

_Nota su un punto della pagina (55% da sinistra, 81% dall’alto)._

posiziona meglio le tabelle nelle pagine, senza tagliare il testo.

## Results and Discussion › Portfolio Performance and Stability

### #97 · p. 77 · Correzione · ✓ risolta

_Nota su un punto della pagina (50% da sinistra, 10% dall’alto)._

non interrompere il testo.

## Conclusions

### #98 · p. 85 · Correzione · ✓ risolta

_Nota su un punto della pagina (58% da sinistra, 11% dall’alto)._

cerca di non andare nella nuova pagina con l'ultima riga della frase.

## Conclusions › Answers to the Research Questions

### #99 · p. 85 · Correzione · ✓ risolta

> 6.1 Answers to the Research Questions

Deve essere discorsiva per me la conclusione. Piuttosto riprendi le domande dove rispondi nelle sezioni precedenti, ma qui al massimo metterei come unico testo riassuntivo.

## Conclusions › Future Work

### #100 · p. 86 · Correzione · ✓ risolta

_Nota su un punto della pagina (22% da sinistra, 79% dall’alto)._

nuova pagina

## Additional Tables

### #101 · p. 90 · Correzione · ✓ risolta

_Nota su un punto della pagina (46% da sinistra, 23% dall’alto)._

non lasciare la pagine vuota.

### #102 · p. 91 · Correzione · ✓ risolta

_Nota su un punto della pagina (48% da sinistra, 78% dall’alto)._

tabella esce dalla pagina, dividiamola se serve

## References

### #103 · p. 92 · Correzione · ✓ risolta

_Nota su un punto della pagina (56% da sinistra, 93% dall’alto)._

la tebella va fuori dalla pagina

### #104 · p. 93 · Correzione · ✓ risolta

_Nota su un punto della pagina (59% da sinistra, 16% dall’alto)._

mi rimuovi i ringraziamenti.
