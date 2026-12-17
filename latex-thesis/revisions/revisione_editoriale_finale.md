# Revisione editoriale finale della tesi

Istruzioni per Claude sulla versione del 16 dicembre 2026, dopo la [seconda revisione](resoconto_revisione_claude.md). Le righe indicate si riferiscono ai sorgenti prima di questo intervento. Per ritrovare i punti dopo una modifica, usa i titoli delle sezioni e le espressioni citate.

## Perimetro dell'intervento

Intervieni solo sul testo inglese della tesi, sui rimandi e sull'impaginazione LaTeX. Esegui prima le correzioni di significato, poi la revisione stilistica e infine i controlli sul PDF. Le frasi in inglese sono proposte da integrare nel contesto.

- Mantieni invariati codice, dati, esperimenti, risultati, valori numerici, formule, grafici e contenuto quantitativo delle tabelle. Non rilanciare analisi o generatori. Se un dubbio richiede un ricalcolo, segnalalo nel riepilogo finale.
- Conserva l'eccezione di FactorVAE già documentata. La label copre il lookback $T$ e il portafoglio si ribilancia ogni $L$ giorni. Mantieni descrittive le conclusioni sulla capacità predittiva. Le prime due questioni del §9 del resoconto sono chiuse per questa revisione.
- Mantieni la struttura in sei capitoli, l'ordine e il testo delle sei domande di ricerca, le label e le chiavi bibliografiche. Lascia invariati il §4.3 *Issues in the Reference Implementations* e la sua tabella, riservati a Luca e al relatore.
- Non modificare i file in `review/`, le note del relatore, i resoconti precedenti o le risposte alle note. Non fare commit e non annullare modifiche già presenti nella working tree.

## 1. Correzioni di significato e coerenza interna

### 1.1 Insiemi di esperimenti e calendario delle spiegazioni

[Capitolo 4](../chapters/04_experiments.tex), §4.1.2, righe 74–81, e §4.8, riga 426. [Capitolo 3](../chapters/03_design.tex), righe 78 e 179. [Conclusioni](../chapters/06_conclusions.tex), riga 11.

- [ ] Sostituisci sia *nested sets of runs* sia *Each set is contained in the previous one*. La *full grid* comprende 1.242 run su cinque universi. La *explained grid* ne comprende 756 su tre universi. Dalla *explained grid* si ricavano due sottoinsiemi che si sovrappongono. La *core grid* comprende 252 run a $L=5$. Le 54 run di valutazione coprono tutti e tre gli orizzonti per il seed 42 e l'anno di test 2022. Usa una formulazione come la seguente.

  > The experiments are organised into four sets of runs.

  Dopo l'elenco, conserva l'indicazione su quali risultati si riferiscono alla *core grid* e introducila così.

  > The core grid and the evaluation subset are both drawn from the explained grid. They overlap at the nominal five-day horizon for seed 42 and test year 2022.

- [ ] Distingui la frequenza delle spiegazioni dalla frequenza del ribilanciamento. Correggi *on the days on which its portfolio trades*, *every rebalance date* e le formulazioni equivalenti nei riepiloghi. Evita di garantire date disponibili identiche per ogni run.

  > Explanations are computed on a common five-trading-day schedule across all forecasting horizons. Portfolios are rebalanced every $L$ trading days.

- [ ] Nel confronto fra le due frequenze di campionamento del §3.4, sostituisci *342 core runs* con *342 runs included in the sampling comparison*. Conserva i valori riportati. Il termine *core* è già riservato alle 252 run dell'analisi principale.
- [ ] Nel §4.8 separa i due obiettivi delle attribuzioni, *score* e *top-$k$ margin*, dalle grandezze osservate dopo la permutazione, RankIC e composizione del portafoglio. Evita di estendere *for both targets* indistintamente a tutti i metodi.

### 1.2 Come descrivere l'accordo tra modelli, seed e portafogli

[Introduzione](../chapters/01_introduction.tex), riga 16. [Risultati](../chapters/05_results.tex), §§5.3–5.5, righe 76–82, 98 e 121–123. [Conclusioni](../chapters/06_conclusions.tex), riga 13.

- [ ] Usa la definizione del §3.5. L'indice di Jaccard divide la dimensione dell'intersezione per quella dell'unione, $|A\cap B|/|A\cup B|$. *Share between 4% and 49% of the stocks they hold* suggerisce come denominatore le posizioni di un solo portafoglio. Conserva percentuali ed estremi, indicando esplicitamente la metrica.

  > Across models and investment universes, the mean Jaccard similarity between portfolios built from different seeds of the same model ranges from 4% to 49%.

- [ ] Applica lo stesso criterio ai confronti fra modelli, alle singole coppie e ai portafogli casuali nel §5.5. Mantieni distinti Jaccard, turnover e quota di posizioni fragili. Il 46–77% riferito alla fragilità ha effettivamente come denominatore le posizioni detenute.
- [ ] Elimina *share on average one feature in their top ten* e la frase equivalente nelle conclusioni. Dal Jaccard medio di 0,09 non si ricava direttamente il numero medio di feature comuni. Controlla anche il nome della metrica per il confronto delle top ten nel §5.4. Non convertire gli indici in nuovi conteggi.

  > For models in the same feature group, the mean Jaccard similarity between their top-ten feature sets is 0.09.

### 1.3 Integrated Gradients, baseline e affidabilità

[Capitolo 3](../chapters/03_design.tex), §3.3, riga 45, §§3.4.3–3.4.4 e riepilogo. [Capitolo 4](../chapters/04_experiments.tex), §4.9, righe 443–447.

- [ ] Limita *the inputs of the other stocks … are held fixed* al percorso per singolo titolo. Nel percorso congiunto variano gli input di tutti i titoli della giornata. Per ciascun titolo si conservano le derivate del suo score rispetto ai suoi input. Usa questa distinzione anche quando presenti il metodo principale.
- [ ] Al §3.4.3 presenta l'invarianza esatta al riscalamento come idealizzazione che trascura il termine di stabilizzazione della normalizzazione. Mantieni l'esempio numerico. Evita di attribuire all'implementazione un salto certo all'origine o gradienti necessariamente divergenti. Circoscrivi le affermazioni sulla convergenza alle baseline e ai passi di integrazione provati.

  > Layer normalisation makes the feature extractor approximately invariant to positive rescaling over much of the integration path. Near the zero baseline, the numerical stabilisation term becomes relevant and the gradients can change rapidly.

- [ ] Nel paragrafo *Choices* del §4.9 sostituisci *it is faithful in every evaluated run*. Specifica quale prova sostiene ciascun risultato. Tieni separati percorso di integrazione, modalità di cancellazione degli input e confronto con reti inizializzate casualmente.

  > IG outperformed random deletion in all 54 runs when inputs were removed one stock at a time and in 49 of 54 runs when inputs were removed across the entire cross-section.

- [ ] Nello stesso paragrafo sostituisci *its net family shares coincide with the exact Shapley values*. La correlazione di rango media di 0,99 riguarda l'ordinamento delle famiglie. Evita di concludere che le quote numeriche coincidano. Per il controllo con pesi casuali descrivi la somiglianza osservata senza quantificare un effetto causale dell'architettura.

  > The rankings of feature families based on net IG shares closely agree with those obtained from exact Shapley values.

### 1.4 Portata delle conclusioni

[Introduzione](../chapters/01_introduction.tex), righe 14–32. [Disegno dello studio](../chapters/03_design.tex), §3.1, righe 10–20. [Risultati](../chapters/05_results.tex), §5.4 e §5.8. [Conclusioni](../chapters/06_conclusions.tex), righe 13–17.

- [ ] Allinea il §3.1 alla domanda RQ3 già approvata, *To what extent does attribution instability vary across forecasting models?* Presenta il segnale debole e le scelte di modellazione come possibili interpretazioni. Il confronto misura variazioni tra modelli e tra seed. I modelli di un gruppo condividono il set principale di feature e possono differire per input ausiliari, ordinamento, training e target.

  > The study examines how the stability of feature attributions varies across forecasting models and random initialisations. These comparisons help assess which patterns are consistent with a weak predictive signal and which vary across models.

- [ ] Sostituisci *the two gradients coincide* e *explaining why a stock is in the portfolio is therefore the same as explaining its score*. Spearman e sovrapposizione delle top ten descrivono le graduatorie aggregate. Non dimostrano l'identità delle derivate o delle spiegazioni locali. Allinea il riepilogo e le conclusioni.

  > Across all six models, the global feature rankings obtained from the score and the top-$k$ margin are nearly identical.

- [ ] Definisci RankIC al primo uso come correlazione di rango di Spearman tra score previsti e rendimenti realizzati nella sezione trasversale dei titoli. Nei confronti fra tutti i modelli usa *at the nominal five-day horizon* per $L=5$. Per FactorVAE conserva la precisazione sul target a $T=20$ giorni in questa configurazione.
- [ ] Dove trovi *no measurable skill* o un'espressione equivalente, preferisci una descrizione della stima, ad esempio *mean RankIC is close to zero*. Mantieni la distinzione tra risultati descrittivi e test inferenziali.

## 2. Chiarezza, stile e rimandi

### Abstract e introduzione

[Abstract](../chapters/00_abstract.tex) e [Introduzione](../chapters/01_introduction.tex).

- [ ] Riduci l'abstract da circa 350 parole a indicativamente 250–280, organizzate in tre paragrafi su problema e obiettivo, metodo e copertura, risultati e implicazioni. Taglia prima gli elenchi estesi. Conserva `\chapter*{Abstract}` e `\addcontentsline{toc}{chapter}{Abstract}`.
- [ ] Uniforma *We compute* e *We assess* alla voce del resto della tesi, per esempio usando *The study examines…*. Distingui le 1.242 run di training dalle 756 con spiegazioni. Per la scomposizione della varianza a $L=5$ conserva Alpha158 con seed 43% e modello 10%, Alpha360 con seed 27% e modello 49%. Il fattore *model* comprende tutte le differenze tra modelli.
- [ ] Accorcia *Contributions* evitando di ripetere il protocollo sperimentale. Mantieni il link al repository, la struttura della tesi e le sei label nell'ordine attuale, `rq:features`, `rq:agreement`, `rq:diagnosis`, `rq:periods`, `rq:allocation`, `rq:fragility`.

### Capitoli centrali

[Background](../chapters/02_background.tex), [Design](../chapters/03_design.tex), [Experiments](../chapters/04_experiments.tex) e [Results](../chapters/05_results.tex).

- [ ] Rendi dirette le aperture dei capitoli 2–5. Nel capitolo 4 sostituisci *checks the explanations pass*, che anticipa un successo generalizzato, con una formulazione neutra.

  > This chapter describes the datasets, the training protocol, the portfolio backtest and the evaluation of the explanations.

- [ ] Nel capitolo 2, intorno alle righe 197, 283 e 321, chiarisci il soggetto di *The authors observe*, *Its authors distinguish* e *They propose instead to*. Quando descrivi un meccanismo, usa il modello come soggetto. Mantieni attribuzione e citazione per le affermazioni degli autori.
- [ ] Usa inglese britannico uniforme. Rivedi caso per caso gli incisi con `i.e.` e le espressioni temporali vaghe. Nel §5.2 e in [res_inputs.tex](../tables/res_inputs.tex) preferisci *last trading day* o *last five trading days* solo dove corrispondono alla finestra descritta. Evita sostituzioni globali di *recent* e *recently*.
- [ ] Nel capitolo 4, riga 215, elimina *and are listed among the limitations* se i due casi non sono elencati nel §6.1. Mantieni la descrizione di `ORRON.ST` e Signature Bank nel paragrafo sui dati.
- [ ] Nel §5.5 inserisci un richiamo testuale alla figura con label `fig:pf_equity` prima del relativo ambiente `figure`. Verifica gli universi con la didascalia. Usa il riferimento dinamico.

  `Figure~\ref{fig:pf_equity} shows the cumulative performance of the portfolios on the DJI and the NASDAQ-100 over the test period.`

### Conclusioni

[Capitolo 6](../chapters/06_conclusions.tex), §§6.1–6.2.

- [ ] Mantieni un testo discorsivo che risponda alle sei RQ. Dividi *Limitations* in tre paragrafi dedicati rispettivamente ad affidabilità delle spiegazioni, comparabilità dei modelli e limiti dei dati e dei portafogli.
- [ ] Sostituisci *This is a hypothesis that the fragility measure of this thesis allows to test directly* con *The proposed fragility measure provides a direct way to test this hypothesis.*
- [ ] Chiudi richiamando il contributo delle spiegazioni alla lettura della stabilità delle decisioni. Lascia le proposte di *Future Work* al condizionale e non presentarle come verifiche già eseguite.

## 3. Indice, bibliografia e impaginazione

### Destinazioni dei collegamenti nel PDF

[main.tex](../main.tex), in particolare righe 256–260. Nella versione di partenza questi collegamenti rinviano alla pagina precedente. I numeri sono quelli stampati sulla pagina. Dopo le modifiche usa i titoli come riferimento, perché la paginazione può cambiare.

| Voce | Pagina del titolo | Destinazione iniziale del link |
|---|---:|---:|
| 2.2.2 MASTER | 10 | 9 |
| 2.2.8 Summary of the Models | 19 | 18 |
| 2.3 Explainable Artificial Intelligence | 20 | 19 |
| 2.4 Explainability for Time Series | 23 | 22 |
| 3.5 Measures of Allocation Stability | 36 | 35 |
| 4.1.6 Redundancy among Alpha158 Features | 46 | 45 |
| 4.2 Training as in the Reference Code | 48 | 47 |
| 4.8 Cost and Scope of the Explanations | 55 | 54 |
| 5.4 Attributions of the Score and of Portfolio Membership | 69 | 68 |
| 6.2 Future Work | 80 | 79 |
| References | 88 | 87 |

- [ ] Per *References*, l'ancora attuale rimanda all'ultima tabella dell'appendice. Rimuovi l'inserimento manuale della voce nell'indice e sostituisci la chiamata con `heading=subbibliography`. Mantieni un solo `\clearpage` prima della bibliografia. Prova il blocco seguente e verifica che compaia una sola voce *References*, con lo stesso titolo sulla pagina.

```latex
\clearpage
\printbibliography[heading=bibintoc,title={References}]
```

- [ ] Per le altre voci verifica dove viene creata l'ancora rispetto al salto di pagina del titolo. Controlla l'interazione di `hyperref` e `titlesec` prima di modificare il preambolo. Evita correzioni basate su numeri di pagina fissi. Ricontrolla indice cliccabile e segnalibri dopo la compilazione finale.
- [ ] Prova a rimuovere il `\clearpage` immediatamente prima di *Summary* nel capitolo 5, riga 161. Mantieni la modifica solo se riduce lo spazio vuoto senza spostare figure o tabelle sotto una sezione errata.
- [ ] Controlla visivamente le figure 2.1, 2.2, 2.4 e 2.6, le pagine delle conclusioni e l'[appendice](../chapters/98_appendix.tex). Verifica leggibilità, margini, didascalie e rimandi. Conserva le didascalie delle tabelle sopra le tabelle e i pannelli centrati della figura 5.1.
- [ ] Tieni separata la verifica manuale dei record bibliografici su DBLP. Non eliminare automaticamente le chiavi non citate `ates2021counterfactual` e `mothilal2020explaining`. Non dichiarare verificati record o fonti che non hai consultato.

## 4. Verifica e consegna

- [ ] Dalla cartella `latex-thesis/` esegui `latexmk -pdf main.tex` con Biber fino alla stabilizzazione dei riferimenti. Controlla `main.log` e `main.blg` per errori, citazioni o riferimenti indefiniti, label o destinazioni duplicate e box fuori margine.
- [ ] Apri il PDF finale. Verifica le destinazioni dell'indice, i richiami alle sei RQ, il nuovo riferimento a `fig:pf_equity` e il passaggio dall'appendice alla bibliografia. Non imporre il numero di pagine della versione iniziale.
- [ ] Confronta le modifiche con lo stato iniziale, includendo i sorgenti non tracciati come `chapters/00_abstract.tex`. Esegui `git diff --check` e `git status --short`. Controlla che i dati riportati e il materiale escluso dall'intervento siano rimasti invariati.
- [ ] Restituisci in chat un riepilogo dei file modificati, dei controlli effettivamente svolti e dei punti rimasti aperti. Se una verifica non è eseguibile, indica quale e perché.
