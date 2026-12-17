# Resoconto della seconda revisione

Questo documento risponde a [revisione_claude.md](revisione_claude.md). Le modifiche sono del 16 dicembre 2026 e la numerazione delle note segue [il file del relatore](../review/attachments/Tesi_Luca_Villani-note.md). Non è stato fatto alcun commit. I file del lettore in `latex-thesis/review/` sono rimasti invariati, così come dati, codice di training, checkpoint e risultati salvati.

## In sintesi

- La tesi compila con `latexmk -pdf main.tex` e Biber in 97 pagine, senza errori, citazioni o riferimenti indefiniti, label duplicate o overfull box.
- L'eccezione di FactorVAE, con label sul lookback $T$ invece che sull'orizzonte $L$ nelle 207 run, è documentata nel capitolo 4. È richiamata nelle metriche, nelle caption e nei limiti.
- Le affermazioni di significatività sono state ridotte a indicazioni descrittive.
- Il fattore *model* è descritto come l'insieme delle differenze tra modelli, non come effetto dell'architettura.
- I numeri di run (1.242, 756, 252, 54) sono definiti una volta nel capitolo 4 e resi coerenti in abstract, introduzione e conclusioni.
- Restano aperte quattro decisioni, elencate alla fine.

## 1. Controlli sui dati e sul codice

Prima di modificare il testo sono stati verificati i fatti su cui si basa la revisione.

| Controllo | Fonte | Esito |
|---|---|---|
| Orizzonte della label di FactorVAE | `training.label_horizon` nei 1.242 `config.json` sotto `code/results/Regression/` | 5, 20 e 60 giorni per $L$ = 1, 5 e 20, con 69 run ciascuno (207 in tutto). Gli altri cinque modelli usano $L$ (1.035 run). |
| Frequenza di ribilanciamento | `code/xaifin/portfolio/topk.py`, `rebalance_periods(..., pred_len)` | Ogni $L$ giorni lavorativi per tutti i modelli. FactorVAE a $L = 5$ ribilancia ogni settimana con una previsione a 20 giorni. |
| Label usata nelle metriche di FactorVAE | `code/xaifin/training/rolling.py` | IC, RankIC ed errori sono calcolati sulla label su $T$ giorni. |
| Conteggi con $\lvert\mathrm{RankICIR}\cdot\sqrt{252/L}\rvert \geq 2$ | `code/results/analysis/metrics_summary.csv` | FactorVAE: 18→1, 21→0 e 13→3 con l'orizzonte effettivo. Per gli altri modelli a $L = 5$ i conteggi vanno da 0 a 3. |
| Definizioni delle metriche | `code/xaifin/training/metrics.py` | Ranghi medi per i pari merito. ICIR e RankICIR usano la deviazione standard campionaria. MSE e MAE sono calcolati su tutte le coppie titolo-giorno. |
| Copertura delle spiegazioni | `code/results/xai/` | 756 run distinte per IG, Saliency, Shapley, LIME e permutazione: 252 per orizzonte, 90 per DJI e NASDAQ-100 e 72 per EURO STOXX 50. Pesi intrinseci su 378 run (MASTER, MATCC, FinFormer). Valutazione su 54 run. **Nessuna run di S&P 500 o STOXX 600 è spiegata.** |
| GPU | campo `device` dei `config.json` | 117 run su RTX 5090 e 1.125 su H200. |
| Varianza della famiglia trend | `latex-thesis/tables/res_variance.tex` | 59%, non 60%. |
| Grafo statico di FinFormer | `load_sector_graph` in `code/xaifin/data/loading.py` e file `*_sector_industry_matrix.npz` | Prime 11 matrici di relazione unite con *max > 0*. Su NASDAQ-100, S&P 500, SX5E e SXXP sono gli 11 settori GICS. Sul DJI sono 9 settori più 2 industrie. |
| Loss di DiscoverPLF | paper (TKDE 2024, §IV) e `code/finbench/Regression/DiscoverPLF/train.py` | Il paper usa MSE della previsione + ricostruzione + KL. La previsione del latente successivo riempie i passi saltati dalla dilatazione. Il termine sulla dinamica latente, il fattore 0,05 e il coefficiente crescente del KL sono aggiunti dal codice. |
| Loss di FactorVAE | paper (AAAI 2022, eq. 17) e `module.py` di FinBench | Il paper usa NLL + γ·KL. Il codice usa MSE della ricostruzione + KL con peso 1. |
| Grafo nel paper di FinFormer | paper (IEEE BigData 2023) | Classificazione Shenwan di secondo livello. |
| Tabelle dell'appendice | `tables/finbench_*_horizons.tex` | Contengono anche $L = 5$, quindi le tabelle del corpo erano duplicate. |

## 2. Modifiche per sezione della revisione

### 2.1 FactorVAE e significatività (note 63 e 65)

- [x] Nuovo paragrafo *The FactorVAE exception* in *Prediction Target* e nuova Tabella `tab:data_target` con $T$, $L$ nominale, orizzonte effettivo e numero di run. Il paragrafo distingue l'orizzonte della label dalla frequenza di ribilanciamento e dichiara che $L$ indica l'orizzonte nominale.
- [x] In §5.1 la statistica $\mathrm{RankICIR}\cdot\sqrt{252/L}$ è presentata come correzione approssimata. Non equivale a campionare periodi disgiunti e non tiene conto della dipendenza tra titoli né del numero di run. I conteggi sono descrittivi, compresa la sensibilità di FactorVAE all'orizzonte effettivo. È stata tolta l'affermazione sulle «non-overlapping weeks».
- [x] Lo stesso trattamento vale per il paragrafo sugli orizzonti (L = 1 e L = 20).
- [x] Le caption delle tabelle e figure che confrontano i sei modelli a $L = 5$ specificano che per FactorVAE $L$ è nominale. Le tabelle sono `res_inputs`, `res_agreement`, `res_agreement_models`, `res_variance`, `pf_performance` e `pf_fragility`. Le figure sono 5.1, 5.2, `pf_equity` e `pf_fragility_scatter`.
- [x] L'eccezione è richiamata nei limiti (capitolo 6) e nell'introduzione dell'appendice.
- [x] Il riepilogo del capitolo 5 non descrive più tutti i modelli come predittori del rendimento settimanale.

### 2.2 Copertura degli esperimenti (note 2, 10 e 67)

- [x] Nel capitolo 4, *Rolling Protocol*, sono definiti quattro insiemi annidati: *full grid* (1.242), *explained grid* (756), *core grid* (252) ed *evaluation runs* (54). Per ognuno è indicato l'uso nel testo. Gli universi europei hanno quattro anni di test, quelli statunitensi cinque.
- [x] La colonna *Role* della tabella degli universi usa *full grid* al posto di *extended grid*.
- [x] Abstract, Contributions, costo delle spiegazioni, sintesi del capitolo 4, confronto degli orizzonti nel capitolo 5 e apertura del capitolo 6 sono allineati.
- [x] Sono stati eliminati «Every run is explained» e i TODO superati, cioè quello sugli orizzonti L = 1, 20, quello sulle ore GPU e il commento R5 a fine paragrafo nel capitolo 5.
- [x] I controlli di fedeltà (deletion) sono separati dalla sensibilità ai pesi (sanity check). È esplicito che MASTER (0,87), MATCC (0,71) e HIST (0,98) non dipendono in misura sostanziale dai pesi appresi.
- [x] L'abstract usa la formulazione proposta nella revisione.

### 2.3 Varianza, comparabilità e interpretazione (note 8, 10, 12, 56, 64 e 67)

- [x] L'abstract, il §5.3, il riepilogo del capitolo 5 e le conclusioni riportano entrambi i gruppi: Alpha158 con seed al 43% e modello al 10%, Alpha360 con seed al 27% e modello al 49%. Trend è corretto a 59%.
- [x] *Model* è definito come insieme delle differenze tra modelli: architettura, input ausiliari, ordine delle colonne, loss, schedule, regola di selezione e, per FactorVAE, target. La caption di `res_variance` lo specifica.
- [x] I confronti delle singole feature sono indicati come interni al gruppo. Tra gruppi si confrontano le tre famiglie comuni, le fonti e gli orizzonti.
- [x] Correzioni nel capitolo 2:
  - «directly comparable models» è diventato «three models that receive the same input features»;
  - il research gap non parla più di «identical data».
- [x] Correzioni nel capitolo 3:
  - tolto «keeps everything else fixed»;
  - tolto «identical inputs»;
  - tolto «controlled randomness only»;
  - in *The unit* sono indicati sei modelli che mescolano i titoli, non cinque;
  - finestre di 20 × 220 negli USA e 20 × 199 in Europa.
- [x] Correzioni nei capitoli 1, 4 e 6: tolti gli usi di «identical» e di «the architecture» quando si intendeva il modello.
- [x] Il confronto tra GPU è stato tolto dal paragrafo sul costo delle spiegazioni. La possibile variabilità numerica tra seed è indicata nei limiti.
- [x] La diagnosi è riformulata nei capitoli 3, 5 e 6. I tre esiti sono letture delle evidenze, non test. La decomposizione non identifica una causa unica.
- [x] La quota di posizioni fragili è distinta dal cambiamento osservato tra seed e dal turnover tra ribilanciamenti. La correlazione 0,96 è presentata come associazione su 18 coppie modello-universo.

## 3. Introduzione, RQ e conclusioni (note 7–14 e 67)

- [x] Le sei RQ usano le formulazioni proposte e mantengono chiavi e ordine. La frase su RQ3 confronta la variabilità tra seed con quella tra modelli. Per RQ4 la performance nei regimi fa da contesto.
- [x] Le aperture «This section answers RQx» nel capitolo 5 sono sostituite da richiami integrati nel testo con `\ref{rq:...}`.
- [x] La motivazione presenta il confronto tra segnale debole e scelte di modellazione come interpretazione delle evidenze. Il 48–59% descrive i segni dei rendimenti; la capacità predittiva è documentata con i RankIC (da −0,008 a +0,008).
- [x] Quattro contributi:
  - framework verificato, con test di equivalenza, 1.242 run e 756 spiegate;
  - affidabilità delle spiegazioni, cioè deletion su 54 run e sanity check;
  - stabilità delle attribuzioni, cioè decomposizione della varianza;
  - fragilità dei portafogli.
- [x] Il link GitHub, la citazione di FinBench e il paragrafo discorsivo sui sei capitoli sono mantenuti.
- [x] Nelle conclusioni è stato tolto *Answers to the Research Questions*; non c'erano altri rimandi a `sec:conc_answers`. Il capitolo si apre con quattro paragrafi di sintesi che collegano performance, attribuzioni, variabilità e portafogli, seguiti da *Limitations* e *Future Work*.
- [x] I limiti trattano:
  - i sanity check;
  - le differenze tra Alpha158 e Alpha360;
  - FactorVAE;
  - le differenze tra modelli oltre l'architettura;
  - l'assenza di test inferenziali;
  - la variabilità numerica;
  - il survivorship;
  - i costi di transazione;
  - gli universi grandi non spiegati.
- [x] L'aggregazione di più seed è presentata come ipotesi da testare. I controfattuali restano tra i lavori futuri con `wachter2018counterfactual`.
- [x] Nota 55: nel capitolo 4 il vincolo sulle perturbazioni correlate è riferito a un'analisi controfattuale futura.

## 4. Background e dettagli implementativi

### 4.1 Notazione e modelli (note 19–21 e 34–47)

- [x] Notazione con giorno e orizzonte: $\tilde r_{i,t}^{(L)}$ (eq. `eq:rw_return`) e $r_{i,t}^{(L)}$ (nuova eq. `eq:rw_label`). Il prezzo rettificato e le statistiche trasversali del giorno sono definiti, e l'abbreviazione $\tilde r_i, r_i$ è dichiarata. La distinzione tra l'origine di MASTER e quella di FinBench è mantenuta.
- [x] Normalizzazione, metriche e portafoglio sono in paragrafi brevi separati.
- [x] MATCC: «At each time step, the model uses only the current and preceding observations.»
- [x] La riduzione di Alpha158 a 157 feature e l'approssimazione del VWAP sono state spostate nel capitolo 4, §*Input Features*.
- [x] FinFormer usa *predefined industry graph* nel testo e nella Figura 2.6, con il riferimento alla classificazione Shenwan. Nel capitolo 4 il paragrafo *Relational inputs* descrive `load_sector_graph` e il caso del DJI.
- [x] Il paragrafo *Architectures* è sostituito dalla Tabella 4.8 (`tab:fw_arch`), che riporta dimensioni, iperparametri e scelte dell'implementazione, più un paragrafo sugli input relazionali.

### 4.2 Schemi e Tabella 2.1 (note 28–31, 48–49 e 66)

- [x] Le loss sono allineate:

  | Modello | Background (paper) | Implementazione (Tabella 4.7) |
  |---|---|---|
  | FactorVAE | NLL + weighted KL | MSE della ricostruzione + KL (peso 1) |
  | DiscoverPLF | MSE della previsione + ricostruzione + KL | MSE + 0,05 × (ricostruzione + KL pesato + dinamica latente) |
  | FinFormer | −CCC | −CCC |

- [x] Figura 2.5: il blocco della dinamica latente descrive l'accoppiamento tra latenti osservati e previsti. La loss non conta più due volte lo stesso termine e la caption è aggiornata.
- [x] La Figura 2.3 è stata ridisegnata. Il percorso di training (tratteggiato, fattori posteriori) porta alla loss NLL + γ·KL, quello di inferenza (fattori a priori) porta allo score. Le etichette sono spostate sui tratti verticali per evitare sovrapposizioni; il risultato è stato controllato sul PDF.
- [x] La Tabella 2.1 resta dopo i sei modelli, con caption sopra.
- [x] Tutti i float attivi usano `[!htb]`, sia nei capitoli sia nelle tabelle generate e nei due script generatori. La Figura 5.1 ha ancora i pannelli inferiori centrati.

### 4.3 Citazioni (note 1, 26–31 e 51–54)

- [x] Le citazioni alla prima introduzione ci sono:
  - GRU: `cho2014learning`, `chung2014empirical`;
  - attention: `vaswani2017attention`;
  - VAE ed ELBO: `kingma2014auto`;
  - KL: `kullback1951information`;
  - KernelSHAP: `lundberg2017shap`;
  - CCC: **nuova** `lin1989concordance` (Biometrics 45(1):255–268, 1989).
- [x] GradientSHAP: tolto «proposed with SHAP». È descritto il campionamento delle baseline e dei punti sul percorso, con note a piè di pagina per Captum e per il `GradientExplainer` di SHAP. È esplicito che la saliency non usa una baseline.
- [x] `dblp_checklist.md`: aggiunte `cho2014learning`, `chung2014empirical`, `kullback1951information` e `lin1989concordance`, tutte **non verificate**. Il conteggio delle voci è aggiornato da 46 a 50. Il controllo anti-bot di dblp non è stato aggirato.

## 5. Esperimenti, risultati e stile (note 4–6, 18, 37, 50 e 64–65)

- [x] *Training the Grid and Reproducing FinBench* è ridotta a due paragrafi. Le tabelle duplicate `finbench_regression` e `finbench_portfolio` non sono più incluse nel corpo, ma i file restano. Il testo rimanda alle tabelle per orizzonte dell'appendice, che contengono anche $L = 5$.
- [x] Lo scarto MSE è descritto senza presentare FinFormer come unica eccezione:
  - MASTER, FactorVAE, HIST e DiscoverPLF stanno entro il 5% in 16 coppie su 20;
  - MATCC ha un errore più alto in tutti gli universi (+1% / +33%);
  - sul DJI gli scarti sono −21,5% per MASTER e +32,8% per MATCC;
  - FinFormer ha +36% / +87%.

  La spiegazione basata sulla scala del CCC è stata tolta.
- [x] Il confronto top-5 con FinBench è distinto dal protocollo principale ($k$ = 5 sul DJI e 10 altrove). Otto coppie su nove stanno entro circa due punti; fa eccezione HIST sul NASDAQ-100.
- [x] Le definizioni complete di IC, RankIC, ICIR, RankICIR, MSE e MAE sono in apertura del capitolo 5.
- [x] Tutti i titoletti enfatici dei capitoli 5 (25 paragrafi e 4 sezioni) sono stati sostituiti con descrizioni precise. Per esempio:
  - *Predictive Performance*;
  - *Attribution stability across consecutive training windows*;
  - *Comparison between intrinsic weights and feature attributions*;
  - *Variability of the Attributions within and between Models*.

  «No architecture has a logic of its own» è diventato *Stable but model-specific explanations*.
- [x] Correzioni di stile:
  - «The authors argue» (HIST) riformulato;
  - «recent range» e «most recent prediction» sostituiti;
  - ridotti gli «i.e.» ripetuti nei capitoli 2, 3 e 4;
  - eliminate frasi a effetto come «the families decide which stocks are held, but not whether holding them pays» e «training luck».

## 6. File modificati

| File | Modifiche |
|---|---|
| `latex-thesis/chapters/00_abstract.tex` | Riscritto (file non tracciato da git). |
| `latex-thesis/chapters/01_introduction.tex` | Motivazione, RQ, contributi. |
| `latex-thesis/chapters/02_background.tex` | Notazione, MATCC, FactorVAE (testo e Figura 2.3), DiscoverPLF (testo e Figura 2.5), FinFormer (testo e Figura 2.6), Tabella 2.1, GradientSHAP, formulazioni. |
| `latex-thesis/chapters/03_design.tex` | Razionale, selezione, store, *The unit*, pesi intrinseci, riepilogo. |
| `latex-thesis/chapters/04_experiments.tex` | Insiemi di run, feature, target FactorVAE con Tabella 4.4, Tabella 4.8, input relazionali, sezione FinBench, costi, valutazione, riepilogo. |
| `latex-thesis/chapters/05_results.tex` | Riscritto. |
| `latex-thesis/chapters/06_conclusions.tex` | Riscritto. |
| `latex-thesis/chapters/98_appendix.tex` | Nota su FactorVAE e sul top-5. |
| `latex-thesis/bibliography.bib` | Aggiunta `lin1989concordance`. |
| `latex-thesis/notes/dblp_checklist.md` | Quattro voci da verificare. |
| `latex-thesis/tables/{res_inputs,res_agreement,res_agreement_models,res_variance,pf_performance,pf_fragility}.tex` | Note sulle caption. |
| `latex-thesis/tables/*.tex` | `[!htb]`. |
| `code/scripts/thesis_figures.py` | Costanti `NOMINAL_NOTE` e `MODEL_NOTE` nelle caption e `[!htb]`. |
| `code/scripts/compare_finbench.py` | `[!htb]`. |
| `latex-thesis/main.pdf` | Ricompilato. |

## 7. Verifiche eseguite

- [x] `latexmk -pdf main.tex` con Biber: exit 0, 97 pagine. In `main.log` non ci sono errori, riferimenti o citazioni indefinite, label duplicate o overfull box. Un overfull di 1,4 pt nella Tabella 4.8 è stato corretto allargando la colonna.
- [x] Le sei label `rq:...` sono definite nel capitolo 1 e tutte richiamate nel capitolo 5. Non ci sono riferimenti alle tabelle tolte dal corpo né a `sec:conc_answers`.
- [x] Le occorrenze di 1.242, 756, 252 e 54 sono state controllate nel loro contesto.
- [x] `git diff --check` è pulito sui sorgenti.
- [x] Controllo visivo nel PDF di abstract, Figure 2.3 e 2.5, Tabella 2.1, Tabelle 4.3–4.5, pagina con Figura 4.1 e Tabella 4.5, Tabella 4.8 e Figura 5.1.
- [x] Il file `00_dedication.tex` era stato modificato per errore da `sed`, solo nei fine riga, ed è stato ripristinato.

## 8. Limiti di questa revisione

- La descrizione di GradientSHAP si basa sulla conoscenza delle due implementazioni. Le pagine di Captum e SHAP citate nella revisione **non sono state aperte**: conviene una rilettura.
- `lin1989concordance` è scritta a mano e non verificata su dblp.
- Gli script generatori sono stati aggiornati ma **non rilanciati**. I `.tex` generati sono stati modificati a mano con lo stesso testo, quindi una rigenerazione darebbe lo stesso risultato.
- Non sono state controllate visivamente le figure 2.1, 2.2, 2.4 e 2.6 (modificata solo l'etichetta del grafo in 2.6), né le pagine delle conclusioni e dell'appendice. La compilazione su quelle pagine è comunque pulita.
- Nessun nuovo esperimento o ricalcolo è stato eseguito.

## 9. Decisioni ancora richieste a Luca

1. **FactorVAE (note 63 e 65).** Due possibilità:
   - rifare le 207 run con la label su $L$ e rigenerare le analisi che ne dipendono (metriche, attribuzioni a tre orizzonti, portafogli, fragilità, varianza);
   - mantenere le run attuali, come descritto ora nel testo, con i limiti dichiarati.
2. **Test di significatività.** Manca un test che tenga conto della sovrapposizione delle label. Per conclusioni inferenziali andrebbero ricalcolati i conteggi di §5.1 ai tre orizzonti, per esempio su periodi disgiunti o con errori standard robusti all'autocorrelazione. Per ora i risultati sono descrittivi.
3. **Nota 2**: lingua della discussione, da rispondere al relatore.
4. **Nota 13**: conferma della struttura in sei capitoli.
5. **Nota 62**: la sezione *Issues in the Reference Implementations* e la sua tabella sono invariate, da rivedere con il relatore.
6. **Nota 1, dblp**: recupero manuale dei record BibTeX (50 voci, di cui le 4 nuove non verificate).
