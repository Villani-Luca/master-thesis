# Seconda revisione della tesi per Claude

Applica le correzioni seguenti alla versione corrente della tesi. Scrivi la tesi in inglese accademico e il resoconto finale in italiano. Le priorità sono la correttezza dei risultati, la coerenza tra capitoli e la chiarezza della prosa.

La numerazione delle note segue [il file originale del relatore](../review/attachments/Tesi_Luca_Villani-note.md). Le proposte di formulazione e i controlli scientifici aggiuntivi appartengono a questa seconda revisione. I percorsi completi partono dalla radice del repository. I capitoli citati per nome sono in `latex-thesis/chapters/`. I numeri di riga indicano la versione esaminata il 16 dicembre 2026.

## 1. Perimetro e decisioni da lasciare a Luca

- [ ] Parti dal diff corrente. Conserva le modifiche già valide e il nuovo file `latex-thesis/chapters/00_abstract.tex`, ancora fuori dal controllo di versione al momento della revisione. Non fare commit.
- [ ] Intervieni sui sorgenti della tesi. Non modificare i dati, il codice di training, i checkpoint o i risultati salvati. Non avviare nuovi esperimenti senza l'autorizzazione di Luca.
- [ ] Non modificare i file del lettore in `latex-thesis/review/`. Riporta le decisioni pendenti nel resoconto finale.
- [ ] Lascia invariata la sezione *Issues in the Reference Implementations* e la sua tabella (nota 62). Luca e il relatore le rivedranno insieme. Non reinserire la riga già tolta su FactorVAE.
- [ ] Lascia a Luca la risposta sulla lingua della discussione (nota 2) e la conferma della struttura in sei capitoli (nota 13). Procedi con tutte le modifiche indipendenti da queste decisioni.

## 2. Correzioni scientifiche prioritarie

### 2.1 FactorVAE e significatività dei risultati · note 63 e 65

Controlla `code/xaifin/models/factorvae.py`, metodo `label_horizon`, e `code/finbench/Regression/FactorVAE/train.py`, chiamata a `extract_labels`. Per descrivere gli esperimenti già eseguiti usa soprattutto il campo `training.label_horizon` dei `config.json` sotto `code/results/Regression/`. Una correzione successiva della versione di FinBench non cambia i risultati salvati.

| Lookback T | Orizzonte nominale L | Orizzonte effettivo della label FactorVAE | Run FactorVAE |
|---:|---:|---:|---:|
| 5 | 1 | 5 | 69 |
| 20 | 5 | 20 | 69 |
| 60 | 20 | 60 | 69 |

- [ ] Distingui le 207 run di FactorVAE dalle altre 1.035. Distingui anche l'orizzonte della label dalla frequenza di ribilanciamento del portafoglio. Verifica quest'ultima nel codice di backtest.
- [ ] Finché si usano questi risultati, documenta l'eccezione in *Prediction Target* e richiamala nelle metriche e nei limiti. Nelle tabelle e figure che confrontano i sei modelli specifica quando `L` indica il valore nominale. Evita di descrivere tutti i modelli come predittori dello stesso rendimento settimanale.
- [ ] In `05_results.tex`, sezione 5.1, verifica il calcolo di `RankICIR × √(252/L)` e le frasi sulla significatività a tutti gli orizzonti. Ridimensionare una statistica calcolata sui dati giornalieri non equivale a campionare settimane disgiunte. Evita di dichiarare che sono state usate osservazioni non sovrapposte senza verificarlo.
- [ ] Se manca un test che tenga conto della dipendenza temporale, mantieni i risultati descrittivi e rimuovi le conclusioni di significatività non giustificate. Segnala a Luca quali risultati richiedono un ricalcolo.

**Controllo di sensibilità già eseguito.** Nel file `code/results/analysis/metrics_summary.csv`, per FactorVAE, il numero di run sopra la soglia assoluta di 2 passa da 18 a 1, da 21 a 0 e da 13 a 3 sostituendo nella stessa approssimazione l'orizzonte nominale con quello effettivo. Questi conteggi illustrano la sensibilità della conclusione. Non presentarli come risultati di un nuovo test statistico.

**Decisione di Luca.** Proponi di rifare le 207 run con la label corretta e rigenerare le analisi dipendenti, oppure di mantenere le run storiche esplicitando i limiti del confronto. In attesa della decisione descrivi fedelmente i dati esistenti.

### 2.2 Copertura degli esperimenti e delle spiegazioni · note 2, 10 e 67

Verifica gli artefatti sotto `code/results/xai/` per metodo, orizzonte, universo e target. Conta le run distinte senza sommare metodi o target della stessa run.

| Insieme | Run verificate | Uso nel testo |
|---|---:|---|
| Griglia completa | 1.242 | Training e valutazione predittiva sui cinque universi |
| Tre universi principali a L = 5 | 252 | Analisi principale delle attribuzioni |
| Tre universi principali a L = 1, 5, 20 | 756 | 252 per orizzonte con i principali metodi post-hoc |
| Controlli di affidabilità | 54 | 6 modelli × 3 universi × 3 orizzonti, anno 2022, seed 42 |

- [ ] Uniforma abstract, Contributions, definizione delle griglie nel capitolo 4, costo delle spiegazioni, controlli, sintesi del capitolo 4, confronto degli orizzonti nel 5 e apertura del 6. Elimina «Every run is explained» e i TODO superati.
- [ ] Specifica che gli universi europei coprono quattro anni di test e quelli statunitensi cinque. Le 252 run dell'analisi principale sono comprese nelle 756.
- [ ] Distingui i controlli di fedeltà tramite rimozione delle feature dai test di sensibilità ai pesi. MASTER, MATCC e HIST mantengono correlazioni elevate tra le attribuzioni IG prima e dopo il training, rispettivamente 0,87, 0,71 e 0,98. Non affermare che tutte le spiegazioni dipendano dai pesi appresi.

Una possibile formulazione per l'abstract è la seguente.

> The study comprises 1,242 training runs across five investment universes. We compute feature attributions for 756 runs across three universes and three forecasting horizons. We assess their reliability through feature deletion experiments and comparisons with randomly initialised networks.

### 2.3 Varianza, comparabilità e interpretazione · note 8, 10, 12, 56, 64 e 67

- [ ] Usa `latex-thesis/tables/res_variance.tex` per riportare i risultati all'orizzonte principale. Per Alpha158 la variabilità tra seed rappresenta il 43% della varianza delle quote di attribuzione per famiglia e il modello il 10%. Per Alpha360 le quote sono rispettivamente 27% e 49%. Presenta entrambi i gruppi nell'abstract. Verifica anche il 59% della famiglia trend, indicato come 60% nel testo.
- [ ] Descrivi il fattore *model* come insieme delle differenze fra modelli. Il protocollo di valutazione comune non isola l'effetto dell'architettura. Cambiano input ausiliari, ordinamento delle colonne, loss, training, selezione dell'epoca e in un caso anche il target. I confronti delle singole feature avvengono entro gruppo. Tra gruppi indica le aggregazioni effettivamente confrontabili.
- [ ] Correggi «identical inputs», «keeps everything else fixed» e «controlled randomness only» in abstract e capitoli 1, 2, 3, 4 e 6 dove eccedono quanto verificato. Nel capitolo 3, *The unit*, sono elencati sei modelli. Le finestre principali di MASTER e MATCC hanno dimensioni 20 × 220 negli USA e 20 × 199 in Europa.
- [ ] Elimina i confronti tra GPU dalla trattazione principale, compreso il paragrafo sulle spiegazioni nel capitolo 4. I metadati registrano 117 run su RTX 5090 e 1.125 su H200. Non dichiarare che tutte le run sono state eseguite su un'unica macchina. Se necessario, indica nei limiti che le differenze osservate tra seed possono includere variabilità numerica.
- [ ] Riformula la diagnosi nei capitoli 3, 5 e 6. Il basso RankIC e la ridondanza delle feature sono compatibili con un segnale debole. La decomposizione non identifica una causa unica dell'instabilità. Distingui inoltre la quota di posizioni vicine alla soglia dal turnover osservato. Presenta la correlazione 0,96 come associazione nel campione.

## 3. Introduzione, RQ e conclusioni

### 3.1 Domande di ricerca · note 7–9

Mantieni le sei chiavi LaTeX e l'ordine corrente. Usa una domanda per voce. Allinea i richiami nel capitolo 5 e verifica che la sintesi finale risponda a tutte le domande.

| Chiave | Formulazione proposta |
|---|---|
| `rq:features` | Which input features contribute most to the predictions of each model? |
| `rq:agreement` | Do different architectures trained on the same data rely on the same features? |
| `rq:diagnosis` | To what extent does attribution instability vary across forecasting models? |
| `rq:periods` | How stable are feature attributions across market regimes? |
| `rq:allocation` | Which input features influence the selection of stocks in a top-$k$ portfolio? |
| `rq:fragility` | How sensitive is portfolio composition to small changes in predicted scores? |

- [ ] Mantieni nella motivazione il confronto tra segnale debole e scelte di modellazione. Presentalo come interpretazione delle evidenze. Per RQ3 confronta la variabilità tra seed dello stesso modello con quella tra modelli. Per RQ4 mantieni l'analisi della performance nei diversi regimi come contesto.
- [ ] Sostituisci le sei aperture identiche «This section answers RQx» con richiami integrati nel testo. Usa `\ref{rq:...}` senza numeri scritti a mano.

### 3.2 Contributions e struttura · note 10–14

- [ ] Organizza i contributi attorno a quattro elementi. Descrivi il framework verificato, la valutazione dell'affidabilità delle spiegazioni, l'analisi della stabilità e la misura di fragilità dei portafogli. Per ciascuno chiarisci cosa è stato sviluppato o misurato e con quale evidenza.
- [ ] Mantieni il link GitHub, la citazione di FinBench e il paragrafo discorsivo finale sui sei capitoli. Evita una sezione autonoma per la struttura.
- [ ] Distingui la frequenza dei rendimenti positivi dalla capacità di ordinare i titoli. La quota del 48–59% descrive la distribuzione dei segni. Per documentare la debole capacità predittiva usa i RankIC osservati.

### 3.3 Conclusioni · nota 67

- [ ] Elimina il titolo *Answers to the Research Questions* e controlla i rimandi a `sec:conc_answers`. Apri il capitolo con una sintesi discorsiva in più paragrafi, poi mantieni *Limitations* e *Future Work*. Evita di ripetere l'elenco delle RQ.
- [ ] Collega i risultati su performance, attribuzioni, variabilità e scelte di portafoglio. Esplicita i limiti dei sanity check e la differenza tra Alpha158 e Alpha360. Presenta l'aggregazione di più seed come ipotesi da testare.
- [ ] Mantieni i controfattuali come lavoro futuro con la citazione pertinente. Nel capitolo 4 chiarisci che il vincolo sulle perturbazioni correlate riguarda un possibile sviluppo futuro, oppure togli la frase isolata (nota 55).

## 4. Background e dettagli implementativi

### 4.1 Notazione e modelli · note 19–21 e 34–47

- [ ] In *Task Formulation* rendi espliciti giorno e orizzonte con $\tilde r_{i,t}^{(L)} = (c_{i,t+L}-c_{i,t})/c_{i,t}$ e $r_{i,t}^{(L)} = (\tilde r_{i,t}^{(L)}-\mu_t^{(L)})/\sigma_t^{(L)}$. Definisci il prezzo di chiusura rettificato e le statistiche trasversali del giorno. Se abbrevi la notazione nelle sezioni successive, dichiaralo. Mantieni la distinzione tra l'origine temporale di MASTER e quella di FinBench. Separa normalizzazione, metriche e strategia di portafoglio in paragrafi brevi.
- [ ] In MATCC l'equazione con $u\leq\tau$ include l'osservazione corrente. Scrivi «At each time step, the model uses only the current and preceding observations.»
- [ ] Sposta nel capitolo 4 la riduzione di Alpha158 a 157 feature e l'approssimazione del VWAP. Evita duplicazioni se già presenti.
- [ ] Nel testo e nella figura di FinFormer usa *predefined industry graph*. Il paper originale, pagina 6, usa la classificazione Shenwan. Nel capitolo 4 descrivi come `load_sector_graph` in `code/xaifin/data/loading.py` combina le prime undici matrici di relazione. Verifica le categorie disponibili prima di identificarle tutte come settori GICS.
- [ ] Suddividi il lungo paragrafo *Architectures* del capitolo 4 in una tabella compatta per i sei modelli o in brevi paragrafi per modello. Conserva dimensioni, iperparametri e scelte specifiche senza ripetere la tabella del training.

### 4.2 Schemi e tabella 2.1 · note 28–31, 48–49

- [ ] Uniforma le loss di figure, testo e tabella di sintesi. Per FactorVAE usa *negative log-likelihood + weighted KL divergence* nel Background e specifica la ricostruzione con MSE nell'implementazione. Per FinFormer usa $-\mathrm{CCC}$ come loss da minimizzare.
- [ ] Per DiscoverPLF controlla nel paper il ruolo della previsione del passo successivo. Allinea figura 2.5 e tabella 2.1 distinguendo gli obiettivi del paper dai termini aggiunti dal codice. Evita di contare due volte lo stesso termine.
- [ ] In figura 2.3 separa il percorso di training con fattori posteriori e termine KL da quello di inferenza con fattori a priori. La freccia verso la loss oggi parte dallo score di inferenza. Correggi i collegamenti e verifica le distanze fra i riquadri.
- [ ] Conserva la tabella riepilogativa dopo la presentazione dei sei modelli. Mantieni le caption sopra le tabelle e usa `[!htb]` per le figure e tabelle attive. Verifica che il posizionamento non separi inutilmente i titoli dal testo. Conserva i due pannelli inferiori centrati in figura 5.1 (nota 66).

### 4.3 Citazioni · note 1, 26–31, 51–54

- [ ] Mantieni le chiavi bibliografiche attuali. Controlla le citazioni delle architetture e delle formule alla prima introduzione, incluse GRU, attention, VAE, ELBO, KL e CCC. Mantieni il riferimento a Lundberg e Lee per KernelSHAP.
- [ ] Togli «GradientSHAP, proposed with SHAP». Descrivi il campionamento delle baseline e dei punti sul percorso, citando l'implementazione specifica. Consulta [Captum GradientShap](https://captum.ai/api/gradient_shap.html) e [SHAP GradientExplainer](https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html). Evita di sostenere che la saliency basata sul solo gradiente richieda una baseline.
- [ ] In `latex-thesis/notes/dblp_checklist.md` verifica le tre chiavi assenti rispetto alle 49 voci presenti al momento della revisione. Aggiungi alla checklist `cho2014learning`, `chung2014empirical` e `kullback1951information` se ancora mancanti. Non segnare come verificate le voci prive del record originale. Non aggirare il controllo anti-bot di DBLP. Lascia il recupero manuale tra le attività pendenti.

## 5. Esperimenti, risultati e stile · note 4–6, 18, 37, 50, 64–65

- [ ] Accorcia *Training the Grid and Reproducing FinBench*. Mantieni nel corpo i risultati essenziali della tesi. L'appendice contiene già tabelle per orizzonte. Controlla se includono anche `L=5` prima di spostare i confronti, evita duplicati e aggiorna tutti i rimandi. Distingui il confronto top-5 con FinBench dal protocollo principale con valori diversi di $k$.
- [ ] Evita di presentare FinFormer come unica eccezione. Sul DJI la tabella riporta scarti MSE di −21,5% per MASTER e +32,8% per MATCC. Non spiegare le differenze affermando che il CCC ignora la scala delle previsioni. La formula dipende anche da medie e varianze.
- [ ] In apertura del capitolo 5 completa le definizioni di IC, RankIC, ICIR, RankICIR, MSE e MAE seguendo `code/xaifin/training/metrics.py`. Indica come si gestiscono i ranghi a pari merito. Distingui le medie delle correlazioni giornaliere dagli errori aggregati su tutte le coppie titolo-giorno. Per gli information ratio usa la deviazione standard campionaria dei valori giornalieri.
- [ ] Sostituisci i titoletti enfatici con descrizioni precise. Ad esempio, usa *Predictive performance across investment universes*, *Attribution stability across consecutive training windows* e *Comparison between intrinsic weights and feature attributions*. Rivedi «No architecture has a logic of its own» alla luce dei limiti del confronto.
- [ ] Evita «Yet» in apertura, «Its authors argue», «recent», «the FinBench benchmark», ripetizioni di «i.e.» e frasi a effetto. Per indicare la recenza temporale usa intervalli precisi, ad esempio *the last five trading days*. Mantieni una prosa semplice e le convenzioni dell'inglese britannico già presenti nella tesi.

## 6. Verifica e consegna

- [ ] Controlla nel diff che le modifiche a formule, unità di misura e denominatori siano coerenti tra abstract, capitoli, figure, tabelle e appendice. Verifica tutte le occorrenze di `1,242`, `1242`, `756`, `252` e `54` nel loro contesto.
- [ ] Verifica le sei label `rq:...`, i rimandi alle tabelle spostate e l'assenza di riferimenti alle sezioni eliminate. Controlla anche `00_abstract.tex`, che potrebbe non comparire in `git diff`.
- [ ] Da `latex-thesis/` esegui `latexmk -pdf main.tex` con Biber. Controlla `main.log` e `main.blg` per errori, citazioni o riferimenti indefiniti, label duplicate e problemi di impaginazione.
- [ ] Apri il PDF compilato e verifica abstract e indice, figure 2.1–2.6, tabella 2.1, tabelle del capitolo 4, figura 5.1, conclusioni e appendice. Controlla soprattutto le frecce di FactorVAE e la pagina che contiene figura 4.1 e tabella 4.4.
- [ ] Esegui `git diff --check` e `git status --short`. Nel resoconto in italiano elenca i file modificati, le verifiche effettivamente completate, eventuali limiti e le decisioni ancora richieste a Luca. Non dichiarare conclusa una verifica che non hai potuto eseguire.
