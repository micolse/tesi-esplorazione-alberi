# Esplorazione di ambienti sconosciuti: strategia basata sul contorno degli alberi

Lavoro di tesi triennale (Ingegneria Informatica, UniFi) di Micol Serri,
relatore prof. Giorgio Battistelli.

## Da dove viene il codice

Questa repository contiene il simulatore di esplorazione LiDAR della repository
https://github.com/TommasoSottili/tesi-esplorazione (versione aggiornata a
"Revisione gramaticale della relazione", commit d0cc0a0), con in più tre file miei.
Il codice originale in `src/` non è stato modificato.

Non inclusi: la cartella `relazione/` e i risultati `results/` della repository originale.

## File aggiunti da me (in `src/`)

- `strategia_alberi.py`: strategia nuova. Stima gli alberi come cerchi dalla nuvola di punti LiDAR,
  tiene per ogni albero quali settori da 10° del contorno sono già visti, e sceglie la posizione
  con punteggio = guadagno - λ·distanza (guadagno = metri di contorno non ancora visto che si
  vedrebbero da lì; λ = 0.1). Se non ci sono posizioni utili, ripiega sulla frontiera più vicina.
  I sassi sono esclusi (già riconosciuti dal robot reale).
- `confronto.py`: confronto con le strategie `serpentine` e `frontier` sul contorno vero degli alberi visto.
- `prova_tronchi.py`: prova della stima dei cerchi dai punti LiDAR, confrontata con gli alberi veri.
- `valutazione.py`: riproduce le tabelle del confronto. Esegue la strategia nuova (con uno o più valori di λ), la serpentina e la strategia a frontiere su un intervallo di seed e stampa, per ogni strategia, contorno visto medio, peggior bosco, alberi completi, metri percorsi e contorno visto a 100 m e a 150 m.

## Come provarlo

    py -m pip install -U shapely scikit-learn scipy numpy matplotlib
    cd src
    py strategia_alberi.py        (circa un minuto: seed 123)
    py confronto.py 1 2 3 123     (confronto su più seed, qualche minuto)
    py valutazione.py 1 2 0.1             (prova rapida: 2 seed, circa 1-2 minuti)
    py valutazione.py 1 10 0.1 0.3        (tabella del confronto su 10 seed: qualche decina di minuti)
    py valutazione.py 101 110 0.1 0.3 0.6 1.0 --solo-alberi    (calibrazione di lambda: circa 10-15 minuti)

Risultato atteso per `strategia_alberi.py`: 59 decisioni, 137.4 m percorsi,
contorno degli alberi visto 99.3%, 13 alberi completi su 15.

## Stato

Tabelle su 10 seed (1-10); λ = 0.1 calibrato su altri 10 seed (101-110). Nel peggiore dei boschi
la strategia nuova arriva al 72.6% del contorno; non ne ho ancora analizzato la causa.
La serpentina e la strategia a frontiere scelgono a caso tra celle equivalenti, quindi il loro
risultato sullo stesso bosco può variare un po'. valutazione.py rigenera il bosco prima di ogni
prova, quindi le prove sono riproducibili.
