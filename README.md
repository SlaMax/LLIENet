# Poboljšanje noćnih fotografija pomoću modela dubokog učenja (LLIENet)

Ovaj projekt predstavlja implementaciju **LLIENet** modela baziranog na U-Net arhitekturi. 
Model je treniran na LoL Datasetu i postiže visoku strukturnu sličnost (SSIM) te značajno poboljšanje vidljivosti uz očuvanje prirodnih boja i rubova objekata.

##  Struktura projekta
* `model.py` - Arhitektura mreže.
* `dataset.py` - Učitavanje LoL skupa podataka.
* `loss.py` - Funkcije gubitka.
* `requirements.txt` - Popis biblioteka.

##  Instrukcije za pokretanje

### Instalacija
```bash
pip install -r requirements.txt