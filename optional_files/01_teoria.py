"""
Teorijska analiza LLIE - Retinex teorija i fizika senzora
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

print("""
╔══════════════════════════════════════════════════════════════╗
║  TEORIJSKA PODLOGA: RETINEX TEORIJA I FIZIKA SENZORA         ║
╚══════════════════════════════════════════════════════════════╝

1. FIZIKA SLIKOVNIH SENZORA
──────────────────────────────

Problem noćnih fotografija dolazi iz fizike samih senzora:

a) SHOT NOISE (Fotonski šum)
   - Elektroni stižu na senzor kao slučajni events (Poisson proces)
   - Varianca šuma ~ √(broj fotona) 
   - U malom osvjetljenju: malo fotona → velik relativan šum
   - Senzor detektira N fotona → šum ~ √N
   - SNR (Signal-to-Noise Ratio) = √N / √N ~ 1
   
   Primjer: 100 fotona → σ = 10 fotona (10% šuma)
            1 foton   → σ = 1 foton  (100% šuma!)

b) READOUT NOISE
   - Šum pri čitanju senzora (elektronički šuma u pojačala)
   - Konstanta vrijednost, ne ovisi o intenzitetu
   - U tamnim regijama dominira (jer je signal mali)
   
c) THERMAL NOISE
   - Toplinski generirani elektroni u senzoru
   - Ekvivalentno slučajnim fotonom
   - Raste eksponencijalno s temperaturom

2. PROBLEM JEDNOSTAVNOG POJAČANJA (ISO)
──────────────────────────────────────

Kada povećaš ISO (pojačaj):
   Izlaz = (Broj fotona) × ISO × digitalno pojačanje
   
   Primjer: Tamna slika (50 fotona) + ISO 3200
   - Fotoni se pojačavaju s 3200
   - ALI: i šum se pojačava s 3200!
   - 50 fotona + 5 šuma → (50×3200) + (5×3200) = 160000 + 16000
   - SNR pada, slika postaje "mljava" i puna šuma

   Problem: Jednostavno pojačanje čini SVE jednako - signal I šum!

3. RJEŠENJE: SEPARACIJA SIGNALA OD ŠUMA
──────────────────

Trebam:
   a) Detektirati gdje je šum
   b) Pojačati samo "true signal" (koji dolazi od fotona)
   c) Suzbiti šum bez gubitka detalja
   
   To je upravo ono što će AI model naučiti!

""")

print("""
═══════════════════════════════════════════════════════════════
2. RETINEX TEORIJA
═══════════════════════════════════════════════════════════════

Edwin Land (1971) je postavio Retinex teoriju:
   SLIKA = ILUMINACIJA × REFLEKTANCIJA
   
   I = Iluminacija (osvjetljenje - kako je scena osvijetljena)
   R = Reflektancija (svojstvo objekta - koja je boja objekta)

Primjer:
--------
Tamna noćna fotografija:
   - Niska ILUMINACIJA (malo światla u sceni)
   - ALE: REFLEKTANCIJA je ista kao danju!
   - Crveni Ferrari je crveni i noću i danju
   - Samo što je manje svjetla

Cilj LLIE-a:
-----------
1. Dekomponira sliku na I i R
2. Pojačaj samo ILUMINACIJU - nije direktno pojačanje!
3. ZadržirazvojI REFLEKTANCIJU - boje ostaju iste
4. Suzbiti šum bez gubitka reflektancije (detalja)

Matematički:
   Tamna slika (measured): S = I_dark × R + N
   Gdje je N šum
   
   Trebam pronaći R tako da:
   - Nije utjecao od šuma N
   - Zadržava detalje i boje
   - I_new može biti veća bez pojačavanja šuma

""")

print("""
═══════════════════════════════════════════════════════════════
3. RETINEX ALGORITMI (Klasični pristupi)
═══════════════════════════════════════════════════════════════

a) SINGLE SCALE RETINEX (SSR)
   ───────────────────────────
   R = S / (I' + ε)
   gdje je I' gaussian blur od S
   
   Ideja: U tamnim regijama, lokalni prosjek je mali
          Ako podijeliš s malim brojem, pojačaš sliku
   
   Problem: Jako osjetljiv na šum!
            Ako je S = šum, tada je R = šum/šum ~ slučajan broj

b) MULTISCALE RETINEX (MSR)
   ────────────────────────
   Koristi nekoliko Gaussian blur kernela istovremeno
   R = Σ w_k × S / (G_k * S + ε)
   
   Pokušaj:
   - Manja kernel: detektira ivice
   - Veća kernel: detektira globalne razine

c) PROBLEM KLASIČNIH PRISTUPA:
   ──────────────────────────
   - Jako pojačavaju šum
   - Često rezultiraju "halo" efektima (au ivica)
   - Teško je balansirajti između pojačanja i šuma
   
   RJEŠENJE: DEEP LEARNING!
   Neuronska mreža može naučiti bolji način separacije šuma od signala

""")

# Simulacija - demonstracija šuma u tamnoj slici
print("""
═══════════════════════════════════════════════════════════════
4. DEMONSTRACIJA: SIMULACIJA ŠUMA
═══════════════════════════════════════════════════════════════
""")


def simulate_noise_in_dark_image():
    """Simulira šum u tamnim slikama"""
    
    # Kreiraj test sliku - jednostavni pattern
    h, w = 256, 256
    
    # Referentna slika (danu) - svijetla
    true_image = np.zeros((h, w, 3), dtype=np.float32)
    
    # Kreiraj jednostavnu scenu
    # Crveni pravokutnik
    true_image[50:150, 50:150] = [1.0, 0.0, 0.0]  # Crveno
    # Zeleni pravokutnik
    true_image[150:250, 50:150] = [0.0, 1.0, 0.0]  # Zeleno
    # Plavi pravokutnik
    true_image[50:150, 150:250] = [0.0, 0.0, 1.0]  # Plavo
    
    # Simuliraj noću - umanjenje osvjetljenja
    night_image_clean = true_image * 0.1  # 10% osvjetljenja
    
    # Dodatak šuma: shot noise + readout noise
    # Shot noise ~ sqrt(signal)
    shot_noise = np.sqrt(np.maximum(night_image_clean, 0)) * np.random.randn(h, w, 3) * 0.05
    # Readout noise ~ konstanta
    readout_noise = np.random.randn(h, w, 3) * 0.02
    
    night_image_noisy = night_image_clean + shot_noise + readout_noise
    night_image_noisy = np.clip(night_image_noisy, 0, 1)
    
    # Pokušaj jednostavnog pojačanja (ISO)
    iso_boosted = night_image_noisy * 10  # Pojačaj 10x
    iso_boosted = np.clip(iso_boosted, 0, 1)
    
    # Vizualizacija
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(true_image)
    axes[0, 0].set_title('Referenca (danu)')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(night_image_clean)
    axes[0, 1].set_title('Noć (bez šuma)')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(night_image_noisy)
    axes[0, 2].set_title('Noć (s šumom)')
    axes[0, 2].axis('off')
    
    # SNR analiza
    axes[1, 0].imshow(night_image_noisy**0.5)
    axes[1, 0].set_title('Noć - prilagođena gama')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(iso_boosted)
    axes[1, 1].set_title('ISO pojačanje (10x)')
    axes[1, 1].axis('off')
    
    # Histogram šuma
    noise = shot_noise + readout_noise
    hist_r = np.histogram(noise[:, :, 0].flatten(), bins=50, range=(-0.3, 0.3))
    axes[1, 2].bar(hist_r[1][:-1], hist_r[0], width=0.01)
    axes[1, 2].set_title('Distribucija šuma')
    axes[1, 2].set_xlabel('Amplitude')
    axes[1, 2].set_ylabel('Broj piksela')
    
    plt.tight_layout()
    plt.savefig('teorija_sum.png', dpi=150, bbox_inches='tight')
    print("Diagram šuma spreman: teorija_sum.png")
    plt.close()
    
    # Analiza SNR
    print("\\nSNR ANALIZA:")
    print("─" * 50)
    
    # Izračunaj SNR za crveni kanal (gdje je signal veći)
    signal_region = night_image_clean[50:150, 50:150, 0]
    noise_signal_region = night_image_noisy[50:150, 50:150, 0]
    
    noise_amplitude = np.std(noise_signal_region - signal_region)
    mean_signal = np.mean(signal_region)
    
    snr_db = 20 * np.log10(mean_signal / noise_amplitude) if noise_amplitude > 0 else float('inf')
    
    print(f"  Srednji signal (R kanal): {mean_signal:.4f}")
    print(f"  Šum (std): {noise_amplitude:.4f}")
    print(f"  SNR: {snr_db:.2f} dB")
    print(f"  SNR (omjer): {mean_signal/noise_amplitude:.2f}x")
    
    print("\\nKOD JEDNOSTAVNOG POJAČANJA (10x):")
    iso_signal = mean_signal * 10
    iso_noise = noise_amplitude * 10
    iso_snr_db = 20 * np.log10(iso_signal / iso_noise) if iso_noise > 0 else float('inf')
    
    print(f"  Signal nakon pojačanja: {iso_signal:.4f}")
    print(f"  Šum nakon pojačanja: {iso_noise:.4f}")
    print(f"  SNR: {iso_snr_db:.2f} dB")
    print(f"  ⚠️  SNR OST AJE ISTA - jer se pojačavaju signal I šum!")


simulate_noise_in_dark_image()

print("""
═══════════════════════════════════════════════════════════════
5. DEEP LEARNING PRISTUP
═══════════════════════════════════════════════════════════════

Umjesto Retinex algoritama koji se oslanjaju na jednostavne
matematičke formule, koristimo neuronske mreže da nauče:

1. Gdje je šum i kako ga suzbiti
2. Gdje su važni detalji i kako ih zadržati
3. Kako pojačati samo iluminaciju, ne i šum
4. Kako izbjeći artefakte (halo, banding, color shift)

Arhitekture koje koristimo:
────────────────────────────

a) RESIDUAL NETWORKS (ResNet)
   - Jednostavne, brze, dobra osnova
   - Skip connections pomažu u čuvanju detalja

b) ATTENTION MECHANISMS
   - Channel Attention: fokusiraj se na važne kanale (boje)
   - Spatial Attention: fokusiraj se na važne dijelove slike
   
c) TRANSFORMER ARCHITECTURE (Restormer)
   - Najbolja kvaliteta
   - Sporonija inferencija, ali superiorna boja i detalji

Loss funkcije su KLJUČNE:
─────────────────────────
- L1 Loss: osnovnu rekonstrukciju
- Perceptual Loss: prirodne teksture
- Color Loss: točne boje
- Spatial Consistency Loss: sharp ivice

Rezultat: Model što nauči ne samo "pojačavati" sliku,
nego "popraviti" je na način sličan ljudskoj percepciji!

""")

print("✓ Teorijska analiza dovršena!")
