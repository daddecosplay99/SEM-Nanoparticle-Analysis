import cv2
import numpy as np
import pandas as pd
import glob
import os
from skimage import measure, feature, segmentation
from scipy import ndimage as ndi


#crea una nuova cartella, nominala come preferisci e inserisci all'interno le immagini che vuoi misurare, cerca di mettere immagini a stesso ingrandimento e simili tra loro
#prendi questo codice, Save As e inseriscilo nella stessa cartella
#ricorda che l'immagine deve essere preventivamente ritagliata per togliere eventuali tabelle, devono esserci SOLO le foto

#bisogna utilizzare parametri diversi a seconda delle NP che hai

# configurazione iniziale 
percorso_immagini = "*.tif"

#fai il rapporto µm di riferimento/pixel misurati su imageJ
µm_per_pixel = 2/218
dati_risultati_totali = []
elenco_foto = glob.glob(percorso_immagini)
print(f"Ci sono {len(elenco_foto)} immagini")
#analisi delle foto
for foto in elenco_foto:
    nome_file = os.path.basename(foto)
    print(f"sto elaborando: {nome_file} ...")
    img_gray = cv2.imread(foto, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        print(f"Errore nel file {nome_file}. Passo avanti.")
        continue
    #NP piccole e lisce (3,3)/(5,5)
    #NP piccole e ruvide (5,5)/(7,7)
    #NP grandi e lisce (5,5)/(7,7)
    #NP grandi e ruvide (10,10)
    #in ogni caso devono essere numeri dispari
    blurred = cv2.GaussianBlur(img_gray, (11, 11), 0)
    soglia, binaria = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    distanza = ndi.distance_transform_edt(binaria)
     #in base a quanto sono piccole le NP varia la min_distance
    ##NP piccole e lisce 5/10
    #NP piccole e ruvide 10/15
    #NP grandi e lisce 20
    #NP grandi e ruvide 20/30
    coordinate_centri = feature.peak_local_max(distanza, min_distance=20, labels=binaria)
    maschera = np.zeros(distanza.shape, dtype=bool)
    maschera[tuple(coordinate_centri.T)] = True
    marcatori, _ = ndi.label(maschera)
    etichette_particelle = segmentation.watershed(-distanza, marcatori, mask=binaria)

#misura delle NP
    proprieta_particelle = measure.regionprops(etichette_particelle)

     # questo è un setaccio, in base a quanto sono piccole le NP devi variare
    #NP piccole e lisce 10/20
    #NP piccole e ruvide 10/20
    #NP grandi e lisce 20/30
    #NP grandi e ruvide 20/30
     for prop in proprieta_particelle:
        if prop.area < 20:
            continue 
        diametro_px = prop.equivalent_diameter_area
        diametro_µm = diametro_px * µm_per_pixel
        area_µm2 = prop.area * (µm_per_pixel**2)
        
        dati_risultati_totali.append({
            "Immagine di Origine": nome_file,
            "Area (µm^2)": round(area_µm2, 2),
            "Diametro Equivalente (µm)": round(diametro_µm, 2)
        })

#organizzazione in colonne separate e salvataggio 
df = pd.DataFrame(dati_risultati_totali)
dati_larghi = {}
nomi_immagini = df["Immagine di Origine"].unique()

#separazione dei dati delle foto
for foto in nomi_immagini:
    particelle_foto = df[df["Immagine di Origine"] == foto]
    #estraggo le colonne e resetto l'indice in modo che partano tutte dalla riga 1 di Excel
    dati_larghi[f"Area_{foto}"] = particelle_foto["Area (µm^2)"].reset_index(drop=True)
    dati_larghi[f"Diametro_{foto}"] = particelle_foto["Diametro Equivalente (µm)"].reset_index(drop=True)

#unisco tutto 
df_largo = pd.DataFrame(dati_larghi)

#salvataggio
nome_file_output = "misurazioni_colonne_separate.csv"
df_largo.to_csv(nome_file_output, index=False, sep=";", decimal=",")
print(f"\nGrazie per aver usato il mio codice, DAJE ROMA!!!")
print(f"File '{nome_file_output}' salvato.  Il file è nella stessa cartella dove sono le foto")
print(f"\nRicorda di cambiare il nome del file da .csv a .xlxs sennò le eventuali modifiche che farai non verranno salvate")
