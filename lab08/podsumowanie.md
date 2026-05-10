# Podsumowanie - Lab 08: Sledzenie obiektow

## DCF.ipynb - Filtr korelacyjny (MOSSE)

### Opis algorytmu
Algorytm sledzenia oparty na filtrach korelacyjnych (Discriminative Correlation Filter). Filtr modeluje sledzony obiekt i wykorzystuje transformate Fouriera do szybkiego obliczania korelacji. Dzialanie sprowadza sie do trzech krokow: inicjalizacja filtru, predykcja nowego polozenia, aktualizacja filtru.

### Co zrobilem

**TODO (1) - Poszerzenie okna poszukiwan:**
Zeby sledzic szybkie obiekty, wycinam z obrazu wiekszy obszar niz sam obiekt. Licze srodek bounding boxa, a potem rozszerzam wymiary okna o `SEARCH_REGION_SCALE` (2x w obu osiach).

**TODO (2) - Padding krawedzi:**
Kiedy obiekt jest blisko krawedzi kadru, okno poszukiwan moze wyjsc poza obraz. Zeby temu zapobiec, stosuje `cv2.copyMakeBorder` z `BORDER_REFLECT`, a potem koryguje wspolrzedne o wielkosc dodanego paddingu.

**TODO (3) - Preprocessing:**
Przed obliczeniem FFT robie dwie rzeczy:
- transformacja logarytmiczna (`np.log(img + 1)`) - +1, zeby nie logarytmowac zera
- normalizacja - odejmuje srednia i dziele przez odchylenie standardowe

Potem fragment jest mnozony przez 2D okno Hanninga (to juz bylo gotowe).

**TODO (4) - Losowe augmentacje:**
Do inicjalizacji potrzeba wielu probek. Generuje je obracajac wyciete okno o losowy kat z zakresu [-15, 15] stopni (`np.random.uniform`), a potem skaluje z powrotem do oryginalnego rozmiaru.

**TODO (5) - Predykcja i aktualizacja filtru:**
- `predict()` - wycinam okno, robie preprocessing, licze FFT i mnoze przez filtr H (rownanie 2). Odwrotna FFT daje mape korelacji.
- `update()` - to samo co predict (wycinam + preprocessing + FFT), ale potem aktualizuje A i B filtru z learning rate (rownania 3a, 3b).

**TODO (6) - Aktualizacja pozycji:**
Szukam maksimum mapy korelacji (`np.where(response == np.max(response))`), licze sredni indeks (zabezpieczenie przed wieloma maksimami), i na podstawie przesuniecia od srodka mapy aktualizuje x i y pozycji obiektu.

### Wyniki
- **jump**: IoU = 0.579
- **sunshade**: IoU = 0.791
- **Srednie IoU**: 0.685

---

## SiamTrack.ipynb - Syjamska siec neuronowa (SiamFC)

### Opis algorytmu
Fully Convolutional Siamese Tracker. Dwie galezi sieci przetwarzaja niezaleznie obiekt (exemplar) i obszar poszukiwan (ROI). Mapy cech z obu galezi sa porownywane korelacja wzajemna, a wynikowa heat mapa wskazuje lokalizacje obiektu.

### Co zrobilem

**TODO (1) - Inicjalizacja reprezentacji obiektu:**
Wyciety fragment obrazu `z` (exemplar) przeksztalcam do tensora PyTorcha:
```python
z = torch.from_numpy(z).to(self.device)
z = z.permute(2, 0, 1).unsqueeze(0).float()
self.kernel = self.net.backbone(z)
```
`permute(2, 0, 1)` zmienia kolejnosc wymiarow z (H, W, C) na (C, H, W), `unsqueeze(0)` dodaje wymiar batcha. Potem puszczam przez backbone sieci i zapisuje jako `self.kernel`.

**TODO (2) - Korelacja wzajemna:**
Tensor `x` (ROI w roznych skalach) przepuszczam przez backbone, a potem licze odpowiedzi sieci uzywajac head (korelacja wzajemna z kernelem):
```python
x = self.net.backbone(x)
responses = self.net.head(self.kernel, x)
responses = responses.squeeze(1).cpu().numpy()
```
`squeeze(1)` redukuje zbedny wymiar, a `cpu().numpy()` przenosi dane z GPU/CPU do numpy.

**TODO (3) - Petla sledzenia:**
W kazdej iteracji:
- czytam ramke `read_image(img_file)`
- jesli to pierwsza ramka (`f == 0`) - inicjalizuje tracker (`self.init(img, box)`)
- w przeciwnym razie - aktualizuje pozycje (`self.update(img)`)
- sprawdzam czy bbox nie wyszedl poza ramke (zabezpieczenie)
- zapisuje wynik do pliku (`write_image`)

### Wyniki
Sledzenie obiektu (pies) w sekwencji Dog - przetworzono wszystkie 127 ramek bez utraty obiektu. Wyniki zapisane w `Materialy/data/OTB/Dog/out/`.

---

## Adaptacja do pracy lokalnej
Oba notebooki zostaly dostosowane do uruchamiania lokalnego:
- zakomentowane importy `google.colab` i `drive.mount()`
- zmienione sciezki - `DATASET_DIR = './sequences'` (DCF) i `EXERCISE_PATH = './Materialy'` (SiamTrack)
- `cv2_imshow` zastapione `cv2.imshow` + `cv2.waitKey` (DCF)
- dodane `os.makedirs(out_dir, exist_ok=True)` do tworzenia katalogu wyjsciowego (SiamTrack)
