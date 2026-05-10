## Podsumowanie - powtórka przed oddaniem

### Co to jest przepływ optyczny?

Przepływ optyczny to pole wektorowe: dla każdego piksela w ramce I znajdujemy wektor $(u, v)$, który wskazuje gdzie ten piksel znalazł się w ramce J. Zakładamy stałość jasności piksela między ramkami.

**Gęsty przepływ** - liczymy dla wszystkich pikseli.  
**Rzadki przepływ** - liczymy tylko dla wybranych punktów charakterystycznych.

### Metoda blokowa

Dla każdego piksela `(j, i)` w ramce I:
1. Wycinamy blok `IO` o rozmiarze `(2*W2+1) x (2*W2+1)`
2. Przeszukujemy otoczenie w J w zakresie `[-dX, dX] x [-dY, dY]`
3. Dla każdej pozycji wycinamy blok `J0` i liczymy odległość SSD: `sqrt(sum((J0-IO)^2))`
4. Wynik `(u, v)` to przesunięcie z najmniejszą odległością

**Ograniczenia metody blokowej:**
- Wynik jest całkowitoliczbowy (skokowy przepływ)
- Duże przesunięcia wymagają dużego `dX/dY` co jest wolne
- Jednorodne obszary dają błędne wyniki (brak unikalnej tekstury)

### Metoda wieloskalowa (piramida obrazów)

Pozwala wykryć duże przemieszczenia przy małym `dX/dY`.

1. Budujemy piramidę: `L0` (oryginalny), `L1` (2x mniejszy), `L2` (4x mniejszy)
2. Na `Lm` (najmniejszym): liczymy przepływ `(u_m, v_m)` normalnie
3. Dla `L_{m-1}`: skalujemy przepływ 2x (rozmiar i wartości), warpujemy J - kompensujemy już wykryte przesunięcie; liczymy rezydualny przepływ `(u_res, v_res)`
4. Całkowity przepływ: suma rezydualnych przepływów przeskalowanych do oryginalnych wymiarów

**Kluczowa zasada:** 1 piksel przesunięcia w skali `s` = `2^s` pikseli w oryginale.

### Metody OpenCV

| Metoda | Typ | Klasa OpenCV |
|--------|-----|--------------|
| Farneback | gęsty | `cv2.calcOpticalFlowFarneback` |
| DIS Flow | gęsty | `cv2.DISOpticalFlow_create` |
| Lucas-Kanade (wieloskalowy) | rzadki | `cv2.calcOpticalFlowPyrLK` |

LK śledzi podane punkty między ramkami. Parametry:
- `winSize` - rozmiar okna (jak `W2` w metodzie blokowej)
- `maxLevel` - liczba skal piramidy
- `criteria` - warunek stopu iteracji

### Wizualizacja HSV

Przepływ jako obraz kolorowy:
- `H = angle * 90 / pi` - kolor = kierunek ruchu (pełne koło kolorów = 360 stopni)
- `S = 255` (pełne nasycenie)
- `V = znormalizowana magnituda` - jasność = szybkość ruchu

Po zamianie S i V: brak ruchu = czarny (V=0), ruch = jasny kolor.

### Zastosowanie: segmentacja i klasyfikacja ruchu

Łączymy MOG2 (segmentacja tła) z przepływem optycznym:
1. MOG2 daje maskę obiektów pierwszoplanowych
2. Dla każdego obiektu (etykieta z `connectedComponents`) zbieramy wektory ruchu
3. Liczymy `mean` i `stdev` kąta (`atan2(v, u)`) i amplitudy
4. Małe odchylenie kąta = spójny ruch = bryła sztywna (samochód)  
   Duże odchylenie = nieregularny ruch (pieszy)
