/*
================================================================================
                    OPENMP (C++ / CUDA) - ŚCIĄGAWKA KOMEND
================================================================================
Kompilacja:
  GCC / Clang : g++ -fopenmp plik.cpp -o program
  MSVC        : cl /openmp plik.cpp
  NVCC (CUDA) : nvcc -Xcompiler -fopenmp plik.cu -o program

Wymagany nagłówek dla funkcji bibliotecznych:
  #include <omp.h>
================================================================================


--------------------------------------------------------------------------------
1. DYREKTYWY (#pragma omp ...)
--------------------------------------------------------------------------------

[Obszary równoległe i podział pracy (Work-sharing)]
  parallel            - Tworzy zespół wątków wykonujących blok kodu równolegle.
  for                 - Rozdziela iteracje pętli for między wątki (wewnątrz parallel).
  sections / section  - Dzieli kod na niezależne sekcje; każdą wykonuje jeden wątek.
  single              - Blok wykona tylko jeden (dowolny) wątek; reszta czeka na
                        końcu (chyba że użyto nowait).
  master / masked     - Blok wykona tylko wątek główny (lub wskazany w masked);
                        brak niejawnej bariery na końcu.
  parallel for        - Skrócona forma łącząca parallel i for.
  parallel sections   - Skrócona forma łącząca parallel i sections.
  loop                - Informuje kompilator, że iteracje pętli mogą być
                        wykonywane współbieżnie (OpenMP 5.0+).

[Zadania (Tasking) i wektoryzacja (SIMD)]
  task                - Tworzy jawne zadanie do wykonania przez dowolny wolny
                        wątek (świetne do rekurencji i struktur dynamicznych).
  taskyield           - Sugeruje, że bieżące zadanie może zostać zawieszone na
                        rzecz innego.
  taskwait            - Czeka na zakończenie wszystkich zadań potomnych
                        utworzonych w bieżącym zadaniu.
  taskgroup           - Czeka na zakończenie zadań utworzonych w bloku (wraz z
                        ich potomkami).
  taskloop            - Dzieli iteracje pętli na zadania (task).
  simd                - Nakazuje wektoryzację pętli (użycie rejestrów SIMD CPU).
  declare simd        - Generuje wektorową wersję funkcji do wywołania w simd.

[Synchronizacja]
  barrier             - Wszystkie wątki czekają w tym punkcie na pozostałe.
  critical [(nazwa)]  - Sekcja krytyczna: w danym momencie wchodzi tylko jeden wątek.
  atomic [typ]        - Atomowość pojedynczej operacji na pamięci (szybsze niż
                        critical). Typy: read | write | update | capture.
  ordered             - Wymusza wykonanie bloku w pętli for w kolejności sekwencyjnej.
  flush [(lista)]     - Synchronizuje widok pamięci między wątkami.
  threadprivate(lista)- Nadaje zmiennym globalnym/statycznym osobne kopie na wątek.
  cancel /            - Pozwala na przedwczesne przerwanie regionu równoległego,
  cancellation point    pętli lub zadania.

[Offloading (GPU / akceleratory — OpenMP 4.0+)]
  target              - Przenosi wykonanie bloku kodu i danych na urządzenie (np. GPU).
  target data         - Zarządza mapowaniem pamięci między hostem (CPU) a urządzeniem.
  target enter data   - Jawne alokowanie / kopiowanie danych na urządzenie.
  target exit data    - Jawne zwalnianie / kopiowanie danych z urządzenia.
  target update       - Synchronizuje dane między hostem a urządzeniem.
  teams               - Tworzy ligę zespołów wątków (typowe dla architektury GPU).
  distribute          - Rozdziela iteracje pętli między zespoły (teams).


--------------------------------------------------------------------------------
2. KLAUZULE (CLAUSES)
--------------------------------------------------------------------------------
Przykład użycia:
  #pragma omp parallel for private(i) reduction(+:suma) schedule(dynamic, 4)

[Zasięg i współdzielenie danych]
  shared(lista)       - Zmienne współdzielone przez wszystkie wątki (domyślne dla
                        zmiennych zadeklarowanych przed regionem).
  private(lista)      - Każdy wątek dostaje własną, niezainicjalizowaną kopię.
  firstprivate(lista) - Jak private, ale kopia ma wartość początkową sprzed bloku.
  lastprivate(lista)  - Wartość z ostatniej iteracji/sekcji jest kopiowana do
                        zmiennej oryginalnej.
  default(shared|none)- Domyślny zasięg zmiennych (none wymusza jawne podanie
                        zasięgu dla każdej zmiennej - dobra praktyka).
  reduction(op:lista) - Bezpiecznie łączy wyniki cząstkowe z wątków operatorem:
                        +, -, *, &, |, ^, &&, ||, min, max.
  copyin(lista)       - Kopiuje wartość zmiennej threadprivate z wątku głównego.
  copyprivate(lista)  - Rozsyła wartość zmiennej z bloku single do innych wątków.

[Sterowanie wykonaniem i harmonogramowaniem]
  num_threads(n)      - Ustawia liczbę wątków dla danego regionu.
  if(warunek)         - Uruchamia blok równolegle tylko, gdy warunek jest prawdziwy.
  schedule(typ[, n])  - Sposób przydziału iteracji w pętli for:
      * static        - Stały podział przed startem pętli.
      * dynamic       - Wątki pobierają kolejne porcje dynamicznie.
      * guided        - Rozmiar porcji maleje wykładniczo.
      * auto          - Decyzję podejmuje kompilator / środowisko.
      * runtime       - Pobiera ustawienie ze zmiennej środowiskowej OMP_SCHEDULE.
  collapse(n)         - Spłaszcza n zagnieżdżonych pętli w jedną przestrzeń iteracji.
  nowait              - Usuwa niejawną barierę na końcu for / sections / single.
  proc_bind(tryb)     - Przypina wątki do rdzeni: master | close | spread.
  depend(typ:lista)   - Zależności danych między zadaniami (task): in | out | inout.
  map(typ:lista)      - Kierunek kopiowania dla target: to | from | tofrom | alloc.


--------------------------------------------------------------------------------
3. FUNKCJE BIBLIOTEKI (<omp.h>)
--------------------------------------------------------------------------------

[Zarządzanie wątkami i czasem]
  omp_set_num_threads(int n)      - Ustawia domyślną liczbę wątków.
  omp_get_num_threads()           - Zwraca liczbę wątków w bieżącym zespole.
  omp_get_max_threads()           - Zwraca maksymalną liczbę dostępnych wątków.
  omp_get_thread_num()            - Zwraca ID bieżącego wątku (0 .. N-1).
  omp_get_num_procs()             - Zwraca liczbę dostępnych rdzeni logicznych.
  omp_in_parallel()               - Zwraca != 0, jeśli kod działa w regionie równoległym.
  omp_set_dynamic(int)            - Włącza/wyłącza dynamiczną zmianę liczby wątków.
  omp_get_dynamic()               - Sprawdza, czy tryb dynamiczny jest włączony.
  omp_set_max_active_levels(int)  - Limit głębokości zagnieżdżonego zrównoleglania.
  omp_get_wtime()                 - Zwraca czas ścienny (wall-clock) w sekundach (double).
  omp_get_wtick()                 - Zwraca rozdzielczość zegara omp_get_wtime().

[Blokady zwykłe (omp_lock_t)]
  omp_init_lock(&lock)            - Inicjalizuje blokadę.
  omp_destroy_lock(&lock)         - Zwalnia zasoby blokady.
  omp_set_lock(&lock)             - Zakłada blokadę (czeka, aż będzie wolna).
  omp_unset_lock(&lock)           - Zwalnia blokadę.
  omp_test_lock(&lock)            - Próbuje założyć blokadę bez czekania (zwraca bool/int).

[Blokady zagnieżdżone (omp_nest_lock_t)]
  omp_init_nest_lock(&lock)       - Inicjalizuje blokadę zagnieżdżoną.
  omp_destroy_nest_lock(&lock)    - Zwalnia zasoby blokady.
  omp_set_nest_lock(&lock)        - Zakłada blokadę (ten sam wątek może wielokrotnie).
  omp_unset_nest_lock(&lock)      - Zmniejsza licznik / zwalnia blokadę.
  omp_test_nest_lock(&lock)       - Próbuje założyć blokadę bez czekania.


--------------------------------------------------------------------------------
4. ZMIENNE ŚRODOWISKOWE
--------------------------------------------------------------------------------
Przykład użycia (Linux/macOS): export OMP_NUM_THREADS=8
Przykład użycia (PowerShell) : $env:OMP_NUM_THREADS=8

  OMP_NUM_THREADS       - Domyślna liczba wątków.
  OMP_SCHEDULE          - Harmonogram dla schedule(runtime), np. "dynamic,4".
  OMP_DYNAMIC           - Dynamiczna zmiana liczby wątków (TRUE / FALSE).
  OMP_PROC_BIND         - Przypinanie wątków (true, false, master, close, spread).
  OMP_PLACES            - Miejsca dla OMP_PROC_BIND (threads, cores, sockets).
  OMP_STACKSIZE         - Rozmiar stosu dla każdego wątku (np. 16M).
  OMP_WAIT_POLICY       - Zachowanie czekających wątków (ACTIVE / PASSIVE).
  OMP_MAX_ACTIVE_LEVELS - Maksymalna liczba poziomów zagnieżdżenia.
  OMP_CANCELLATION      - Włącza obsługę dyrektywy cancel (TRUE / FALSE).

================================================================================
*/