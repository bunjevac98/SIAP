# SIAP

Project for master.

## Cilj projekta

Cilj projekta je predikcija buduce 20-dnevne realizovane volatilnosti (`target_vol_20`) za akcije iz S&P 500 skupa podataka, na osnovu istorijskih dnevnih cena i volumena trgovanja. Prakticno, model za svaki ticker procenjuje koliko ce prinosi biti promenljivi u narednih 20 trgovackih dana.

Projekat je organizovan kroz dva glavna dela:

- `projekat.py` sluzi za pripremu i generisanje atributa.
- `modeling.py` radi EDA, podelu skupa, treniranje modela i evaluaciju.

## Predprocesiranje podataka

Predprocesiranje je kljucno jer se sirovi berzanski podaci ne mogu direktno koristiti za modelovanje volatilnosti. U projektu se radi sledece:

1. Ucitava se ulazni CSV fajl i automatski prepoznaju kolone `Name`, `date`, `open`, `high`, `low`, `close` i po potrebi `volume`.
2. Nazivi kolona se standardizuju kako bi ostatak pipeline-a radio nad istom semom, bez obzira na originalni naziv kolone.
3. Kolona `date` se konvertuje u datum, a zatim se podaci sortiraju po ticker-u i datumu.
4. Podaci se filtriraju od zadatog datuma nadalje, kako bi analiza bila fokusirana na noviji period.
5. Redovi sa nedostajucim `open`, `high` ili `low` vrednostima se uklanjaju jer ti podaci direktno ulaze u konstrukciju atributa.
6. Za svaki ticker se racuna logaritamski prinos:

   `log_return = ln(close_t / close_t-1)`

   Log-prinos je standardan izbor u finansijama jer je pogodniji za statisticku analizu od prostog procentualnog prinosa.

7. Racunaju se istorijske volatilnosti:
   `vol_5`, `vol_20` i `vol_60` kao rolling standardna devijacija log-prinosa na 5, 20 i 60 dana.
8. Definise se ciljna promenljiva `target_vol_20` kao standardna devijacija buducih 20 log-prinosa. Ovo je sustina zadatka, jer model ne predvidja danasnju, vec buducu volatilnost.
9. Racuna se `ewma_vol`, odnosno eksponencijalno zagladjena volatilnost, koja novijim prinosima daje vecu tezinu.
10. Kreira se `jump_flag`, indikator naglog skoka, kada je apsolutni log-prinos veci od `2.5 * vol_20`.
11. Ako `volume` ne postoji, kolona se kreira kao `NaN`, a zatim se uvodi `log_volume = log1p(volume)` da bi se smanjio uticaj ekstremno velikih volumena.
12. Formira se `range_rel = (high - low) / close`, koji meri dnevni cenovni raspon relativno u odnosu na zatvaranje.
13. Kreiraju se kasnece promenljive:
   `ret_lag_1` do `ret_lag_5` i `vol_lag_1` do `vol_lag_5`.
14. Kreiraju se rolling agregati:
   `ret_roll_mean_20` i `ret_roll_std_20`.
15. Skup se deli hronoloski po svakom ticker-u na:
   `train` 70%, `val` 15% i `test` 15%.

Ovakva podela je bitna zato sto kod vremenskih serija ne sme da dodje do curenja informacija iz buducnosti u trening skup.

U fazi modelovanja dodatno se radi:

- izbacivanje redova sa `NaN` vrednostima u atributima i targetu,
- standardizacija atributa pomocu `StandardScaler`,
- cuvanje skalera radi kasnije reprodukcije rezultata.

## Definicija i objasnjenje atributa

Ispod je pregled najvaznijih atributa i njihove uloge u modelu.

| Atribut | Objasnjenje | Uloga u modelu |
| --- | --- | --- |
| `date` | Datum opservacije. | Obezbedjuje vremenski redosled i korektnu podelu skupa. |
| `Name` | Oznaka akcije, odnosno ticker. | Omogucava grupisanje po kompaniji i racunanje atributa po ticker-u. |
| `open`, `high`, `low`, `close` | Osnovne dnevne OHLC cene. | Polazne promenljive iz kojih se grade prinosi, raspon i volatilnost. |
| `volume` | Broj istrgovanih akcija tog dana. | Koristi se kao indikator intenziteta trgovanja. |
| `log_return` | `ln(close_t / close_t-1)`. | Predstavlja osnovnu finansijsku promenljivu iz koje se izvode volatilnosti. |
| `vol_5`, `vol_20`, `vol_60` | Rolling standardna devijacija log-prinosa na 5, 20 i 60 dana. | Mera kratkorocne, srednjorocne i dugorocne istorijske volatilnosti. |
| `target_vol_20` | Standardna devijacija buducih 20 log-prinosa. | Ciljna promenljiva koju model predvidja. |
| `ewma_vol` | EWMA volatilnost sa jacim tezinskim uticajem novijih prinosa. | Alternativna, adaptivnija mera rizika od obicne rolling volatilnosti. |
| `baseline_naive` | Jednako `vol_20`. | Jednostavna bazna prognoza: sutrasnja volatilnost slicna danasnjoj. |
| `baseline_ewma` | Jednako `ewma_vol`. | Bazni model zasnovan na eksponencijalnom zagladjivanju. |
| `jump_flag` | `1` ako je `abs(log_return) > 2.5 * vol_20`, inace `0`. | Obelezava dane sa neuobicajeno velikim pomeranjem cene. |
| `log_volume` | `log1p(volume)`. | Umanjuje asimetriju volumena i smanjuje uticaj ekstremnih vrednosti. |
| `range_rel` | `(high - low) / close`. | Mera unutardnevnog raspona i turbulencije. |
| `ret_lag_1` ... `ret_lag_5` | Kasnjenja dnevnih log-prinosa. | Hvataju kratkorocnu dinamiku i sekvencijalne obrasce. |
| `vol_lag_1` ... `vol_lag_5` | Kasnjenja istorijske volatilnosti `vol_20`. | Daju modelu informaciju o skorijem trendu rizika. |
| `ret_roll_mean_20` | Rolling sredina log-prinosa na 20 dana. | Oznacava kratkorocni smer i prosecan momentum. |
| `ret_roll_std_20` | Jednako `vol_20`. | Dodatna reprezentacija istorijske promenljivosti prinosa. |
| `split` | Oznaka `train`, `val` ili `test`. | Definise gde se opservacija koristi u pipeline-u. |

Najvaznija razlika koju treba jasno naglasiti u izvestaju jeste sledeca:

- `vol_20`, `vol_5`, `vol_60`, `ewma_vol` opisuju istorijsku volatilnost.
- `target_vol_20` opisuje buducu volatilnost.

Dakle, model koristi istoriju da bi predvideo sta ce se desiti u narednom periodu.

## Izvestaj

Kratak rezime rezultata i grafika iz `outputs/`.

### Summary metrics

| Model | MAE | RMSE | MSE |
| --- | --- | --- | --- |
| baseline_naive | 0.008222 | 0.013133 | 0.000172 |
| baseline_ewma | 0.007861 | 0.012191 | 0.000149 |
| LinearRegression | 0.006469 | 0.010202 | 0.000104 |
| Ridge | 0.006469 | 0.010202 | 0.000104 |
| RandomForest | 0.006293 | 0.010069 | 0.000101 |
| HistGradientBoosting | 0.006178 | 0.009934 | 0.000099 |
| LSTM | 0.007137 | 0.011111 | 0.000123 |

Najbolji rezultat na test skupu daje `HistGradientBoosting` sa `RMSE = 0.009934`, sto pokazuje da nelinearni modeli bolje hvataju obrasce volatilnosti od prostih baseline pristupa i linearnih modela.

## Eksplorativna analiza podataka (EDA)

Eksplorativna analiza je uradjena nad obradjenim skupom i vizuelizovana kroz grafikone iz foldera `outputs/`.

### 1. Kvalitet podataka i nedostajuce vrednosti

Missing values:
![Missing values](outputs/missing_values.png)

Zakljucak:

- U skupu postoje nedostajuce vrednosti, ali su one uglavnom posledica konstrukcije rolling i lag atributa.
- To je ocekivano, jer prvi deo vremenske serije nema dovoljno prethodnih opservacija za racunanje prozora od 5, 20 ili 60 dana.
- Dodatno, `target_vol_20` ima nedostajuce vrednosti pri kraju serije, jer za poslednjih 20 dana ne postoji kompletan buduci prozor.
- Sa stanovista EDA i data quality analize, ovo nisu "slucajne" greske u podacima, vec strukturno ocekivane praznine nastale usled feature engineering-a.

### 2. Raspodela ciljne promenljive

Target distribution:
![Target distribution](outputs/target_dist.png)

Zakljucak:

- Raspodela `target_vol_20` nije uniformna niti simetricna.
- Najveci broj opservacija pripada niskim i srednjim nivoima volatilnosti.
- Manji broj opservacija pripada epizodama visoke volatilnosti, sto je ocekivano za finansijske vremenske serije.
- Ovo znaci da model uglavnom uci na "normalnim" periodima, dok su krizni ili turbulentni periodi redji i tezi za predikciju.

### 3. Boxplot ciljne promenljive i autlajeri

Target boxplot:
![Target boxplot](outputs/target_boxplot.png)

Zakljucak:

- Boxplot dodatno potvrdjuje da raspodela targeta nije simetricna i da ima izrazen desni rep.
- Vidljivi su autlajeri, odnosno retki periodi izrazito visoke volatilnosti.
- Ovaj prikaz je koristan jer jasnije odvaja tipicne vrednosti od ekstremnih epizoda nego sam histogram.

### 4. Prosecna volatilnost po ticker-u

Top 20 tickera po srednjoj volatilnosti:
![Top 20 by vol](outputs/top20_by_vol.png)

Zakljucak:

- Volatilnost nije ista za sve akcije.
- Odredjeni ticker-i sistematski imaju visu prosecnu buducu volatilnost od drugih.
- To opravdava grupisanje i podelu podataka po ticker-u, a ne posmatranje svih akcija kao potpuno homogenog skupa.

### 5. Odnos kratkorocne i dugorocne volatilnosti

vol_5 vs vol_60:
![vol_5 vs vol_60](outputs/vol_5_vs_vol_60.png)

Zakljucak:

- Grafik prikazuje prosecnu vrednost `vol_60` kroz intervale `vol_5`, uz zasenceni raspon srednjih 50% vrednosti.
- Vidi se jasan rastuci trend: kada raste kratkorocna volatilnost, raste i dugorocna volatilnost.
- Zasenceni pojas pokazuje da postoji varijabilnost unutar svakog intervala, ali da opsti trend ostaje pozitivan.
- Ovakav prikaz je pregledniji za prezentaciju, jer jasnije pokazuje prosecnu vezu izmedju dva kontinualna atributa.

### 6. Korelacije sa target promenljivom

Na osnovu fajla `outputs/feature_target_correlation.csv`, najjace pozitivne korelacije sa `target_vol_20` imaju:

- `vol_60`: `0.6283`
- `ewma_vol`: `0.5803`
- `vol_20` i `ret_roll_std_20`: `0.5462`
- `vol_lag_1`: `0.5343`
- `range_rel`: `0.5252`

Interpretacija:

- Buduca volatilnost je najsnaznije povezana sa istorijskom volatilnoscu.
- To je intuitivno, jer volatilnost na trzistu ima osobinu klasterovanja: mirni periodi prate mirne periode, a turbulentni prate turbulentne.
- `range_rel` ima visoku korelaciju, sto znaci da dnevni raspon cene nosi korisnu informaciju o buducem riziku.
- `log_volume` i `volume` imaju slabiju, ali pozitivnu vezu sa targetom.
- `ret_lag_*` atributi imaju malu negativnu korelaciju, pa sami po sebi nisu dovoljno jaki prediktori kao mere volatilnosti.

Posebno je korisno naglasiti da korelacija govori o smeru i jacini linearne veze, ali ne govori automatski koliko je atribut vazan u nelinearnom modelu.

### 7. Feature importance iz Random Forest modela

Na osnovu fajla `outputs/feature_importances_rf.csv`, najvazniji atributi su:

- `vol_60`: `0.4961`
- `range_rel`: `0.0756`
- `log_volume`: `0.0525`
- `ret_roll_mean_20`: `0.0525`
- `ret_roll_std_20`: `0.0387`

Interpretacija:

- `vol_60` je ubedljivo najznacajniji atribut u Random Forest modelu.
- To znaci da dugorocniji volatilni rezim akcije daje najvise informacije za procenu buduce 20-dnevne volatilnosti.
- `range_rel` i `log_volume` dopunjuju sliku kroz unutardnevnu nestabilnost i jacinu trgovanja.
- Feature importance i korelacije nisu ista stvar: atribut moze imati umerenu korelaciju, a da ipak bude veoma koristan u grananjima nelinearnog modela.

### 8. Poredjenje greske na jump i non-jump danima

Jump vs non-jump MAE:
![Jump error MAE](outputs/jump_error_mae.png)

Prema `outputs/jump_error_metrics.csv`:

- `non_jump` MAE = `0.006159`
- `jump` MAE = `0.006894`

Interpretacija:

- Model pravi vecu gresku u periodima kada postoji nagli skok.
- To je ocekivano, jer su jump dogadjaji redji, manje stabilni i tezi za predikciju.
- Ovaj rezultat pokazuje da model radi bolje u regularnim uslovima nego u ekstremnim trzistnim epizodama.

### 9. Vizuelno poredjenje stvarnih i predvidjenih vrednosti

True vs Pred (primer):
![True vs Pred](outputs/true_vs_pred_FB.png)

Zakljucak:

- Model relativno dobro prati opsti nivo volatilnosti.
- U mirnijim periodima greske su manje i predikcija je stabilnija.
- U periodima naglih promena predikcija zaostaje ili potcenjuje intenzitet skoka, sto je tipicno za ovakav problem.

## Kratak EDA sazetak za prezentaciju

Ako treba da ovo prepricas na Canva/Canvas slajdu ili usmeno, najkraci dobar sazetak je:

1. Ciljna promenljiva `target_vol_20` je asimetricna i dominiraju mirniji periodi, dok su visoke volatilnosti redje.
2. Istorijske mere volatilnosti, posebno `vol_60`, `ewma_vol` i `vol_20`, najvise objasnjavaju buducu volatilnost.
3. Unutardnevni raspon (`range_rel`) i obim trgovanja (`log_volume`) nose dodatnu korisnu informaciju.
4. Model najbolje radi u normalnim uslovima, dok su jump periodi tezi za predikciju.
5. Najbolji model je `HistGradientBoosting`, sto ukazuje da odnos izmedju atributa i buduce volatilnosti nije potpuno linearan.

## Zakljucak

Projekat pokazuje da se buduca realizovana volatilnost moze razumno predvidjati koristeci istorijske prinose, rolling volatilnosti, lag atribute i jednostavne mere trzisne aktivnosti. Najvaznija poruka analize je da su istorijske mere rizika daleko informativnije od samih prinosa, a da ekstremni trzisni dogadjaji i dalje ostaju najtezi slucajevi za modelovanje.

osmajic-mihaela git username


-----------------------------------------------------------------------------------------------------------------------------------------------------------
Kako da objasniš svaki atribut

date: datum posmatranja. Koristi se da podaci ostanu u pravilnom vremenskom redosledu.

Name: oznaka akcije, odnosno ticker. Potrebna je da se atributi računaju posebno za svaku kompaniju.

open: cena otvaranja tog dana. Predstavlja početni nivo cene u dnevnom intervalu.

high: najviša cena tog dana. Koristi se za merenje dnevnog raspona kretanja.

low: najniža cena tog dana. Zajedno sa high meri unutardnevnu nestabilnost.

close: cena zatvaranja tog dana. Najvažnija je za računanje prinosa, jer se iz nje izvodi promena cene kroz vreme.

volume: obim trgovanja tog dana. Pokazuje koliko je tržište bilo aktivno.

log_return: logaritamski prinos, ln(close_t / close_t-1). On meri relativnu promenu cene iz dana u dan i standardan je u finansijskoj analizi.

vol_5: standardna devijacija log-prinosa u poslednjih 5 dana. Predstavlja kratkoročnu volatilnost.

vol_20: standardna devijacija log-prinosa u poslednjih 20 dana. Predstavlja srednjoročnu istorijsku volatilnost.

vol_60: standardna devijacija log-prinosa u poslednjih 60 dana. Predstavlja dugoročniji volatilni režim i u ovom projektu se pokazuje kao veoma važan atribut.

target_vol_20: standardna devijacija budućih 20 log-prinosa. To je ono što model pokušava da predvidi, dakle buduću volatilnost.

ewma_vol: eksponencijalno zaglađena volatilnost. Novijim prinosima daje veću težinu, pa brže reaguje na promene od obične rolling volatilnosti.

baseline_naive: postavljen je jednako vol_20. To je jednostavna referentna prognoza koja pretpostavlja da će buduća volatilnost biti slična sadašnjoj.

baseline_ewma: postavljen je jednako ewma_vol. To je druga bazna prognoza, malo adaptivnija od prethodne.

jump_flag: indikator naglog skoka. Dobija vrednost 1 kada je apsolutni dnevni prinos veći od 2.5 * vol_20, a inače 0. Služi za analizu koliko model greši u ekstremnim danima.

log_volume: logaritamski transformisan obim trgovanja, log1p(volume). Ova transformacija smanjuje uticaj ekstremno velikih volumena i čini raspodelu stabilnijom.

range_rel: relativni dnevni raspon, (high - low) / close. On pokazuje koliko je cena oscilovala unutar dana u odnosu na nivo zatvaranja.

ret_lag_1: log-prinos od prethodnog dana. Modelu daje najskoriju informaciju o kretanju cene.

ret_lag_2: log-prinos od pre dva dana. Dodaje malo duži kratkoročni kontekst.

ret_lag_3: log-prinos od pre tri dana. Pomaže da model vidi obrazac u nizu prinosa.

ret_lag_4: log-prinos od pre četiri dana. Koristi se za hvatanje kratkih sekvenci promena.

ret_lag_5: log-prinos od pre pet dana. Zaokružuje sedmicu kratkoročne dinamike.

vol_lag_1: vrednost vol_20 od prethodnog dana. Daje modelu informaciju o skorošnjem nivou rizika.

vol_lag_2: vrednost vol_20 od pre dva dana. Pomaže da se vidi da li volatilnost raste ili opada.

vol_lag_3: vrednost vol_20 od pre tri dana. Nastavlja praćenje kratkoročnog trenda rizika.

vol_lag_4: vrednost vol_20 od pre četiri dana. Korisna je za prepoznavanje upornosti volatilnosti.

vol_lag_5: vrednost vol_20 od pre pet dana. Zatvara kratki istorijski prozor volatilnosti.

ret_roll_mean_20: prosečan log-prinos u poslednjih 20 dana. Može da ukaže na smer kretanja cene, odnosno momentum.

ret_roll_std_20: standardna devijacija log-prinosa u poslednjih 20 dana. U suštini je ista informacija kao vol_20, samo pod drugim imenom.

split: oznaka da li red pripada train, val ili test delu skupa. Ne služi za učenje obrasca nego za pravilnu podelu podataka.
