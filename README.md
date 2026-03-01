# SIAP
Project for master

## Izvestaj
Kratak rezime rezultata i grafika iz `outputs/`.

### Summary metrics
| Model | MAE | RMSE | MSE |
| --- | --- | --- | --- |
| baseline_naive | 0.008222 | 0.013133 | 0.000172 |
| baseline_ewma | 0.007861 | 0.012191 | 0.000149 |
| LinearRegression | 0.007018 | 0.010605 | 0.000112 |
| Ridge | 0.007018 | 0.010605 | 0.000112 |
| RandomForest | 0.006957 | 0.010739 | 0.000115 |
| HistGradientBoosting | 0.006692 | 0.010398 | 0.000108 |
| LSTM | 0.007288 | 0.011201 | 0.000125 |

### Grafovi
Target distribution:
![Target distribution](outputs/target_dist.png)

Top 20 tickera po srednjoj volatilnosti:
![Top 20 by vol](outputs/top20_by_vol.png)

True vs Pred (primer):
![True vs Pred](outputs/true_vs_pred_FB.png)

vol_5 vs vol_60:
![vol_5 vs vol_60](outputs/vol_5_vs_vol_60.png)
Kratka analiza: raspodela `vol_5` je siri/varijabilnija od `vol_60`, sto ukazuje na jace kratkorocne skokove u odnosu na dugorocniju volatilnost.

Jump vs non-jump MAE:
![Jump error MAE](outputs/jump_error_mae.png)

### Feature importance i korelacije
RF feature importance pokazuje da najvise doprinose `ret_roll_std_20`, `range_rel` i `ret_roll_mean_20`, dok `log_volume` i pojedinacni `ret_lag_*` imaju manji doprinos. Korelacije sa targetom su najvise vezane za volatilnost: `ewma_vol`, `vol_20`/`ret_roll_std_20` i `vol_lag_*` imaju najjacu pozitivnu vezu, sto je intuitivno jer target meri buducu realizovanu volatilnost. Uporedjenje greske na jump/non-jump je sacuvano u `outputs/jump_error_metrics.csv` i grafu `outputs/jump_error_mae.png`.
