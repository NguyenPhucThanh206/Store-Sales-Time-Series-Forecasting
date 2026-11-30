# LightGBM tuning summary

Metric is RMSLE, calculated as RMSE on `sales_log1p`. All trials use the existing 57 features. B/C were used for candidate screening; D was run for the B/C winner and the baseline. The earlier `decay365` result is included from its separate run.

| Configuration | B | C | Mean B/C | D | Mean B/C/D |
|---|---:|---:|---:|---:|---:|
| baseline | 0.394410 | 0.378769 | 0.386589 | 0.440623 | 0.404600 |
| decay365 (earlier run) | 0.393028 | 0.379299 | 0.386163 | 0.441074 | 0.404467 |
| bagging_fraction=0.95 | 0.394707 | 0.376968 | 0.385838 | 0.441598 | 0.404424 |
| decay180 | 0.396250 | 0.378776 | 0.387513 | — | — |
| decay730 | 0.394730 | 0.378669 | 0.386700 | — | — |
| leaf31 | 0.395886 | 0.380235 | 0.388061 | — | — |
| leaf63 | 0.395776 | 0.378839 | 0.387307 | — | — |
| depth8 | 0.394683 | 0.379913 | 0.387298 | — | — |
| reg_l1_l2 | 0.395410 | 0.378323 | 0.386866 | — | — |
| lr03 | 0.395813 | 0.378258 | 0.387036 | — | — |
| feature_fraction=0.5 | 0.396698 | 0.379432 | 0.388065 | — | — |
| feature_fraction=0.9 | 0.396090 | 0.378646 | 0.387368 | — | — |
| bagging_fraction=0.6 | 0.397808 | 0.379615 | 0.388712 | — | — |

`bagging_fraction=0.95` has the best measured B/C/D mean, improving on baseline by 0.000176 RMSLE and on `decay365` by 0.000042. It is worse than baseline on D by 0.000975, so the aggregate gain is small and inconsistent across windows. Treat the three leading configurations as practically tied; this is not evidence of a robust improvement. A was already examined in prior experiments and is not an independent holdout.

The experimental `bagging_fraction=0.95` model and predictions are saved in this directory. The tuned validation/test prediction arrays have 27,664 and 28,512 rows respectively. The script keeps all outputs isolated by run directory and does not overwrite the team's shared prediction files.
