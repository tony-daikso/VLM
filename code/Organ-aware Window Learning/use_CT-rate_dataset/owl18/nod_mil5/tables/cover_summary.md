## patch count per case (full grid, all pilot cases)

   count    mean    std    min     10%     50%     90%     max
y                                                             
0  900.0  2565.0  786.0  433.0  1576.0  2506.0  3592.0  6371.0
1  650.0  2797.0  804.0  917.0  1773.0  2739.0  3901.0  6981.0
2  450.0  2682.0  801.0  872.0  1641.0  2654.0  3761.0  4989.0


## det5v2 candidate (pmax>=.5) availability by class

    mean  sum  count
y                   
0  0.722  650    900
1  0.805  523    650
2  0.936  421    450


## 確定 cases with det5v2 pmax>=.5: case-level (largest candidate) — P(>=1 nodule patch among n random)

         cases  N_median  k_any_median  k_centre_median  k_any0_frac  P128_any  P128_centre  P256_any  P256_centre  P512_any  P512_centre  P1024_any  P1024_centre
stratum                                                                                                                                                           
<5 mm      177    2828.0          24.0              4.0          0.0     0.673        0.219     0.859        0.382     0.964        0.602      0.997         0.824
5-10 mm    111    2566.0          44.0              8.0          0.0     0.806        0.326     0.938        0.533     0.989        0.760      0.999         0.923
>10 mm     133    2461.0          51.0             10.0          0.0     0.875        0.395     0.967        0.618     0.995        0.827      1.000         0.948
all        421    2682.0          36.0              7.0          0.0     0.772        0.303     0.914        0.496     0.980        0.715      0.998         0.889


## 確定 cases: per candidate nodule

         nodules  k_any_median  k_centre_median  P256_any  P256_centre  P1024_centre
stratum                                                                             
<5 mm        858          12.0              2.0     0.658        0.197         0.604
5-10 mm      321          12.0              2.0     0.703        0.227         0.672
>10 mm       219          12.0              2.0     0.725        0.222         0.664
all         1398          12.0              2.0     0.679        0.208         0.629
