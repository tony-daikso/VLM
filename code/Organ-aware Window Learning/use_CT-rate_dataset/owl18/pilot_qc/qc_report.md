# pilot QC (60 cases, /media/daikso/Tony/CT-rate/owl18/pilot/pilot/out)

nnU-Net norm: {'max': 37283.0, 'mean': -50.38697721419439, 'median': 42.0, 'min': -28071.0, 'percentile_00_5': -1004.0, 'percentile_99_5': 1588.0, 'std': 503.39235619144}

prep shape (z,y,x) median [113.5, 122.5, 122.5], min [79, 90, 90], max [186, 154, 154]; patch [112, 112, 128]

## 1. units

| unit | present_rate | vox_min | vox_p5 | vox_median | tiles_1 | tiles_2 | tiles_ge3 | tiles_max | min_tile_vox | tile_cover_min | tile_oob_rate | hu_median_in_mask(med over cases) | hu_median_in_mask(min..max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lung_upper_lobe_left | 1.000 | 11061 | 18820.100 | 37447.500 | 1.000 | 0.000 | 0.000 | 1 | 11061 | 1.000 | 1.000 | -841.500 | -921..-305 |
| lung_lower_lobe_left | 1.000 | 8632 | 13795.550 | 34701.000 | 1.000 | 0.000 | 0.000 | 1 | 8632 | 1.000 | 1.000 | -806.000 | -918..36 |
| lung_upper_lobe_right | 1.000 | 6933 | 15165.200 | 31450.000 | 1.000 | 0.000 | 0.000 | 1 | 6933 | 1.000 | 1.000 | -835.500 | -913..-565 |
| lung_middle_lobe_right | 1.000 | 4396 | 6351.250 | 13608.500 | 1.000 | 0.000 | 0.000 | 1 | 4396 | 1.000 | 1.000 | -849.000 | -924..-6 |
| lung_lower_lobe_right | 1.000 | 731 | 11474.150 | 35060.000 | 1.000 | 0.000 | 0.000 | 1 | 731 | 1.000 | 1.000 | -776.500 | -916..-17 |
| heart | 1.000 | 12828 | 13993.800 | 19592.500 | 1.000 | 0.000 | 0.000 | 1 | 12828 | 1.000 | 0.967 | 37.000 | 22..47 |
| aorta | 1.000 | 3818 | 4000.800 | 7445.000 | 0.967 | 0.033 | 0.000 | 2 | 3818 | 1.000 | 0.883 | 39.500 | 21..55 |
| pulmonary_vein | 1.000 | 463 | 516.350 | 839.500 | 1.000 | 0.000 | 0.000 | 1 | 463 | 1.000 | 0.933 | 33.000 | -10..63 |
| great_vessels | 1.000 | 1297 | 1374.550 | 2280.500 | 1.000 | 0.000 | 0.000 | 1 | 1297 | 1.000 | 1.000 | 37.000 | 12..57 |
| trachea | 1.000 | 615 | 694.800 | 1243.000 | 1.000 | 0.000 | 0.000 | 1 | 615 | 1.000 | 1.000 | -955.000 | -1015..-599 |
| esophagus | 1.000 | 660 | 794.850 | 1288.000 | 1.000 | 0.000 | 0.000 | 1 | 660 | 1.000 | 1.000 | 23.500 | -55..59 |
| stomach | 1.000 | 3096 | 5427.200 | 8427.500 | 1.000 | 0.000 | 0.000 | 1 | 3096 | 1.000 | 1.000 | 15.500 | -940..38 |
| thoracic_spine | 1.000 | 8213 | 8891.050 | 13503.500 | 0.983 | 0.017 | 0.000 | 2 | 8213 | 1.000 | 0.983 | 274.000 | 123..444 |
| ribs_left | 1.000 | 3751 | 3930.000 | 7146.500 | 0.733 | 0.267 | 0.000 | 2 | 3751 | 1.000 | 1.000 | 355.500 | 159..818 |
| ribs_right | 1.000 | 3751 | 4094.600 | 7000.500 | 0.667 | 0.333 | 0.000 | 2 | 3751 | 1.000 | 1.000 | 193.750 | 32..515 |
| sternum | 1.000 | 4503 | 4929.500 | 7851.000 | 0.983 | 0.017 | 0.000 | 2 | 4503 | 1.000 | 1.000 | 102.500 | 50..251 |

not present (case, unit, voxels): []

tile_cover = sum of tile n_vox / unit voxels (>1 when tiles overlap); tile_oob_rate = tiles reaching outside the volume (padded with pad_hu)

## 2. orientation (unit centroids in RAS index space; x grows to patient right)

- heart_left_of_spine: 60/60
- sternum_anterior_to_spine: 60/60
- stomach_left_of_spine: 59/60  FAIL ids: ['train_17999_g_1']
- left_lung_label_on_left: 60/60
- trachea_above_heart: 60/60
- heart_above_stomach: 60/60
- upper_lobe_above_lower: 60/60
- heart centroid minus spine centroid along x, mm (negative = patient left): median -23.5, min -58.6, max -9.0

## 3. windows: HU inside the unit masks mapped to [0,1] by each window (mean over cases x units)

sat_lo / sat_hi = fraction of mask voxels clipped at the window floor / ceiling; p05/p50/p95/std01 on the [0,1] scale

| group | window | sat_lo | sat_hi | p05 | p50 | p95 | std01 |
|---|---|---|---|---|---|---|---|
| lung_units | baseline | 0.006 | 0.000 | 0.038 | 0.085 | 0.304 | 0.088 |
| lung_units | lung | 0.000 | 0.009 | 0.296 | 0.377 | 0.756 | 0.144 |
| lung_units | mediastinal | 0.928 | 0.006 | 0.000 | 0.006 | 0.169 | 0.110 |
| lung_units | bone | 0.851 | 0.000 | 0.001 | 0.006 | 0.165 | 0.072 |
| mediastinal_units | baseline | 0.005 | 0.000 | 0.279 | 0.397 | 0.437 | 0.057 |
| mediastinal_units | lung | 0.000 | 0.038 | 0.713 | 0.916 | 0.975 | 0.093 |
| mediastinal_units | mediastinal | 0.063 | 0.009 | 0.136 | 0.469 | 0.708 | 0.174 |
| mediastinal_units | bone | 0.036 | 0.001 | 0.163 | 0.292 | 0.350 | 0.062 |
| bone_units | baseline | 0.000 | 0.003 | 0.379 | 0.480 | 0.690 | 0.097 |
| bone_units | lung | 0.000 | 0.599 | 0.885 | 0.988 | 1.000 | 0.044 |
| bone_units | mediastinal | 0.009 | 0.463 | 0.353 | 0.861 | 1.000 | 0.222 |
| bone_units | bone | 0.001 | 0.008 | 0.266 | 0.411 | 0.709 | 0.138 |

## 4. embeddings

files per window: {'baseline': 60, 'lung': 60, 'mediastinal': 60, 'bone': 60}; emb shape per case (16, 448), stages [1, 2, 3] dims [64, 128, 256] (sum 448)
same id order in every window: True; emb ids == patches ids: True

| window | n_nan | n_inf | present_but_zero | absent_nonzero | n_fallback | L2_stage1(mean) | L2_stage1(min) | rawnorm_stage1(mean) | L2_stage2(mean) | L2_stage2(min) | rawnorm_stage2(mean) | L2_stage3(mean) | L2_stage3(min) | rawnorm_stage3(mean) | dim_std_over_cases(min) | dim_std_over_cases(mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 0 | 0 | 0 | 3 | 1.0000 | 0.9995 | 1.4572 | 1.0000 | 0.9977 | 1.1816 | 0.9999 | 0.9907 | 0.3328 | 0.0000 | 0.0203 |
| lung | 0 | 0 | 0 | 0 | 3 | 1.0000 | 0.9993 | 1.4002 | 1.0000 | 0.9974 | 1.2189 | 0.9999 | 0.9896 | 0.3369 | 0.0000 | 0.0216 |
| mediastinal | 0 | 0 | 0 | 0 | 3 | 1.0000 | 0.9995 | 1.2739 | 1.0000 | 0.9970 | 0.9971 | 0.9999 | 0.9891 | 0.3006 | 0.0000 | 0.0221 |
| bone | 0 | 0 | 0 | 0 | 3 | 1.0000 | 0.9995 | 1.3712 | 1.0000 | 0.9978 | 1.1041 | 0.9999 | 0.9887 | 0.3212 | 0.0000 | 0.0205 |

L2 per stage is after per-stage L2 normalisation and tile averaging (1.0 for single-tile units, <1 when tiles differ); rawnorm = norm before normalisation

### cosine similarity between different cases, same unit (448-d)

| unit | baseline med | baseline min | baseline max | lung med | lung min | lung max | mediastinal med | mediastinal min | mediastinal max | bone med | bone min | bone max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lung_upper_lobe_left | 0.927 | 0.708 | 0.984 | 0.921 | 0.705 | 0.986 | 0.926 | 0.743 | 0.987 | 0.924 | 0.716 | 0.984 |
| lung_lower_lobe_left | 0.887 | 0.364 | 0.981 | 0.881 | 0.383 | 0.980 | 0.912 | 0.568 | 0.976 | 0.903 | 0.448 | 0.975 |
| lung_upper_lobe_right | 0.928 | 0.691 | 0.980 | 0.923 | 0.703 | 0.982 | 0.926 | 0.709 | 0.978 | 0.929 | 0.726 | 0.977 |
| lung_middle_lobe_right | 0.895 | 0.454 | 0.976 | 0.891 | 0.465 | 0.978 | 0.872 | 0.566 | 0.967 | 0.890 | 0.467 | 0.967 |
| lung_lower_lobe_right | 0.876 | 0.532 | 0.981 | 0.872 | 0.541 | 0.984 | 0.903 | 0.526 | 0.982 | 0.895 | 0.517 | 0.982 |
| heart | 0.926 | 0.826 | 0.981 | 0.924 | 0.827 | 0.978 | 0.890 | 0.709 | 0.969 | 0.918 | 0.778 | 0.979 |
| aorta | 0.903 | 0.753 | 0.967 | 0.899 | 0.732 | 0.971 | 0.876 | 0.630 | 0.959 | 0.896 | 0.705 | 0.963 |
| pulmonary_vein | 0.877 | 0.684 | 0.958 | 0.873 | 0.670 | 0.953 | 0.822 | 0.628 | 0.942 | 0.870 | 0.686 | 0.952 |
| great_vessels | 0.905 | 0.729 | 0.969 | 0.897 | 0.676 | 0.962 | 0.862 | 0.696 | 0.951 | 0.894 | 0.734 | 0.968 |
| trachea | 0.888 | 0.750 | 0.970 | 0.879 | 0.742 | 0.962 | 0.849 | 0.712 | 0.964 | 0.882 | 0.738 | 0.968 |
| esophagus | 0.852 | 0.643 | 0.952 | 0.845 | 0.666 | 0.950 | 0.843 | 0.597 | 0.952 | 0.850 | 0.650 | 0.950 |
| stomach | 0.831 | 0.571 | 0.946 | 0.831 | 0.565 | 0.946 | 0.801 | 0.492 | 0.933 | 0.826 | 0.514 | 0.947 |
| thoracic_spine | 0.942 | 0.841 | 0.982 | 0.916 | 0.777 | 0.982 | 0.938 | 0.803 | 0.981 | 0.944 | 0.857 | 0.982 |
| ribs_left | 0.937 | 0.801 | 0.984 | 0.912 | 0.774 | 0.981 | 0.930 | 0.777 | 0.981 | 0.938 | 0.810 | 0.984 |
| ribs_right | 0.926 | 0.722 | 0.983 | 0.903 | 0.716 | 0.977 | 0.920 | 0.749 | 0.981 | 0.925 | 0.744 | 0.982 |
| sternum | 0.923 | 0.771 | 0.976 | 0.917 | 0.769 | 0.974 | 0.932 | 0.835 | 0.983 | 0.925 | 0.783 | 0.977 |

cosine between the mean embeddings of different units (mediastinal): median 0.595, min 0.284, max 0.899 (max pair: lung_lower_lobe_left / lung_lower_lobe_right)
after removing each unit's mean (mediastinal): case-vs-case cosine median -0.027, p5 -0.386, p95 0.398
cosine same case + unit, different windows (median [min, max]): baseline vs lung: 0.961 [0.643, 0.995]; baseline vs mediastinal: 0.888 [0.653, 0.977]; baseline vs bone: 0.986 [0.859, 0.998]; lung vs mediastinal: 0.856 [0.592, 0.964]; lung vs bone: 0.918 [0.631, 0.990]; mediastinal vs bone: 0.940 [0.797, 0.985]

largest cosine between any two different (case, unit) embeddings (mediastinal): 0.98742; pairs > 0.9999: 0

## 5. extract log

              count       mean       std    min    25%    50%    75%    max
n_windows      60.0   4.000000  0.000000   4.00   4.00   4.00   4.00   4.00
seconds        60.0   1.872500  1.678859   0.64   0.68   2.02   2.50  10.86
peak_gpu_gib   60.0   4.603000  2.408173   2.16   2.16   5.81   6.91   8.44
n_tiles        60.0  16.666667  1.002821  16.00  16.00  16.00  18.00  19.00
n_fallback     60.0   0.050000  0.219784   0.00   0.00   0.00   0.00   1.00

PNGs: orient_train_10108_a_1.png, orient_train_13437_e_1.png, orient_train_15252_a_1.png, orient_train_17227_a_1.png, orient_train_2074_a_1.png, orient_train_6508_a_1.png, windows_train_10108_a_1_lung_lower_lobe_right.png, windows_train_13437_e_1_thoracic_spine.png, windows_train_15252_a_1_heart.png