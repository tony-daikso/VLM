# 試過的全部設定（每個 run 的 lr × wd：最佳 epoch 與 OOF macro）


## E0（E0 單窗（baseline）｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E0/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7928 |

## E0__max（E0 單窗（baseline）｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E0__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7921 |

## E0__mean（E0 單窗（baseline）｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E0__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7936 |

## E1_bone（E1 單窗（骨窗）｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_bone/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7895 |

## E1_bone__max（E1 單窗（骨窗）｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_bone__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7902 |

## E1_bone__mean（E1 單窗（骨窗）｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_bone__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7914 |

## E1_lung（E1 單窗（肺窗）｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_lung/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7895 |

## E1_lung__max（E1 單窗（肺窗）｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_lung__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7882 |

## E1_lung__mean（E1 單窗（肺窗）｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_lung__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7914 |

## E1_mediastinal（E1 單窗（縱膈窗）｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_mediastinal/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7809 |

## E1_mediastinal__max（E1 單窗（縱膈窗）｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_mediastinal__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7768 |

## E1_mediastinal__mean（E1 單窗（縱膈窗）｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E1_mediastinal__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7835 |

## E2（E2 多窗 concat｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E2/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.8037 |

## E2__max（E2 多窗 concat｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E2__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7979 |

## E2__mean（E2 多窗 concat｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E2__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.8047 |

## E3（E3 器官窗 gate｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E3/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7908 |

## E3__max（E3 器官窗 gate｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E3__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7900 |

## E3__mean（E3 器官窗 gate｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E3__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7916 |

## E3_late（E3_late 每窗頭＋gate｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E3_late/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7949 |

## E3_late__max（E3_late 每窗頭＋gate｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E3_late__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7936 |

## E3_late__mean（E3_late 每窗頭＋gate｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E3_late__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7961 |

## E4（E4 固定 preset｜設定檔（混合）；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E4/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7900 |

## E4__max（E4 固定 preset｜全 MIL max；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E4__max/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7870 |

## E4__mean（E4 固定 preset｜全平均；完整格點 3 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/E4__mean/hp_grid.csv`）

|     lr |     wd |   epochs |   oof_macro_auroc |
|-------:|-------:|---------:|------------------:|
| 0.0010 | 0.0001 |  10.0000 |            0.7919 |

## stack_radar5_owlbest（堆疊 stack_radar5_owlbest；完整格點 6 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/stack_radar5_owlbest/hp_grid.csv`）

|   setting | kind   |      C |   nested_oof_macro_auroc |
|----------:|:-------|-------:|-------------------------:|
|         0 | same   | 0.0100 |                   0.8447 |
|         1 | same   | 0.1000 |                   0.8447 |
|         2 | same   | 1.0000 |                   0.8446 |
|         3 | all    | 0.0100 |                   0.8404 |
|         4 | all    | 0.1000 |                   0.8362 |
|         5 | all    | 1.0000 |                   0.8330 |

## stack_radarlin_owlbest（堆疊 stack_radarlin_owlbest；完整格點 6 列在 `/home/advantech/Desktop/Tony/VLM/ctrate_owl18/owl_probe/debug/runs/stack_radarlin_owlbest/hp_grid.csv`）

|   setting | kind   |      C |   nested_oof_macro_auroc |
|----------:|:-------|-------:|-------------------------:|
|         0 | same   | 0.0100 |                   0.8392 |
|         1 | same   | 0.1000 |                   0.8393 |
|         2 | same   | 1.0000 |                   0.8393 |
|         3 | all    | 0.0100 |                   0.8366 |
|         4 | all    | 0.1000 |                   0.8349 |
|         5 | all    | 1.0000 |                   0.8344 |
