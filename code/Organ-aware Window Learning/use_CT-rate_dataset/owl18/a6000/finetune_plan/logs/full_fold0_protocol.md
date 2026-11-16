# 全量 TS297 微調 fold 0：事先寫定的協定（2026-11-16 09:45，訓練開始前寫定，之後不改）

- 模型：TS Dataset297 encoder，stage ≥2 微調（tf2）；輸入為肺部 crop 1.5 mm（176×144×208），單窗（nnU-Net CTNorm）；頭為最後兩個 stage 的 mean＋max＋5 個肺葉 mean。設定同 pilot：bs 1、梯度累積 8、bf16、AdamW（encoder 1e-4、頭 1e-3、weight decay 1e-4）、OneCycle（pct .15），**16 個 epoch**；GPU 上限 12 GB；DataLoader 不用 pin_memory。程式為 ft_train.py（pilot 版加上多快取根目錄，以及逐 epoch 保存 holdout 分數）。
- 資料：v6 標籤（data/labels_disease18.csv，只取 split.csv 的 train／dev 列，存成 ft_labels_full.csv）。訓練列是 fold 1–4 的 train，扣掉依病人分組的 12% inner holdout（2,057 例，rng(5)），共 15,131 例；用 inner holdout 的 macro AUROC 選最佳 epoch。
- 只跑 fold 0。OOF 是 fold 0 的 train 列（4,296 例），dev 有 2,384 例。test_locked 不讀、不推論。
- 保存：每個 epoch 的 holdout 分數（log_fold0.jsonl，含逐類 AUROC）和 holdout logit（hold_logits_fold0_ep*.npy）、最佳權重（model_fold0.pt）、fold 0 的 OOF logit（oof_fold0.csv）、dev logit（dev_fold0.csv）。
- 評估（ft_eval_fold0.py，只在 CPU 上跑）：在 fold 0 列內，依病人分組做 5-fold 巢狀堆疊（LR，C=0.1，kind same），比較 S0（8 個官方基底）和 S0＋FT；用依病人 bootstrap 1000 次算配對 Δ。另外報 FT 單獨、年齡配對 AUROC，以及官方 stack 在相同列上的數字（只作參考）。dev 用 fold 0 全部列擬合的堆疊器，只報一次。
- **判準（只看 fold 0 OOF 列）**：S0＋FT − S0 macro ≥ +.005 且 95% CI > 0，**或**任一類 ≥ +.02 且 95% CI > 0，就算通過。逐類列出實質化、肺浸潤。
- 通過或未通過都不自動跑其他 fold，一律先回報協調者。
- 已驗證：用 E2 基底分數當作假的 FT，S0＋FT − S0 = .000；S0（fold 0 內擬合）.852，官方 stack .853。
