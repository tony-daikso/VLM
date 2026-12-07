# RADAR+ merlin ckpt leakage audit (read-only)
- ckpt: slim file made by RADAR_ON_MERLIN/scripts/slim_checkpoint.py from official HF radar-generalist/RADAR checkpoint_radar_plus_finetuned_on_merlin.pth. keys: model(499 tensors, image-side only), source. No args/config/epoch/train_ids/labels in ckpt.
- Local repo has no training/finetune script, no log, no id list; README says "model not retrained, official checkpoint used".
- HF model card: "RADAR+ pretrained on RAD-CT and finetuned on Merlin-CT-Train" (split names only Train; supervision details not stated; base RADAR learns from clinical reports).
- Our lists: split_trval.csv = Merlin official split (DESIGN.md), train 15309 + val 5055 = 20364; no test ids in lists. Exact id list of RADAR finetune set not obtainable -> overlap ratio cannot be computed by id.
- Local extraction code (cases.py/pipeline) only reads images + TotalSegmentator masks; no labels used.
- Conclusion: possible leakage (train side only); val independence: no evidence of leakage.
