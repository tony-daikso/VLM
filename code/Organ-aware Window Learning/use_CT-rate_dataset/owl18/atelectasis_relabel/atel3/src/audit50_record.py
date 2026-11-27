"""records the manual review (read the v6 quotes + report sentences of work/audit50.csv, independent seed-1 sample drawn
after the atel3 rules were frozen) and computes the classification accuracy against the user-approved definition."""
import pandas as pd
a = pd.read_csv("work/audit50.csv")
a["audit_cls"] = a.atel3.astype(int); a["audit_note"] = a["audit_note"].astype(object).fillna("")
notes = {5: (1, "segmental 指的是 sequelae／解剖節段，實為線狀塌陷 → 應為不嚴重"),
         10: (1, "diffuse subsegmental；segmental 命中別處字串 → 應為不嚴重"),
         26: (2, "線狀但寫右肺體積縮小（volume decreased / volume loss，無程度修飾）→ 依『明顯體積縮小』應為嚴重"),
         32: (2, "積液旁 adjacent 塌陷，但積液字眼距離超過 100 字元未命中 → 應為嚴重")}
border = {4: "minimal atelectasis 但位於積液旁：依定義屬被動性 → 嚴重（臨床上輕微）",
          19: "纖維性帶狀＋被動性 → 兩類都有取嚴重", 29: "more extensive（程度字眼不在嚴重定義內）→ 不嚴重",
          40: "mild atelectasis 泛稱 → 不嚴重"}
for i, (c, n) in notes.items():
    a.loc[i, "audit_cls"] = c; a.loc[i, "audit_note"] = "錯誤：" + n
for i, n in border.items():
    a.loc[i, "audit_note"] = "正確（邊界）：" + n
a["correct"] = (a.audit_cls == a.atel3).astype(int)
a.to_csv("work/audit50.csv", index=False)
s = a.groupby("atel3").correct.agg(["sum", "count"])
print(s, a.correct.mean())
pd.DataFrame({"組": ["規則判嚴重（排除積液規則推論）", "規則判不嚴重", "合計"],
              "抽查": [25, 25, 50], "正確": [int(s.loc[2, "sum"]), int(s.loc[1, "sum"]), int(a.correct.sum())],
              "正確率": [s.loc[2, "sum"] / 25, s.loc[1, "sum"] / 25, a.correct.mean()]}).to_csv("tables/audit50_accuracy.csv", index=False)
