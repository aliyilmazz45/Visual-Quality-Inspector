"""Descriptive secondary evaluation of frozen decision rules only."""
from nine_calibration import ROOT, CACHE, json
from vote import decision
from collections import Counter

cfg = json.loads((ROOT/"configs/vqi_vote.json").read_text("utf8"))
def rows(name):
    doc = json.loads((ROOT/f"results/{name}.json").read_text("utf8"))
    return {r["path"]:r for r in doc["automatic"]["rows"]}

a,b = rows("efficientad-70k-01-efficientad"),rows("full-01-patchcore")
assert a.keys()==b.keys() and len(a)==1725
summary = Counter()
for key,r in a.items():
    assert r["predicted_category"]==b[key]["predicted_category"]
    x,y = cfg["limits"][r["predicted_category"]]
    score,status = decision(r["score"]/x,b[key]["score"]/y,cfg["rule"])
    label = "defect" if r["defect"] else "good"
    summary[label+" "+status]+=1
    summary[label+" binary positive"]+=int(score>1)
    summary[label+" pc positive"]+=int(b[key]["score"]/y>1)
print(summary)
(CACHE/"vote-retest.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
