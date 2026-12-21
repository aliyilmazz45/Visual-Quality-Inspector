from nine_calibration import CACHE, KINDS, cats, select, json, np, defaultdict
from vote import fuse, decision

if __name__ == "__main__":
    cfg = json.loads((CACHE/"calibration.json").read_text("utf8"))
    values,parts,limits = defaultdict(list),[],{}
    for cat in cats:
        with np.load(CACHE/f"{cat}.npz") as d:
            parts.append(d["part"])
            limits[cat] = [cfg[k]["limits"][cat][cfg[k]["rule"]] for k in KINDS]
            if any(cfg[k]["rule"]=="top64" for k in KINDS):
                raise ValueError("Requires image scores")
            a,b = [d[k]/t for k,t in zip(KINDS,limits[cat])]
            for name in ("mean","geometric","maximum","minimum","ead75","pc75"):
                values[name].append(np.vectorize(lambda x,y: fuse(x,y,name))(a,b))
            values["ead"].append(a)
            values["pc"].append(b)
    report = select(values,parts,CACHE/"fusion.json")
    for name,metrics in report["hold"].items():
        print(name,metrics["fp"],metrics["tp"],round(metrics["balanced"],4))
    rule = report["selected"]
    if rule in ("ead","pc"):
        print("Single method wins. No ensemble enabled.")
    else:
        config = dict(rule=rule,limits=limits)
        (CACHE.parents[1]/"configs/vqi_vote.json").write_text(json.dumps(config,indent=2),encoding="utf8")
        for subset in ("dev","hold"):
            a,b = [np.concatenate(values[k])[np.concatenate(parts)==subset].flatten() for k in ("ead","pc")]
            print(subset,"review",sum(decision(x,y,rule)[1]=="İnceleme" for x,y in zip(a,b)),len(a))
