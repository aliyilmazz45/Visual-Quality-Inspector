"""Compare routed and original desktop output with the same normal images."""
import sys
from pathlib import Path
import json
from time import perf_counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_desktop import ResearchDesktop as Desktop, LocalModels, tk, torch, REFERENCE, HISTORY, rule_label
from mask_runtime import settings


def main():
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    models=LocalModels()
    policy=settings()[0]
    assert set(policy["routes"])==set(models.labels)
    root=tk.Tk()
    root.withdraw()
    app=Desktop(root,models)
    app.mode.set("compare")
    app.update_controls()
    times=[]
    try:
        for cat,key in policy["routes"].items():
            path=models.sample("compare",REFERENCE,cat)
            args=(path,"compare",REFERENCE,None,device,"",None)
            baseline=models.inspect(*args)
            assert baseline[2].region is None
            for enabled in (True,False,True):
                start=perf_counter()
                entry=models.inspect(*args,routed=enabled)
                elapsed=(perf_counter()-start)*1000
                if not enabled:
                    simple=elapsed
            times.append([simple,elapsed])
            assert entry[2].region is not None
            for original,result in zip(baseline[2],entry[2]):
                assert result[0]["category"]==models.labels[cat]
                assert result[0]["category_mask"]==rule_label(key)
                assert result[0].keys()==HISTORY.keys()
                for field in ("decision","ensemble_or","review","threshold"):
                    assert original[0][field]==result[0][field]
                assert abs(original[0]["anomaly_score"]-result[0]["anomaly_score"])<1e-5
            app.results=[(path,*entry)]
            app.result_picker.configure(values=[cat])
            app.result_picker.current(0)
            app.show_result()
            root.update()
            assert app.region_view.get()=="Kategori"
            old = models.inspect(*args,routed="first")
            assert old[2][0][0]["category_mask"]=="İlk · "+rule_label(policy["first_routes"][cat])
            assert old[2][0][0]["ensemble_or"]==entry[2][0][0]["ensemble_or"]
            print(cat,key,times[-1],flush=True)
    finally:
        app.close()
    print(device,np.median(times,axis=0))
    (ROOT/"results/mask-routes-01/times.json").write_text(json.dumps(times),"utf8")


if __name__=="__main__":
    main()
