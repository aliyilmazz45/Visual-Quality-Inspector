"""Offline desktop integration test for the fixed inspection profile."""
from pathlib import Path
import sys
import time
import tempfile
import csv
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_desktop import Desktop, LocalModels, REFERENCE, DEMO, tk, torch, ttk, HISTORY


def check_widgets(app,widget):
    for child in widget.winfo_children():
        assert not isinstance(child,(ttk.Radiobutton,ttk.Checkbutton))
        if isinstance(child,ttk.Combobox):
            assert child in (app.device_picker,app.result_picker)
        check_widgets(app,child)


def main():
    torch.set_num_threads(4)
    root=tk.Tk()
    root.withdraw()
    models=LocalModels()
    app=Desktop(root,models)
    try:
        assert app.ready and app.device.get()==app.devices[-1]
        assert not hasattr(app,"mode") and not hasattr(app,"category_picker")
        check_widgets(app,root)
        normal=models.sample("compare",REFERENCE,"screw")
        with patch("run_desktop.filedialog.askopenfilenames",return_value=[str(DEMO),str(normal)]):
            app.choose_button.invoke()
        errors=[]
        root.report_callback_exception=lambda *args: errors.append(args)
        with patch("run_desktop.messagebox.showwarning",side_effect=AssertionError):
            for device in app.devices:
                app.device_picker.set(device)
                app.inspect_button.invoke()
                assert app.busy and app.device_picker.instate(["disabled"])
                deadline=time.monotonic()+130
                while app.busy and time.monotonic()<deadline and not errors:
                    root.update()
                    time.sleep(.02)
                assert not errors, errors
                assert not app.busy and len(app.results)==2
                for i,(_,_,_,rows,_) in enumerate(app.results):
                    app.result_picker.current(i)
                    app.show_result()
                    root.update()
                    assert len(app.photos)>=5
                    check_widgets(app,root)
                    assert rows.region is not None and len(rows)==2
                    assert [r[0]["model"] for r in rows]==["EfficientAD","PatchCore"]
                    assert all(r[0].keys()==HISTORY.keys() and r[0]["category_mask"].startswith("İlk · ")
                               and r[0]["lighting_mode"]=="Kapalı" and r[0]["exposure_gain"]==1.0
                               and r[0]["classifier_run_id"]=="full-01"
                               for r in rows)
                    if i==0:
                        assert rows[0][0]["ensemble_or"]=="Kusurlu"
                print("PASS",device,[r[3][0][0]["category_mask"] for r in app.results],flush=True)
        assert len(app.history)==len(app.tree.get_children())==2*len(app.devices)
        assert not {"mask_policy","known_decision","decision","scope","exposure_gain","quality"} & set(app.tree["columns"])
        assert len(app.csv_columns)==len(set(app.csv_columns))
        assert app.confidence_text(.9867)=="%98,67"
        assert app.confidence_text(.99999)==">%99,99"
        assert app.confidence_text(None)=="Ölçülmedi"
        assert app.summary["İnceleme"].cget("text").endswith(str(len(app.history)))
        assert app.summary["Gözden geçir"].cget("text").endswith(str(sum(r["review"]=="Evet" for r in app.history)))
        for item,row in zip(app.tree.get_children(),app.history):
            key="category_score_uncalibrated"
            assert app.tree.set(item,key)==app.confidence_text(row[key])
            for prefix in ("ead","pc"):
                for field in ("anomaly_score","threshold"):
                    key=prefix+"_"+field
                    assert app.tree.set(item,key)==app.format_value(row[key])
                assert (row[prefix+"_anomaly_score"]>row[prefix+"_threshold"])==(row[prefix+"_decision"]=="Kusurlu")
        for row in app.history:
            assert all(row[k] not in (None,"") for k in app.columns)
            assert row["review"]==("Evet" if row["ead_decision"]!=row["pc_decision"] else "Hayır")
            assert row["ensemble_or"]==("Kusurlu" if "Kusurlu" in
                                        (row["ead_decision"],row["pc_decision"]) else "Normal")
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"test.csv"
            with patch("run_desktop.filedialog.asksaveasfilename",return_value=str(dest)):
                app.save_csv()
            with dest.open(encoding="utf-8-sig") as f:
                exported=list(csv.DictReader(f))
            assert len(exported)==len(app.history)
            assert all(float(r["category_score_uncalibrated"])==h["category_score_uncalibrated"]
                       for r,h in zip(exported,app.history))
            assert len({r["inspection_id"] for r in exported})==len(exported)
            assert all(r["ead_anomaly_score"] and r["pc_anomaly_score"] for r in exported)
            assert not {"mask_policy","known_decision","quality"} & exported[0].keys()
            assert all(r["ensemble_or"] and r["category_mask"] for r in exported)
        mode,run,category,device,lighting,routed=app.inspection_options()
        for cat,name in models.labels.items():
            sample=models.sample(mode,run,cat)
            rows=models.inspect(sample,mode,run,category,device,None,lighting,routed)[2]
            assert rows.region is not None and rows[0][0]["category"]==name
            assert app.history_rows(rows)[0]["category_mask"] in app.mask_help
            assert all(r[3] is not None for r in rows)
        print("PASS CSV and all categories",len(models.labels),device)
    finally:
        app.close()


if __name__=="__main__":
    main()
