"""Recompute C550 roadmap figures from the V0.20 evidence package with Python 3.10+."""
from pathlib import Path
from statistics import median
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = ROOT / "test/metax/results/v0.20"
REV = "2024a226ac2be2386b99e0120539d2c40d08fb77"
SHAPES = ((96,48,12), (128,64,16), (128,64,8), (512,256,1), (128,64,12), (96,48,16))

def read(name):
    with (D/(name+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        data = [row for row in csv.DictReader(stream) if row.get("backend") == "METAX"]
    assert data and all(row.get("revision", REV) == REV for row in data)
    return data

def percent(old,new):
    return (1 - new/old)*100

def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    data = {f:read(f) for f in ("fft-summary","fft-rounds","fft-cache","workloads")}
    report = dict(revision=REV, grids=[])
    assert [r["passed"] for r in read("checks") if r["variant"]=="V20"] == ["487","487"]
    for i, shape in enumerate(SHAPES):
        for bits in (32,64):
            def rows(name,**filters):
                return [r for r in data[name] if tuple(int(r[k]) for k in "xyz")==shape and
                        r["precision"]==("SINGLE" if bits==32 else "DOUBLE") and
                        all(r[k]==v for k,v in filters.items())]
            step, = rows("fft-summary",workload="step")
            field, = rows("fft-summary",workload="field")
            w, = rows("workloads")
            rounds = rows("fft-rounds")
            cache = rows("fft-cache")
            assert len(cache)==len(rounds)==6 and (cache[0]["source"],cache[0]["cache_status"])==("probe","saved")
            assert all(r["source"]=="disk" and r["cache_status"]=="hit" for r in cache[1:])
            assert all(r["second_source"]=="memory" for r in cache) and 0<=int(w["warm_wins"])<=5
            assert [r["first_variant"] for r in rounds]==["V19","V20"]*3
            def vals(row):
                a,b = (float(row[v+"_us"]) for v in ["v19","v20"])
                return [a,b,percent(a,b),int(row["rounds_faster"])]
            def job(n):
                old,new = [median(float(r[v+"_first_use_ms"])+n*float(r[v+"_step_us"])/1000
                            for r in rounds[1:]) for v in ("v19","v20")]
                expected = float(w["estimate_"+str(n)+"_speedup"] if n else w["warm_speedup"])
                assert abs(old/new-expected)<1e-10
                return [old,new,percent(old,new)]
            g = dict(id="ABCDEF"[i],shape="×".join(map(str,shape)),bits=bits,step=vals(step),
                     field=vals(field),warm=job(0)+[int(w["warm_wins"])],cold=float(w["cold_delta_ms"]),
                     jobs={str(k):job(k) for k in (1,10,50,256)},choice=cache[0]["selected"],
                     layout=cache[0]["fft8"],rounds=[percent(float(r["v19_step_us"]),
                     float(r["v20_step_us"])) for r in rounds],probe=float(cache[0]["probe_ms"]))
            report["grids"].append(g)
    return report

def tables(data):
    out = {}
    def diff(old,new):
        return f"{percent(float(old),float(new)):.2f}%"
    def time(r,name):
        return f'{float(r[name]):.1f}'
    def wins(r):
        return r["rounds_faster"]+"/6"
    def label(r):
        return {"step":"整步","field":"求场"}[r["workload"]]
    def bits(r):
        return {"SINGLE":"FP32","DOUBLE":"FP64"}[r["precision"]]
    def where(table,**kw):
        return [r for r in read(table) if all(r[k]==v for k,v in kw.items())]
    # Every numeric table in the manuscript is rederived for the reader.
    out[2,1]=[]
    for n in ("512","513"):
        for task in ("step","field"):
            a,=where("film-baseline",x=n,workload=task,base="V18",candidate="V19")
            b,=where("film-baseline",x=n,workload=task,base="V19",candidate="V20")
            c,=where("film-baseline",x=n,workload=task,base="V18",candidate="V20")
            assert a["base_us"]==c["base_us"] and a["candidate_us"]==b["base_us"] and b["candidate_us"]==c["candidate_us"]
            out[2,1].append([n+"×"+a["y"],label(a),time(a,"base_us"),time(b,"base_us"),time(b,"candidate_us"),
                              diff(b["base_us"],b["candidate_us"]),diff(c["base_us"],c["candidate_us"]),wins(b)])
    out[2,2]=[[label(r),time(r,"off_us"),time(r,"on_us"),diff(r["off_us"],r["on_us"]),wins(r)]
              for r in where("film-rk-summary")]
    out[3,1]=[[bits(r),label(r),time(r,"legacy_us"),time(r,"auto_us"),diff(r["legacy_us"],r["auto_us"]),wins(r)]
              for r in where("fft8-summary")]
    out[3,2]=[[bits(r),label(r),r["legacy_selected"],r["auto_selected"],r["auto_faster"]+"/6",
               r["matched_rounds"]+"/"+r["comparable_rounds"],diff(r["legacy_us"],r["auto_us"])]
              for r in where("cold-summary",grid="C")]
    out[3,3]=[]
    for r in where("layout-cost"):
        if r["workload"]!="step": continue
        def penalty(k):
            return f'{float(r[k+"_cost_percent"]):.2f}%' if int(r["rounds"]) else "无"
        out[3,3].append([bits(r),r["rounds"],r["ten_round_probes"]+"/6",penalty("chosen"),penalty("legacy"),penalty("compact")])
    out[4,1]=[]
    for i,g in enumerate(data["grids"]):
        r,=where("fft-recheck",precision="SINGLE" if g["bits"]==32 else "DOUBLE",
                 **dict(zip("xyz",g["shape"].split("×"))))
        def route(s,t):
            return s if t=="none" else ("融合旧版" if t=="legacy" else "融合紧凑")
        out[4,1].append([g["shape"],"FP"+str(g["bits"]),route(r["previous_selected"],r["previous_fft8"]),
                         route(r["selected"],r["fft8"]),"是" if int(r["corrected"]) else "否",
                         f'{float(r["probe_ms"]):.2f}'])
    out[5,1]=[[g["shape"],"FP"+str(g["bits"]),f'{g["step"][0]:.1f}',f'{g["step"][1]:.1f}',
               f'{g["step"][2]:.2f}%',str(g["step"][3])+"/6",f'{g["field"][2]:.2f}%',f'{g["warm"][2]:.2f}%']
              for g in data["grids"]]
    return out

if __name__ == "__main__":
    d=main()
    for t,rows in tables(d).items():
        print(t)
        for r in rows:
            print(" & ".join(r).replace("%",r"\%")+r"\\")
