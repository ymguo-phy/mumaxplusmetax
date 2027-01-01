"""Recompute C550 roadmap figures from the V0.21 evidence package with Python 3.10+."""
from pathlib import Path
from statistics import median
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = ROOT / "test/metax/results/v0.21"
REV = "c611debf278bf6af37172a92e3b1ac5c9122526c"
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
    data = {f:read(f) for f in ("fft-summary","fft-rounds","fft-cache","workloads","step-route")}
    report = dict(revision=REV, grids=[])
    assert [r["passed"] for r in read("checks") if r["variant"]=="V21"] == ["543","543"]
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
            route = rows("step-route")
            assert len(route)==6 and len({s["selected"] for s in route})==1
            assert len(cache)==len(rounds)==6 and (cache[0]["source"],cache[0]["cache_status"])==("probe","saved")
            assert all(r["source"]=="disk" and r["cache_status"]=="hit" for r in cache[1:])
            assert all(r["second_source"]=="memory" for r in cache) and 0<=int(w["warm_wins"])<=5
            assert [r["first_variant"] for r in rounds]==["V20","V21"]*3
            def vals(row):
                a,b = (float(row[v+"_us"]) for v in ["v20","v21"])
                return [a,b,percent(a,b),int(row["rounds_faster"])]
            def job(n):
                old,new = [median(float(r[v+"_first_use_ms"])+
                            (float(r[v+"_setup_ms"]) if n else 0)+n*float(r[v+"_step_us"])/1000
                            for r in rounds[1:]) for v in ("v20","v21")]
                expected = float(w["estimate_"+str(n)+"_speedup"] if n else w["warm_speedup"])
                assert abs(old/new-expected)<1e-10
                return [old,new,percent(old,new)]
            g = dict(id="ABCDEF"[i],shape="×".join(map(str,shape)),bits=bits,step=vals(step),
                     field=vals(field),warm=job(0)+[int(w["warm_wins"])],cold=float(w["cold_delta_ms"]),
                     jobs={str(k):job(k) for k in (1,10,50,256)},choice=cache[0]["selected"],
                     layout=cache[0]["fft8"],path=route[0]["selected"],tune=float(route[0]["tune_ms"]),
                     replay=float(w["warm_tune_ms"]),cold256=(1-1/float(w["cold_256_speedup"]))*100,
                     rounds=[percent(float(r["v20_step_us"]),
                     float(r["v21_step_us"])) for r in rounds],probe=float(cache[0]["probe_ms"]))
            report["grids"].append(g)
    # The matched supplemental experiment uses an empty cache for every
    # process. Keep its initial costs separate from the warm paired jobs.
    runs = read("eight-rounds")
    report["coldStarts"] = {}
    for version in ("V19","V20","V21"):
        side = "candidate" if version=="V21" else "base"
        records = [r for r in runs if r["workload"]=="step" and r["candidate"]=="V21"
                   and r["base"]==("V19" if version=="V19" else "V20")]
        assert [r["round"] for r in records]==list("123456")
        values = []
        for r in records:
            step=float(r[side+"_us"])/1000
            first=float(r[side+"_first_use_ms"])
            extra=max(0,float(r[side+"_warmup_ms"])-2*step)
            values.append([first,extra,step])
        report["coldStarts"][version] = values
    return report

def tables(data):
    out = {(2,1):[],(2,2):[],(3,1):[],(3,2):[],(4,1):[],(4,2):[],(5,1):[]}

    def pct(x):
        return "0.00%" if abs(x)<0.00005 else (f"{x:.3f}%" if abs(x)<0.005 else f"{x:.2f}%")

    def mode(value):
        suffix = {"auto":"紧凑","legacy":"旧","none":""}
        return value[0]+"批"+suffix[value[2:]] if value[:1].isdigit() else value

    def group(g, table, **filters):
        return [r for r in read(table) if r["precision"]==("SINGLE" if g["bits"]==32 else "DOUBLE")
                and "×".join(r[k] for k in "xyz")==g["shape"]
                and all(r[k]==v for k,v in filters.items())]

    for g in data["grids"]:
        fp = "FP"+str(g["bits"])
        shape = g["shape"]
        s, f = g["step"], g["field"]
        out[5,1].append([shape,fp,f"{s[0]:.1f}",f"{s[1]:.1f}",pct(s[2]),f"{s[3]}/6",
                         pct(f[2]),pct(g["jobs"]["256"][2])])
        if g["id"]=="C":
            for work, label in (("step","整步"),("field","求场")):
                x = g[work]
                a, = group(g,"fft-sensitivity",workload=work)
                out[2,1].append([fp,label,f"{x[0]:.1f}",f"{x[1]:.1f}",pct(x[2]),f"{x[3]}/6",
                                 pct((1-1/float(a["v20_first"]))*100),pct((1-1/float(a["v21_first"]))*100)])
            for row in group(g,"planes-summary",workload="step"):
                if row["mode"]=="default":
                    continue
                out[3,1].append([fp,mode(row["mode"]),f'{float(row["median_us"]):.1f}',
                                  pct(float(row["reduction_pct"])),row["wins"]+"/6",
                                  row["selected_rounds"]+"/6",row["fastest_rounds"]+"/6"])
            for n in (1,10,50,256):
                x=g["jobs"][str(n)]
                out[4,2].append([fp,str(n),f"{x[0]:.2f}",f"{x[1]:.2f}",pct(x[2])])
        if g["id"] in ("C","A","B"):
            for work, label in (("step","整步"),("field","求场")):
                r, = group(g,"planes-selection",workload=work)
                def cost(key):
                    return pct(float(r[key])) if r[key] else "无"
                out[2,2].append([shape.split("×")[-1],fp,label,
                                 r["matched_rounds"]+"/"+r["comparable_rounds"],
                                 cost("chosen_cost_pct"),cost("baseline_cost_pct"),pct(float(r["reduction_pct"]))])
            if g["id"]!="C":
                rows=group(g,"planes-summary",workload="step")
                times=[float(next(t["median_us"] for t in rows if t["mode"]==str(k)+"-none")) for k in (1,3,6)]
                out[3,2].append([shape,fp,*[f"{t:.1f}" for t in times],
                                 pct(percent(times[0],times[1])),pct(percent(times[0],times[2]))])
        if g["id"]!="D":
            out[4,1].append([shape,fp,mode(g["path"]),f'{g["tune"]:.2f}',f'{g["replay"]:.2f}',
                             pct(g["cold256"]),pct(g["jobs"]["256"][2])])
    out[2,3]=[]
    for row in read("eight-summary"):
        out[2,3].append(["整步" if row["workload"]=="step" else "求场",
                         row["base"],row["candidate"],f'{float(row["base_us"]):.1f}',
                         f'{float(row["candidate_us"]):.1f}',pct(float(row["reduction_pct"])),
                         row["wins"]+"/6",pct((1-1/float(row["drop_min"]))*100)])
    out[2,4]=[]
    runs=read("eight-rounds")
    for turn in range(1,7):
        one=[r for r in runs if r["round"]==str(turn) and r["candidate"]=="V21"]
        def get(v,k):
            r,=[r for r in one if r["base"]==v and r["workload"]==k]
            return r
        a,b,f=get("V19","step"),get("V20","step"),get("V20","field")
        assert a["candidate_us"]==b["candidate_us"] and b["order"]==f["order"]
        out[2,4].append([b["order"].replace("V",""),mode(f["candidate_choice"]),mode(b["candidate_choice"]),
                         f'{float(a["base_us"]):.1f}',f'{float(b["base_us"]):.1f}',
                         f'{float(b["candidate_us"]):.1f}',pct(float(b["reduction_pct"])),
                         f'{float(b["candidate_tune_ms"]):.1f}'])
    pilot = []
    for stem in ("pilot-summary","pilot-eight"):
        with (D/"pilot"/(stem+".csv")).open(encoding="utf8") as fd:
            pilot.extend(csv.DictReader(fd))
    out[2,5]=[]
    for scenario,base,title in (("paired","V20","主对照"),("cold","V20","空缓存"),("cold","V19","空缓存")):
        for work, task in (("step","整步"),("field","求场")):
            ref, = [r for r in pilot if (r["precision"],r["z"],r["workload"],r["base"],r["candidate"],r["experiment"])
                    == ("SINGLE","8",work,base,"V21",scenario)]
            assert ref["revision"]=="0efa3a4adddd6cf6e86d1dd589ec23695cae2cb7"
            if scenario=="paired":
                g, = [r for r in data["grids"] if r["id"]=="C" and r["bits"]==32]
                change, count = g[work][2:]
            else:
                row, = [r for r in read("eight-summary") if
                        r["base"]==base and r["candidate"]=="V21" and r["workload"]==work]
                change,count = float(row["reduction_pct"]),row["wins"]
            out[2,5].append([title,base,task,pct(-float(ref["time_change_pct"])),
                             ref["wins"]+"/6",pct(change),str(count)+"/6"])
    return out


if __name__ == "__main__":
    for key, rows in tables(main()).items():
        print(key)
        for r in rows:
            print(" & ".join(r).replace("%",r"\%")+r"\\")
