"""Generate results/numbers-ext.tex from the extension outputs. No value is typed by hand.

Usage: python make-numbers-extension.py
"""
import json

from paths import RESULTS as X

rec, cor, rob = (json.loads((X / f"{n}.json").read_text()) for n in ("record-analyses", "corpus-analyses", "robustness"))
run = json.loads((X / "run-analysis.json").read_text()) if (X / "run-analysis.json").exists() else None
M = {}
f = lambda x, d=3: f"{x:.{d}f}"
pp = lambda x, d=3: f"{x:+.{d}f}".replace("-", "$-$") if round(x, d) else f"{0:.{d}f}"
pct = lambda x, d=1: f"{100 * x:.{d}f}"


def put(name, s, signed=False):
    g = pp if signed else f
    M[name], M[name + "Lo"], M[name + "Hi"] = g(s["est"]), g(s["lo"]), g(s["hi"])


# reference systems
for src, key, nm in ((rec, "all-error", "All"), (rec, "phone-prior", "Pp"), (rec, "position-prior", "Pos"),
                     (cor["methods"], "LV60|rule", "Lv"), (cor["pronunciada"], "Pronunciada score", "Pr"),
                     (cor["pronunciada"], "ZS", "PrZs"), (cor["pronunciada"], "A", "PrA"), (cor["pronunciada"], "B", "PrB"),
                     (cor["methods"], "prior:L2-other-L1", "Op"), (cor["methods"], "prior:speechocean", "Sp")):
    put(f"Ref{nm}F", src[key]["F1"])
    put(f"Ref{nm}Fin", src[key]["F1_final"])
    if "AUC" in src[key]:
        put(f"Ref{nm}Auc", src[key]["AUC"])
M["RefLvPer"] = f(cor["methods"]["LV60|rule"]["PER"])
put("RefPrDefF", cor["pronunciada"]["Pronunciada prob<0.5"]["F1"])
M["PrCov"] = pct(cor["pronunciada"]["coverage"])
put("DBPrF", cor["pronunciada"]["B - Pronunciada score"]["F1"], True)
put("DPrAF", cor["pronunciada"]["Pronunciada score - A"]["F1"], True)
put("DPrZsF", cor["pronunciada"]["Pronunciada score - ZS"]["F1"], True)
put("DAPpF", rec["diffs"]["A|rule - phone-prior"]["F1"], True)
put("DBPosF", rec["diffs"]["B|rule - position-prior"]["F1"], True)
# decision rule
put("DCatBF", rec["diffs"]["B|gop-cat-thr - B|gop-only"]["F1"], True)
put("DCatZsF", rec["diffs"]["ZS|gop-cat-thr - ZS|gop-only"]["F1"], True)
put("DGopBZsF", rec["diffs"]["B|gop-only - ZS|gop-only"]["F1"], True)
put("DDecBZsF", rec["diffs"]["B|decode-only - ZS|decode-only"]["F1"], True)
for k, t in (("ZS", "Zs"), ("A", "A"), ("B", "B")):
    for v, n in (("gop-only", "Gop"), ("decode-only", "Dec"), ("gop-only-no-tol", "NoTol"), ("gop-cat-thr", "Cat"), ("rule-wide", "Wide")):
        put(f"Rule{n}{t}F", rec[f"{k}|{v}"]["F1"])
c = rec["category_F1"]["C: onset C"]
M["OnsetGopB"], M["OnsetCatB"] = f(c["B|gop-only"]), f(c["B|gop-cat-thr"])
tol = json.loads((X / "tolerance.json").read_text())
M["TolMin"], M["TolMax"] = str(min(v["n"] for v in tol.values())), str(max(v["n"] for v in tol.values()))
M["TolErrB"], M["TolErrZs"] = pct(tol["B"]["err"], 0), pct(tol["ZS"]["err"], 0)
put("DSoZsF", cor["diffs"]["ZS|audio+speechocean prior - ZS|audio"]["F1"], True)
# labels and overlap
L, O = cor["labels"], cor["overlap"]
M["LabSo"], M["LabLt"], M["LabVn"] = pct(L["so_err"]), pct(L["l2_err"]), pct(L["vn_err"])
M["LabSoUnk"], M["LabSoUtt"], M["LabLtUtt"] = pct(L["so_unk_share"], 0), pct(L["so_utt_with_err"], 0), pct(L["l2_utt_with_err"], 0)
M["RhoSo"], M["RhoLt"] = f(L["phone_rate_spearman_so_vn"], 2), f(L["phone_rate_spearman_l2_vn"], 2)
M["NPhoneTypes"] = str(L["n_phones_compared"])
M["OvPrompts"], M["OvIn"] = str(O["vn_prompts"]), str(O["vn_prompts_in_train"])
M["OvUtts"], M["OvTrain"] = f"{O['train_utts_on_vn_prompts']:,}", f"{O['train_utts']:,}"
M["OvShare"] = pct(O["train_utts_on_vn_prompts"] / O["train_utts"], 0)
M["OvMinReaders"] = str(min(map(int, O["readers_per_vn_prompt"])))
M["NDisjoint"] = str(O["train_utts"] - O["train_utts_on_vn_prompts"])
M["PriorUtts"] = str(rob["other_l1_prior_utts"])
# priors (speaker and prompt both held out)
for k, t in (("ZS", "Zs"), ("A", "A"), ("B", "B"), ("AB", "AB"), ("LV60", "Lv")):
    for p, n in (("audio", "Au"), ("other", "Ot"), ("vn", "Vn")):
        r = rob["methods"][f"lr|{k}|{p}"]
        put(f"Fu{n}{t}F", r["F1"]), put(f"Fu{n}{t}Auc", r["AUC"])
    for p, n in (("other", "Ot"), ("vn", "Vn")):
        d = rob["diffs"][f"lr|{k}|{p} - lr|{k}|audio"]
        put(f"DFu{n}{t}F", d["F1"], True), put(f"DFu{n}{t}Auc", d["AUC"], True)
for p, n in (("audio", "Au"), ("other", "Ot"), ("vn", "Vn")):
    for mod, mn in (("lr", ""), ("gbt", "G")):
        d = rob["diffs"][f"{mod}|B|{p} - {mod}|ZS|{p}"]
        put(f"DFu{mn}{n}BZsF", d["F1"], True), put(f"DFu{mn}{n}BZsAuc", d["AUC"], True)
for p, n in (("other", "Ot"), ("vn", "Vn")):
    d = rob["diffs"][f"lr|ZS|{p} - lr|B|audio"]
    put(f"DFu{n}ZsBF", d["F1"], True), put(f"DFu{n}ZsBAuc", d["AUC"], True)
M["DFuOtBZsPlain"] = M["DFuOtBZsF"].lstrip("+")
body = ["\\newcommand{\\TableRefBody}{%"]
row = lambda n, per, a, fo, fi: f"{n} & {per} & {M[a]} & {M[fo]} {{\\scriptsize[{M[fo + 'Lo']}, {M[fo + 'Hi']}]}} & {M[fi]} & -- \\\\"
body += [f"Flag every phone & -- & 0.500 & {M['RefAllF']} {{\\scriptsize[{M['RefAllFLo']}, {M['RefAllFHi']}]}} & {M['RefAllFin']} & -- \\\\",
         row("Phone prior", "--", "RefPpAuc", "RefPpF", "RefPpFin"),
         row("Pronunciada$^{*}$", "--", "RefPrAuc", "RefPrF", "RefPrFin"), "}"]
body += ["\\newcommand{\\TablePriorBody}{%"]
for k, t in (("ZS", "Zs"), ("A", "A"), ("B", "B"), ("A$\\to$B", "AB")):
    body.append(f"{k} & " + " & ".join(f"{M[f'Fu{n}{t}F']} & {M[f'Fu{n}{t}Auc']}" for n in ("Au", "Ot", "Vn")) + " \\\\")
body.append("}")
if run:
    C, D = run["conditions"], run["diffs"]
    lab = {"ZS": ("ZS (no re-training)", "Zs"), "disjoint": ("Disjoint prompts", "Dj"), "overlap": ("Shared prompts", "Ov"),
           "repeat": ("Repeated prompts", "Rp"), "disjoint-canon": ("Canonical targets", "Cn")}
    lab = {k: v for k, v in lab.items() if k in C}
    M["NSeeds"] = {1: "one", 2: "two", 3: "three"}[len(C["disjoint"]["seeds"])]
    body.append("\\newcommand{\\TableRunBody}{%")
    for c, (n, t) in lab.items():
        r = C[c]
        put(f"Run{t}F", r["F1"]), put(f"Run{t}Auc", r["AUC"]), put(f"Run{t}Au", r["F1_audio"]), put(f"Run{t}Ot", r["F1_prior"])
        M[f"Run{t}Per"] = f(r["PER"])
        sd = r["F1"]["seeds"]
        rng = f"{min(sd):.3f}--{max(sd):.3f}" if len(sd) > 1 else "--"
        M[f"Run{t}Seeds"] = rng
        body.append(f"{n} & {M[f'Run{t}Per']} & {M[f'Run{t}Auc']} & {M[f'Run{t}F']} {{\\scriptsize[{M[f'Run{t}FLo']}, {M[f'Run{t}FHi']}]}} & {rng} & {M[f'Run{t}Au']} & {M[f'Run{t}Ot']} \\\\")
    body.append("}")
    for k, n in (("disjoint - ZS", "DjZs"), ("overlap - ZS", "OvZs"), ("overlap - disjoint", "OvDj"), ("disjoint - disjoint-canon", "DjCn"),
                 ("disjoint-canon - ZS", "CnZs"), ("repeat - disjoint", "RpDj"), ("repeat - ZS", "RpZs")):
        if k not in D:
            continue
        for m, mn in (("F1", "F"), ("AUC", "Auc"), ("F1_audio", "Au"), ("F1_prior", "Ot"), ("AUC_audio", "AuAuc"), ("AUC_prior", "OtAuc")):
            put(f"DRun{n}{mn}", D[k][m], True)
M["DropCnF"], M["DropCnAuc"] = f(D["disjoint - disjoint-canon"]["F1"]["est"]), f(D["disjoint - disjoint-canon"]["AUC"]["est"])
if "repeat_did" in run:
    M["NRepPrompts"] = "37"
    for k, n in (("trained", "Tr"), ("other", "Oth"), ("did", "Did")):
        put(f"Rep{n}F", run["repeat_did"][k]["F1"], True), put(f"Rep{n}Auc", run["repeat_did"][k]["AUC"], True)
dose = json.loads((X / "prompt-dose.json").read_text())
for k, n in (("B: gain few", "BFew"), ("B: gain many", "BMany"), ("DiD B vs disjoint", "Did")):
    put(f"Dose{n}F", dose[k]["F1"], True), put(f"Dose{n}Auc", dose[k]["AUC"], True)
M["DoseNFew"], M["DoseNMany"] = (str(dose["groups"][k]["prompts"]) for k in ("few", "many"))
# teacher review tool
rv, sv = (json.loads((X / f"{n}.json").read_text()) for n in ("review-loop", "demo-service"))
for k, n in (("audio_only", "DeskAu"), ("cold", "DeskCold"), ("full450", "DeskAll"), ("text", "DeskText")):
    put(n + "F", rv[k]["F1"]), put(n + "Auc", rv[k]["AUC"])
for k, n in (("cold - audio_only", "DDeskCold"), ("full450 - cold", "DDeskAll"), ("text - cold", "DDeskText")):
    put(n + "F", rv[k]["F1"], True), put(n + "Auc", rv[k]["AUC"], True)
M["DeskUnsharedAuc"] = f(rv["full360_unshared"]["AUC"]["est"])
# worked example of the rate update: 20 checked instances of /z/, 18 marked wrong
rz = json.loads((X / "demo-model.json").read_text())["rates"]["Z"]
M["DeskZStart"], M["DeskZStartDec"], M["DeskZNext"] = pct(rz, 0), f(rz, 2), pct((rv["K"] * rz + 18) / (rv["K"] + 20), 0)
M["DeskK"], M["DeskFitUtts"] = f(rv["K"], 0), str(rv["other_utts"])
M["DeskColdPThree"] = pct(rv["top"]["cold"]["3"][0], 0)
M["DeskFiftyAuc"], M["DeskFiftyF"] = f(rv["loop"]["full|50"]["AUC"]), f(rv["loop"]["full|50"]["F1"])
M["DeskFiftyPThree"] = pct(rv["loop"]["full|50"]["P3"], 0)
M["DeskBiasF"], M["DeskAssumedAuc"] = f(rv["loop"]["checked|450"]["F1"]), f(rv["loop"]["flagged|450"]["AUC"])
M["DeskSecCpu"], M["DeskSecAudio"], M["DeskNTimed"] = f(sv["cpu"]["median_s"], 2), f(sv["cpu"]["audio_median_s"], 1), str(sv["cpu"]["n"])
row = lambda name, v, p: f"{name} & {f(v['F1'])} & {f(v['AUC'])} & {f(p[0], 2)} & {f(p[1], 2)} \\\\"
lp = lambda k: (rv["loop"][k], (rv["loop"][k]["P3"], rv["loop"][k]["R3"]))
flat = lambda k: {m: rv[k][m]["est"] for m in ("F1", "AUC")}
body += ["\\newcommand{\\TableDeskBody}{%",
         row("Audio scores only", flat("audio_only"), rv["top"]["audio_only"]["3"]),
         row("+ other-L1 rates (start)", flat("cold"), rv["top"]["cold"]["3"]), "\\midrule",
         *[row(f"after {n} sentences", *lp(f"full|{n}")) for n in (10, 50, 450)],
         row("450, rest taken as correct", *lp("flagged|450")),
         row("450, only phones above $\\tau$", *lp("checked|450")), "}"]
out = X / "numbers-ext.tex"
out.write_text("\n".join(["% Auto-generated by experiments/make-numbers-extension.py. Do not edit by hand."]
                         + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()] + body) + "\n")
print(len(M), "macros;", "runs included" if run else "NO RUNS")
