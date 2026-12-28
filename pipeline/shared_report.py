import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from pipeline.data import DEVELOPMENT, EXTERNAL
from pipeline.features import DEEP_MODELS
from pipeline.models import CONDITIONS, K, jaccard
from pipeline.paper_tables import save_paper_tables
from pipeline.report import METRICS, markdown, paired_score_auc

REPS = ("texture_frequency", *DEEP_MODELS)
REP_NAMES = dict(zip(REPS, ("Klasik", "ResNet-18", "DeiT-Tiny")))
CONDITION_NAMES = dict(zip(CONDITIONS, ("Tümü", "mRMR-FCQ", "Bootstrap mRMR")))
COLORS = ("#2B5079", "#AE632F", "#22827E")
DATASETS = (DEVELOPMENT, *EXTERNAL)
ALL_METRICS = [*METRICS, "accuracy", "precision"]


def nogueira(sets, universe):
    """Rastlantıya göre düzeltilmiş kararlılık, yansız sütun varyanslarıyla hesaplanır."""
    if len(sets) < 2 or not 0 < len(sets[0]) < len(universe):
        raise ValueError("Kararlılık hesabı için en az iki geçerli öznitelik alt kümesi bulunamadı.")
    chosen = np.array([[feature in s for feature in universe] for s in sets], dtype=float)
    p = chosen.mean()
    return float(1 - chosen.var(axis=0, ddof=1).mean() / (p * (1-p)))


def validate_records(scores, pred, manifest):
    expected = {DEVELOPMENT: manifest.loc[manifest.dataset.eq(DEVELOPMENT), "patient_id"].nunique(),
                "BrEaST": manifest.loc[manifest.dataset.eq("BrEaST"), "patient_id"].nunique(),
                "BUSI": int(manifest.dataset.eq("BUSI").sum())}
    if len(scores) != len(REPS)*len(CONDITIONS)*7 or set(scores.model) != {"SVM"}:
        raise ValueError("Ortak SVM deneyinde eksik veya geçersiz koşul kaydı bulundu.")
    if pred.duplicated(["dataset", "representation", "selection", "unit"]).any():
        raise ValueError("Yinelenen değerlendirme birimi bulundu.")
    for dataset, n in expected.items():
        ref = None
        group = pred.loc[pred.dataset.eq(dataset)]
        for rep in REPS:
            for choice in CONDITIONS:
                units = group.loc[(group.representation == rep) & (group.selection == choice),
                                  ["unit", "target", "fold"]].sort_values("unit").reset_index(drop=True)
                if len(units) != n:
                    raise ValueError("Koşullar arasında değerlendirme birimi sayısı eşleştirilemedi.")
                if ref is None:
                    ref = units
                else:
                    pd.testing.assert_frame_equal(units, ref)
    if not (scores.groupby(["representation", "fold"])["C"].nunique() == 1).all():
        raise ValueError("Aynı temsil ve katta seçim koşullarının C değeri eşleştirilemedi.")


def calculate_stability(selected):
    rows, overlap = [], []
    for rep in REPS:
        part = selected.loc[selected.representation == rep]
        universe = sorted(set(part.loc[part.selection == "all", "feature"]))
        for choice in CONDITIONS[1:]:
            s = part.loc[(part.selection == choice) & (part.fold > 0)]
            subsets = [set(v.feature) for _, v in s.groupby("fold")]
            if len(subsets) != 5 or any(len(items) != K for items in subsets):
                raise ValueError("Beş kata ait 20 öznitelikli alt kümeler doğrulanamadı.")
            rows.append(dict(representation=rep, selection=choice, initial_p=len(universe),
                             k=K, reduction_percent=100*(1-K/len(universe)),
                             jaccard=jaccard(subsets), nogueira=nogueira(subsets, universe)))
        for fold in range(6):
            cur = part.loc[part.fold == fold]
            one = set(cur.loc[cur.selection == "mrmr", "feature"])
            stable = set(cur.loc[cur.selection == "stable_mrmr", "feature"])
            overlap.append(dict(representation=rep, fold=fold, shared_features=len(one & stable),
                                jaccard=len(one & stable)/len(one | stable)))
    return pd.DataFrame(rows), pd.DataFrame(overlap)


def differences(pred):
    rng = np.random.default_rng(20261212)
    rows, cross = [], []
    for ds in EXTERNAL:
        cohort = pred.loc[pred.dataset == ds]
        for rep in REPS:
            frame = cohort.loc[cohort.representation == rep]
            for a, b in (("mrmr", "all"), ("stable_mrmr", "all"), ("stable_mrmr", "mrmr")):
                stat = paired_score_auc(frame.loc[frame.selection == a],
                                        frame.loc[frame.selection == b], rng)
                rows.append(dict(dataset=ds, representation=rep, variant=a, baseline=b, **stat))
        for choice in CONDITIONS:
            frame = cohort.loc[cohort.selection == choice]
            for base, variant in itertools.combinations(REPS, 2):
                stat = paired_score_auc(frame.loc[frame.representation == variant],
                                        frame.loc[frame.representation == base], rng)
                cross.append(dict(dataset=ds, selection=choice, variant=variant, baseline=base, **stat))
    return pd.DataFrame(rows), pd.DataFrame(cross)


def save_fig(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=220, facecolor="white")


def roc_coordinates(frame, dataset):
    if dataset != DEVELOPMENT:
        fpr, tpr, _ = roc_curve(frame.target, frame.score)
        return fpr, tpr

    # Beş dış katın ROC eğrileri ortak bir ızgarada eşit ağırlıkla ortalanır.
    grid = np.linspace(0, 1, 1001)
    fold_curves = []
    for _, fold in frame.groupby("fold"):
        fpr, tpr, _ = roc_curve(fold.target, fold.score)
        fold_curves.append(np.interp(grid, fpr, tpr))
    mean_tpr = np.mean(fold_curves, axis=0)
    mean_tpr[[0, -1]] = (0, 1)
    return grid, mean_tpr


def roc_figure(plt, scores, pred, dataset):
    fig, axes = plt.subplots(1, 3, figsize=(14.1, 4.6), sharex=True, sharey=True, layout="constrained")
    for rep, ax in zip(REPS, axes):
        for choice, color in zip(CONDITIONS, COLORS):
            frame = pred.loc[(pred.representation == rep) & (pred.selection == choice)]
            fpr, tpr = roc_coordinates(frame, dataset)
            row = scores.loc[(rep, choice)]
            auc_label = f"{row.roc_auc:.3f}"
            if dataset == DEVELOPMENT:
                auc_label += f" ± {row.roc_auc_sd:.3f}"
            ax.plot(fpr, tpr, color=color, lw=1.9, label=f"{CONDITION_NAMES[choice]}: {auc_label}")
        ax.plot([0, 1], [0, 1], "--", color="#9A9A9A", lw=1)
        ax.set(xlim=(0, 1), ylim=(0, 1.025), title=REP_NAMES[rep], xlabel="1 - Özgüllük")
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        ax.grid(alpha=.16)
    axes[0].set_ylabel("Duyarlılık")
    n = f"{int(scores.n.iloc[0]):,}".replace(",", ".")
    titles = {
        DEVELOPMENT: f"BUS-BRA iç değerlendirmesinde ortalama ROC eğrileri ({n} hasta)\n"
                     "Beş dış katın AUC ortalaması ± standart sapması",
        "BrEaST": f"BrEaST ana dış testinde ROC eğrileri ({n} vaka)",
        "BUSI": f"BUSI destekleyici dış testinde ROC eğrileri ({n} görüntü)",
    }
    fig.suptitle(titles[dataset], fontsize=14)
    return fig


def confusion_figure(plt, scores, dataset):
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 9.2), layout="constrained")
    for i, rep in enumerate(REPS):
        for j, choice in enumerate(CONDITIONS):
            ax = axes[i, j]
            row = scores.loc[(rep, choice)]
            matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
            rates = matrix / matrix.sum(axis=1, keepdims=True)
            ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
            for q, r in np.ndindex(2, 2):
                ax.text(r, q, f"{matrix[q, r]}\n({rates[q, r] * 100:.0f}%)",
                        ha="center", va="center", fontsize=11,
                        color="white" if rates[q, r] > 0.55 else "#202B36")
            ax.set_xticks([0, 1], ["Benign", "Malign"])
            ax.set_yticks([0, 1], ["Benign", "Malign"])
            if i == 0:
                ax.set_title(CONDITION_NAMES[choice])
            if j == 0:
                ax.set_ylabel(f"{REP_NAMES[rep]}\nGerçek")
            if i == 2:
                ax.set_xlabel("Tahmin")
    titles = {
        DEVELOPMENT: "BUS-BRA karışıklık matrisleri\nBeş dış katın hasta düzeyindeki tahminleri birleştirildi",
        "BrEaST": "BrEaST karışıklık matrisleri · BUS-BRA'dan sabitlenen karar eşikleri",
        "BUSI": "BUSI karışıklık matrisleri\nGörüntü düzeyi, BUS-BRA’da sabitlenen eşikler",
    }
    fig.suptitle(titles[dataset], fontsize=13)
    return fig


def figures(summary, pred, stability, delta, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True, layout="constrained")
    for ds, ax in zip(DATASETS, axes):
        x = np.arange(3)
        for j, (choice, color) in enumerate(zip(CONDITIONS, COLORS)):
            values = [summary.loc[(summary.dataset == ds) & (summary.representation == rep)
                                  & (summary.selection == choice), "roc_auc"].iloc[0] for rep in REPS]
            bars = ax.bar(x+(j-1)*.24, values, width=.22, color=color, label=CONDITION_NAMES[choice])
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=9, rotation=90)
        ax.set_xticks(x, [REP_NAMES[r] for r in REPS])
        ax.set_ylim(0, 1.13)
        ax.set_title(ds + (" (ana dış test)" if ds == "BrEaST" else " (5 kat ort.)" if ds == DEVELOPMENT else " (dış test)"))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("ROC-AUC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=10, frameon=False)
    fig.suptitle("Ortak doğrusal SVM ile öznitelik seçim koşullarının karşılaştırılması", fontsize=14)
    save_fig(fig, folder, "01_auc_karsilastirma"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, col, title in zip(axes, ("jaccard", "nogueira"), ("Jaccard", "Nogueira (rastlantı düzeltmeli)")):
        x = np.arange(3)
        for j, choice in enumerate(CONDITIONS[1:]):
            vals = [stability.loc[(stability.representation == r) & (stability.selection == choice), col].iloc[0] for r in REPS]
            bars= ax.bar(x+(j-.5)*.33, vals, width=.30, color=COLORS[j+1], label=CONDITION_NAMES[choice])
            ax.bar_label(bars, padding=3, fmt="%.3f", fontsize=10)
        ax.set_xticks(x, [REP_NAMES[r] for r in REPS])
        ax.set_ylim(min(0, float(stability[col].min())-.12),1.10)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Beş eğitim katı arasında kararlılık")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=10)
    fig.suptitle("Eşit 20 öznitelikte seçilen alt kümelerin kararlılığı",fontsize=14)
    save_fig(fig,folder,"02_secim_kararliligi"); plt.close(fig)

    names = (
        ("BrEaST", "03_breast_roc", "04_breast_konfuzyon"),
        (DEVELOPMENT, "09_busbra_roc", "10_busbra_konfuzyon"),
        ("BUSI", "11_busi_roc", "12_busi_konfuzyon"),
    )
    for dataset, roc_name, confusion_name in names:
        scores = summary.loc[summary.dataset == dataset].set_index(["representation", "selection"])
        roc = roc_figure(plt, scores, pred.loc[pred.dataset == dataset], dataset)
        save_fig(roc, folder, roc_name)
        plt.close(roc)
        confusion = confusion_figure(plt, scores, dataset)
        save_fig(confusion, folder, confusion_name)
        plt.close(confusion)

    fig, axes = plt.subplots(1, 3, figsize=(14.2,4.8), sharex=True, layout="constrained")
    contrasts=(("mrmr","all"),("stable_mrmr","all"),("stable_mrmr","mrmr"))
    labels=["mRMR − Tümü","Bootstrap − Tümü","Bootstrap − mRMR"]
    ext_delta=delta.loc[delta.dataset=="BrEaST"]
    xl=min(-.025,float(ext_delta.ci_low.min())-.025)
    xh=max(.025,float(ext_delta.ci_high.max())+.025)
    for rep, ax in zip(REPS, axes):
        for i,(variant,base) in enumerate(contrasts):
            row=delta.loc[(delta.dataset=="BrEaST")&(delta.representation==rep)&
                          (delta.variant==variant)&(delta.baseline==base)].iloc[0]
            v,l,h=row.auc_difference,row.ci_low,row.ci_high
            ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt="o",color=COLORS[1 if i==0 else 2],
                        capsize=4,markersize=6,lw=1.7)
            ax.annotate(f"{v:+.3f}",(v,i),xytext=(0,10),textcoords="offset points",
                        ha="center",fontsize=10)
        ax.axvline(0,ls="--",color="#777777",lw=1.1)
        ax.set_yticks(range(3),labels)
        ax.set_xlim(xl,xh);ax.set_ylim(2.55,-.65)
        ax.set_title(REP_NAMES[rep]);ax.set_xlabel("ROC-AUC farkı")
        ax.grid(axis="x",alpha=.20)
    fig.suptitle("BrEaST: eşleştirilmiş AUC farkı ve %95 güven aralığı",fontsize=14)
    save_fig(fig,folder,"07_breast_auc_farki");plt.close(fig)

    table=[]
    for rep in REPS:
        for choice in CONDITIONS:
            row=summary.loc[(summary.dataset=="BrEaST")&(summary.representation==rep)&
                            (summary.selection==choice)].iloc[0]
            table.append([REP_NAMES[rep],CONDITION_NAMES[choice],
                          *[f"{row[m]*100:.1f}%" for m in
                            ("accuracy","balanced_accuracy","sensitivity","specificity","f1")]])
    fig,ax=plt.subplots(figsize=(13.0,5.4),layout="constrained");ax.axis("off")
    tb=ax.table(cellText=table,colLabels=["Temsil","Seçim","Doğruluk","Dengeli\ndoğruluk",
             "Duyarlılık","Özgüllük","F1"],colWidths=[.16,.21,.12,.13,.13,.13,.12],
             cellLoc="center",bbox=[0,.06,1,.88])
    tb.auto_set_font_size(False);tb.set_fontsize(11)
    for (r,c),cell in tb.get_celld().items():
        cell.set_edgecolor("#D8E1E9")
        if r==0:cell.set_facecolor("#263F61");cell.set_text_props(color="white",weight="bold")
        else:cell.set_facecolor("#E9F0F4" if (r-1)//3%2==0 else "white")
    ax.text(0,.01,"252 vaka; eşikler yalnızca BUS-BRA iç doğrulama tahminlerinden belirlenmiştir.",
            fontsize=10)
    ax.set_title("BrEaST: sabit karar eşiğinde performans",fontsize=15)
    save_fig(fig,folder,"08_breast_metrik_tablosu");plt.close(fig)



def shared_report(data_dir,out):
    scores=pd.read_csv(out/"metrics_by_fold.csv")
    pred=pd.read_csv(out/"predictions.csv")
    selected=pd.read_csv(out/"selected_features.csv")
    freq=pd.read_csv(out/"bootstrap_selection_frequency.csv")
    manifest=pd.read_csv(data_dir/"manifest.csv",keep_default_na=False)
    config=json.loads((out/"experiment_config.json").read_text(encoding="utf-8"))
    if not config["shared_svm"] or config["selector"]!="mRMR-FCQ":
        raise ValueError("Kaydedilmiş deney, ortak SVM ve mRMR-FCQ protokolüyle eşleştirilemedi.")
    validate_records(scores,pred,manifest)
    scores["accuracy"]=(scores.tn+scores.tp)/scores.n
    scores["precision"]=scores.tp/(scores.tp+scores.fp).replace(0,np.nan)
    keys=["dataset","representation","selection"]
    summary=scores.groupby(keys,sort=False).agg(
        **{m:(m,"mean") for m in ALL_METRICS},roc_auc_sd=("roc_auc","std"),
        **{k:(k,"sum") for k in ("n","images","tn","fp","fn","tp")},k=("k","first")
    ).reset_index()
    summary.to_csv(out/"metrics_summary.csv",index=False,encoding="utf-8-sig")
    stability,overlap=calculate_stability(selected)
    stability.to_csv(out/"selection_stability.csv",index=False,encoding="utf-8-sig")
    overlap.to_csv(out/"selection_overlap.csv",index=False,encoding="utf-8-sig")
    delta,cross=differences(pred)
    delta.to_csv(out/"external_selection_auc_differences.csv",index=False,encoding="utf-8-sig")
    cross.to_csv(out/"external_representation_auc_differences.csv",index=False,encoding="utf-8-sig")
    auc=summary.pivot(index=["representation","selection","k"],columns="dataset",values="roc_auc").reset_index()
    auc=auc.set_index(["representation","selection"]).loc[list(itertools.product(REPS, CONDITIONS))].reset_index()
    auc=auc[["representation","selection","k",*DATASETS]]
    auc["representation"]=auc.representation.map(REP_NAMES);auc["selection"]=auc.selection.map(CONDITION_NAMES)
    auc.columns=["Temsil","Seçim","Öznitelik sayısı",*DATASETS]
    auc.to_csv(out/"sunum_auc_tablosu.csv",index=False,encoding="utf-8-sig")
    stab=stability.copy()
    stab["representation"]=stab.representation.map(REP_NAMES)
    stab["selection"]=stab.selection.map(CONDITION_NAMES)
    final=selected.loc[(selected.fold==0)&(selected.selection!="all")].merge(
        freq.loc[freq.fold==0,["representation","feature","bootstrap_frequency"]],
        on=["representation","feature"],how="left",validate="many_to_one")
    final.to_csv(out/"final_selected_features.csv",index=False,encoding="utf-8-sig")
    bullets=[]
    for rep in REPS:
        temp=summary.loc[(summary.dataset=="BrEaST")&(summary.representation==rep)].set_index("selection")
        st=stability.loc[stability.representation==rep].set_index("selection")
        comp=delta.loc[(delta.dataset=="BrEaST")&(delta.representation==rep)&
                       (delta.variant=="stable_mrmr")&(delta.baseline=="mrmr")].iloc[0]
        interval_note = "Aralıkta sıfır yer aldı." if comp.ci_low <= 0 <= comp.ci_high else "Aralıkta sıfır yer almadı."
        bullets.append(
            f"- **{REP_NAMES[rep]}**: BrEaST AUC (tümü / tek mRMR / bootstrap) "
            f"{temp.loc['all','roc_auc']:.3f} / {temp.loc['mrmr','roc_auc']:.3f} / "
            f"{temp.loc['stable_mrmr','roc_auc']:.3f}; "
            f"Jaccard {st.loc['mrmr','jaccard']:.3f} → {st.loc['stable_mrmr','jaccard']:.3f}; "
            f"Nogueira {st.loc['mrmr','nogueira']:.3f} → {st.loc['stable_mrmr','nogueira']:.3f}. "
            f"Bootstrap eksi tek mRMR AUC farkı {comp.auc_difference:+.3f}, "
            f"%95 GA [{comp.ci_low:+.3f}, {comp.ci_high:+.3f}]. {interval_note}"
        )
    findings="\n".join(bullets)

    text=f"""# Ortak SVM ile klasik ve derin öznitelik karşılaştırması

Deney, ilk dış test sonuçları görüldükten sonra planlandı. Klasik (59),
ResNet-18 (512) ve DeiT-Tiny (192) öznitelikleri doğrusal SVM ile değerlendirildi.
Her temsil için tüm öznitelikler, tek mRMR-FCQ ile seçilen 20 öznitelik ve
50 hasta bootstrap tekrarındaki sıklığa göre seçilen 20 öznitelik karşılaştırıldı.
Her temsilin C değeri seçimsiz koşulda üç iç katta belirlendi ve ilgili temsilin
tüm koşullarında kullanıldı. Ölçekleme, seçim, ağırlıklandırma ve karar eşiği
ilgili BUS-BRA eğitim bölümüyle sınırlandırıldı.

## AUC sonuçları

{markdown(auc)}

BUS-BRA: beş hasta bazlı dış kat ortalaması (1.064 hasta).
BrEaST: 252 vaka, ana dış test. BUSI: 451 görüntü, destekleyici dış test.
Bu testlerde eğitilmiş modeller sabit tutuldu.

## Seçim kararlılığı

{markdown(stab)}

Beş eğitim katından seçilen kümeler için Jaccard ve rastlantıya göre düzeltilmiş
Nogueira değerleri hesaplandı. Eğitim örneklemlerinin örtüşmesi nedeniyle
değerler betimsel olarak raporlandı. Her havuzda 20 öznitelik seçildi.

## BrEaST: seçim etkilerinin eşleştirilmiş güven aralıkları

{markdown(delta.loc[delta.dataset=="BrEaST",["representation","variant","baseline","auc_difference","ci_low","ci_high"]])}

Farklar karşılaştırılan koşuldan referans koşulunun AUC’si çıkarılarak hesaplandı.
Sabit modellerin skorlarına sınıf katmanlı 2.000 eşleştirilmiş bootstrap tekrarı
uygulandı. Karşılaştırmalar keşifsel olarak yorumlandı. Çoklu test düzeltmesi
yapılmadı. BUSI’de görüntü, BrEaST’te vaka düzeyi esas alındı.

## Bu çalıştırmanın temel bulguları

{findings}

Seçim kararlılığı ve dış test AUC’si ayrı sonuçlar olarak yorumlandı.

## Kaynaklar ve sınırlar

- [Ding ve Peng: mRMR-FCQ](https://ranger.uta.edu/~chqding/papers/mRMR_JBCB.pdf)
- [Nogueira vd.: seçim kararlılığı](https://www.jmlr.org/papers/v18/17-514.html)
- Öznitelik temsilleri ortak sınıflandırma protokolüyle karşılaştırıldı.
  Lezyon bölgesi uzman maskesiyle belirlendi. BUSI için görüntü düzeyinde değerlendirme yapıldı.
"""
    (out/"SONUCLAR_ORTAK_SVM.md").write_text(text,encoding="utf-8")
    figures(summary,pred,stability,delta,out)
    save_paper_tables(out / "tables", manifest, summary, stability, delta, REP_NAMES, CONDITION_NAMES)
    print(auc.to_string(index=False),flush=True)
    print(stab.to_string(index=False),flush=True)
    print(f"Grafikler ve tablolar kaydedildi: {out}", flush=True)
