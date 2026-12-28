from itertools import product

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

from pipeline.data import DEVELOPMENT, EXTERNAL


def decimal(value, places=3, signed=False):
    return f"{value:{'+' if signed else ''}.{places}f}".replace(".", ",").replace("-", "−")


def add_table(document, caption, columns, rows, widths, text_columns, note):
    document.add_paragraph(caption, "Heading 2")
    table = document.add_table(rows=1, cols=len(columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)

    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement(f"w:{edge}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:color"), "D9D9D9")
        borders.append(border)
    table._tbl.tblPr.append(borders)

    for i, values in enumerate([columns, *rows]):
        row = table.rows[0] if i == 0 else table.add_row()
        properties = row._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if i == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for j, (cell, value, width) in enumerate(zip(row.cells, values, widths, strict=True)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "E9EFF4")
                cell._tc.get_or_add_tcPr().append(shading)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.line_spacing = 1.04
            paragraph.paragraph_format.keep_with_next = True
            if j >= text_columns:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = paragraph.add_run(str(value))
            run.font.size = Pt(10)
            run.bold = i == 0

    document.add_paragraph(note, "Caption")


def save_paper_tables(out, manifest, summary, stability, effects, rep_names, selection_names):
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = Inches(1)
    section.top_margin = section.bottom_margin = Inches(1)
    for name, size in (("Normal", 12), ("Title", 18), ("Heading 2", 12), ("Caption", 10)):
        style = document.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        fonts = style.element.get_or_add_rPr().rFonts
        for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{attr}"), None)
    title = document.styles["Title"]
    for border in title.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    document.styles["Heading 2"].font.bold = True
    document.styles["Heading 2"].paragraph_format.space_before = Pt(12)
    document.styles["Heading 2"].paragraph_format.space_after = Pt(5)
    caption_style = document.styles["Caption"]
    caption_style.font.bold = False
    caption_style.font.italic = False
    caption_style.paragraph_format.space_before = Pt(5)
    caption_style.paragraph_format.space_after = Pt(7)
    caption_style.paragraph_format.keep_with_next = False
    document.core_properties.title = "Meme ultrasonu bildiri tabloları"
    document.add_paragraph("Meme ultrasonu bildiri tabloları", "Title")

    datasets = (DEVELOPMENT, *EXTERNAL)
    units = {DEVELOPMENT: "Hasta", "BrEaST": "Vaka", "BUSI": "Görüntü"}
    roles = {DEVELOPMENT: "Geliştirme ve iç test", "BrEaST": "Ana dış test", "BUSI": "Destekleyici dış test"}
    data_rows = []
    for dataset in datasets:
        images = manifest.loc[manifest.dataset == dataset]
        evaluated = images if dataset == "BUSI" else images.drop_duplicates("patient_id")
        counts = evaluated.label.value_counts()
        data_rows.append((dataset, roles[dataset], units[dataset], len(images), len(evaluated), counts[0], counts[1]))
    add_table(
        document, "Tablo 1. Analize alınan veri setleri ve sınıf dağılımı",
        ("Veri seti", "Deneydeki rol", "Birim", "Görüntü", "Birim sayısı", "İyi huylu", "Kötü huylu"),
        data_rows, (.91, 1.39, .70, .82, .78, .75, .82), 3,
        "Sınıf sayıları değerlendirme birimi üzerinden verildi. Kötü huylu sınıf pozitif olarak kodlandı.",
    )

    indexed = summary.set_index(["dataset", "representation", "selection"])
    conditions = list(product(rep_names, selection_names))
    auc_rows = []
    for rep, choice in conditions:
        development, breast, busi = (indexed.loc[(dataset, rep, choice)] for dataset in datasets)
        auc_rows.append((rep_names[rep], selection_names[choice], int(development.k),
                         f"{decimal(development.roc_auc)} ± {decimal(development.roc_auc_sd)}",
                         decimal(breast.roc_auc), decimal(busi.roc_auc)))
    add_table(
        document, "Tablo 2. Dokuz deney koşulunun ROC-AUC sonuçları",
        ("Temsil", "Öznitelik seçimi", "k", "BUS-BRA", "BrEaST", "BUSI"),
        auc_rows, (1.05, 1.53, .45, 1.23, .93, .98), 2,
        "BUS-BRA için beş dış katın aritmetik ortalaması ± örnek standart sapması verildi. BrEaST ve BUSI için sabit modellerin dış test AUC değerleri verildi. k ile SVM’ye aktarılan öznitelik sayısı gösterildi.",
    )

    stability_rows = [(rep_names[r.representation], selection_names[r.selection], r.initial_p, r.k,
                       decimal(r.reduction_percent, 1), decimal(r.jaccard), decimal(r.nogueira))
                      for r in stability.itertuples(index=False)]
    add_table(
        document, "Tablo 3. Öznitelik indirgeme ve seçim kararlılığı",
        ("Temsil", "Öznitelik seçimi", "Başlangıç", "k", "Azalma (%)", "Jaccard", "Nogueira"),
        stability_rows, (.87, 1.39, .82, .37, .99, .81, .92), 2,
        "Kararlılık, BUS-BRA’nın beş eğitim katında seçilen kümeler üzerinden betimsel olarak hesaplandı. Nogueira ölçütünde rastlantısal örtüşme için düzeltme uygulandı.",
    )

    effect_index = effects.set_index(["dataset", "representation", "variant", "baseline"])
    contrasts = (("mrmr", "all", "mRMR − Tümü"), ("stable_mrmr", "all", "Bootstrap − Tümü"),
                 ("stable_mrmr", "mrmr", "Bootstrap − mRMR"))
    effect_rows = []
    for rep in rep_names:
        for variant, baseline, label in contrasts:
            values = []
            for dataset in EXTERNAL:
                row = effect_index.loc[(dataset, rep, variant, baseline)]
                values.append(f"{decimal(row.auc_difference, 4, signed=True)} "
                              f"[{decimal(row.ci_low, 4)} – {decimal(row.ci_high, 4)}]")
            effect_rows.append((rep_names[rep], label, *values))
    add_table(
        document, "Tablo 4. Dış testlerde öznitelik seçiminin ROC-AUC’ye etkisi",
        ("Temsil", "Karşılaştırma", "BrEaST ΔAUC [%95 GA]", "BUSI ΔAUC [%95 GA]"),
        effect_rows, (.96, 1.53, 1.85, 1.83), 2,
        "Farklar aynı değerlendirme birimindeki model skorlarıyla karşılaştırıldı. %95 güven aralıkları 2.000 sınıf katmanlı eşleştirilmiş bootstrap tekrarıyla hesaplandı. Çoklu karşılaştırma düzeltmesi uygulanmadı.",
    )

    threshold_notes = {
        DEVELOPMENT: "Ölçütler beş dış kat için aritmetik olarak ortalandı. Her katta karar eşiği ilgili BUS-BRA eğitim bölümündeki iç doğrulamayla belirlendi.",
        "BrEaST": "Ölçütler vaka düzeyinde hesaplandı. Karar eşikleri BUS-BRA üzerinden sabitlendi.",
        "BUSI": "Ölçütler görüntü düzeyinde hesaplandı. Karar eşikleri BUS-BRA üzerinden sabitlendi.",
    }
    for number, dataset in enumerate(datasets, 5):
        threshold_rows = []
        for rep, choice in conditions:
            row = indexed.loc[(dataset, rep, choice)]
            rates = [decimal(100 * row[key], 1) for key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity")]
            threshold_rows.append((rep_names[rep], selection_names[choice], *rates, decimal(row.f1)))
        add_table(
            document, f"Tablo {number}. {dataset} veri setinde eşik temelli performans",
            ("Temsil", "Öznitelik seçimi", "Doğruluk (%)", "Dengeli doğruluk (%)", "Duyarlılık (%)", "Özgüllük (%)", "F1"),
            threshold_rows, (.87, 1.36, .77, .98, .82, .79, .49), 2, threshold_notes[dataset],
        )

    out.mkdir(exist_ok=True)
    document.save(out / "Bildiri_Tablolari.docx")
