from pathlib import Path
import csv
import statistics

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas


ROOT = Path("/home/user/ankit/Brain_graph1")
ATLAS_DIR = ROOT / "ABIDE_data" / "Craddock"
OUTPUT_PDF = ROOT / "abide_dataset_details.pdf"
PAGE_W, PAGE_H = A4


def collect_local_stats():
    x_data = np.load(ATLAS_DIR / "X.npz", allow_pickle=True)
    keys = sorted(x_data.files, key=lambda x: int(x.split("_")[1]))
    shapes = [x_data[k].shape for k in keys]

    labels = np.load(ATLAS_DIR / "Y.npy", allow_pickle=True)
    uniq, counts = np.unique(labels, return_counts=True)
    label_counts = {int(k): int(v) for k, v in zip(uniq, counts)}

    with open(ATLAS_DIR / "demographics.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    site_counts = {}
    sex_counts = {}
    ages = []
    for row in rows:
        site = row.get("SITE_ID")
        if site:
            site_counts[site] = site_counts.get(site, 0) + 1
        sex = row.get("SEX")
        if sex:
            sex_counts[sex] = sex_counts.get(sex, 0) + 1
        age = row.get("AGE_AT_SCAN")
        if age:
            try:
                ages.append(float(age))
            except ValueError:
                pass

    return {
        "subjects": len(rows),
        "label_counts": label_counts,
        "n_sites": len(site_counts),
        "top_sites": sorted(site_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8],
        "sex_counts": sex_counts,
        "age_mean": round(statistics.mean(ages), 3) if ages else None,
        "age_std": round(statistics.pstdev(ages), 3) if ages else None,
        "n_samples": len(keys),
        "roi_count": shapes[0][0],
        "time_min": min(s[1] for s in shapes),
        "time_max": max(s[1] for s in shapes),
    }


def draw_title(c, title, subtitle=None):
    c.setFont("Helvetica-Bold", 20)
    c.drawString(1.5 * cm, PAGE_H - 1.8 * cm, title)
    if subtitle:
        c.setFont("Helvetica", 10)
        c.drawString(1.5 * cm, PAGE_H - 2.5 * cm, subtitle)


def draw_bullet_block(c, x, y, heading, bullets, width=17.5 * cm):
    c.setFont("Helvetica-Bold", 12)
    c.drawString(x, y, heading)
    y -= 0.45 * cm
    c.setFont("Helvetica", 10)
    for bullet in bullets:
        lines = wrap_text(bullet, 100)
        c.drawString(x + 0.3 * cm, y, u"\u2022")
        c.drawString(x + 0.75 * cm, y, lines[0])
        y -= 0.42 * cm
        for extra in lines[1:]:
            c.drawString(x + 0.75 * cm, y, extra)
            y -= 0.4 * cm
        y -= 0.08 * cm
    return y


def wrap_text(text, width):
    words = text.split()
    lines = []
    current = []
    for word in words:
        trial = " ".join(current + [word])
        if len(trial) <= width:
            current.append(word)
        else:
            if current:
                lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines


def draw_table(c, x, y, headers, rows, col_widths):
    row_h = 0.7 * cm
    total_w = sum(col_widths)
    c.setFillColor(colors.HexColor("#0d3b66"))
    c.rect(x, y - row_h, total_w, row_h, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 9)
    cur_x = x
    for header, width in zip(headers, col_widths):
        c.drawString(cur_x + 0.12 * cm, y - 0.46 * cm, header)
        cur_x += width

    c.setFont("Helvetica", 9)
    cur_y = y - row_h
    for idx, row in enumerate(rows):
        cur_y -= row_h
        c.setFillColor(colors.HexColor("#f7f7f7") if idx % 2 == 0 else colors.white)
        c.rect(x, cur_y, total_w, row_h, stroke=1, fill=1)
        c.setFillColor(colors.black)
        cur_x = x
        for cell, width in zip(row, col_widths):
            c.drawString(cur_x + 0.12 * cm, cur_y + 0.22 * cm, str(cell))
            cur_x += width
    return cur_y


def page_one(c, stats):
    draw_title(
        c,
        "ABIDE Dataset Details",
        "Prepared for the local workspace under /home/user/ankit/Brain_graph1",
    )

    y = PAGE_H - 3.6 * cm
    y = draw_bullet_block(
        c,
        1.5 * cm,
        y,
        "What ABIDE Is",
        [
            "ABIDE stands for Autism Brain Imaging Data Exchange. It is a multi-site resting-state fMRI dataset used for autism classification and brain-connectivity research.",
            "The dataset aggregates participants collected at multiple imaging centers, which makes site variability an important issue during model evaluation.",
            "In this workspace, ALTER-style experiments use site-ID-wise stratification so that train, validation, and test splits preserve the collection-site distribution.",
        ],
    )

    y = draw_bullet_block(
        c,
        1.5 * cm,
        y - 0.2 * cm,
        "How It Is Represented Here",
        [
            "Each atlas folder contains X.npz, Y.npy, and demographics.csv.",
            "X.npz stores one matrix per subject with shape (ROIs x timepoints).",
            "Y.npy stores binary labels used by the local training code.",
            "demographics.csv includes subject metadata such as SITE_ID, age, sex, and clinical fields.",
        ],
    )

    y -= 0.2 * cm
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1.5 * cm, y, "Local Craddock Atlas Snapshot")
    y -= 0.7 * cm
    stats_rows = [
        ["Subjects", stats["subjects"]],
        ["ROI count", stats["roi_count"]],
        ["Timepoints range", f'{stats["time_min"]} to {stats["time_max"]}'],
        ["Unique sites", stats["n_sites"]],
        ["Label counts", str(stats["label_counts"])],
        ["Mean age", stats["age_mean"]],
        ["Age std", stats["age_std"]],
        ["Sex counts", str(stats["sex_counts"])],
    ]
    draw_table(c, 1.5 * cm, y, ["Field", "Value"], stats_rows, [5.0 * cm, 10.5 * cm])


def page_two(c, stats):
    draw_title(
        c,
        "ABIDE in This Workspace",
        "These values come from ABIDE_data/Craddock and reflect the prepared local version used by the benchmark scripts.",
    )
    y = PAGE_H - 3.6 * cm
    top_site_rows = [[name, count] for name, count in stats["top_sites"]]
    y_end = draw_table(c, 1.5 * cm, y, ["Top site", "Subjects"], top_site_rows, [6.0 * cm, 4.0 * cm])

    y = y_end - 1.0 * cm
    y = draw_bullet_block(
        c,
        1.5 * cm,
        y,
        "Interpretation Notes",
        [
            "The local prepared Craddock folder has 856 subjects, 200 ROIs per subject, and variable sequence lengths from 78 to 296 timepoints before any model-specific truncation.",
            "Because ABIDE is multi-site, naive random splitting can leak site effects. The ALTER setup instead stratifies by SITE_ID and uses a 70/10/20 train/validation/test split.",
            "The label file in this workspace is already encoded as binary 0/1 values. The counts observed locally are 398 for class 0 and 458 for class 1.",
            "The most represented sites in the local prepared folder are NYU, UM_1, USM, UCLA_1, and PITT, so site imbalance is substantial enough that stratification matters.",
        ],
    )

    y = draw_bullet_block(
        c,
        1.5 * cm,
        y - 0.2 * cm,
        "Why This Matters for Modeling",
        [
            "Functional connectivity models often convert each subject time series into a Pearson-correlation matrix, then use that graph or matrix for classification.",
            "Changing the atlas changes the number of ROIs, graph size, and feature dimensionality. In the ALTER paper setting, ABIDE is associated with the Craddock 200 atlas.",
            "When you compare baselines fairly, they should all use the same atlas, the same split policy, and ideally the same preprocessed subject pool.",
        ],
    )


def main():
    stats = collect_local_stats()
    c = canvas.Canvas(str(OUTPUT_PDF), pagesize=A4)
    page_one(c, stats)
    c.showPage()
    page_two(c, stats)
    c.save()
    print(f"Saved PDF to {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
