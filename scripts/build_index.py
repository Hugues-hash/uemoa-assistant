# Builds the document index used by the assistant.
# Each PDF page is cut into short passages, and each passage keeps its source and page number,
# so every answer can point back to the exact page it came from.
# Run once: python scripts/build_index.py
import json, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
OUT = ROOT / "data" / "chunks.json"

# Title and public URL of each document (all public BCEAO publications)
SOURCES = {
    "cpm_2026-12-02.pdf": ("Communiqué du Comité de Politique Monétaire, 2 décembre 2026", "https://www.bceao.int/sites/default/files/2026-12/Communiqu%C3%A9%20de%20Presse%20du%20CPM%20du%202%20d%C3%A9cembre%202026.pdf"),
    "cpm_2026-09-09.pdf": ("Communiqué du Comité de Politique Monétaire, 9 septembre 2026", "https://www.bceao.int/sites/default/files/2026-09/Communiqu%C3%A9%20de%20Presse%20CPM%209%20septembre%202026.pdf"),
    "cpm_2026-06-10.pdf": ("Communiqué du Comité de Politique Monétaire, 10 juin 2026", "https://ns2.bceao.int/sites/default/files/2026-06/Communiqu%C3%A9%20de%20Presse%20CPM%20du%2010%20juin%202026.pdf"),
    "cpm_2025-12.pdf": ("Communiqué du Comité de Politique Monétaire, décembre 2025", "https://downloads.bceao.int/sites/default/files/2026-03/Communique_de_Presse-CPM_de_Dec_2025.pdf"),
    "rpm_2026-12.pdf": ("Rapport sur la politique monétaire dans l'UMOA, décembre 2026", "https://www.bceao.int/sites/default/files/2026-12/RAPPORT%20SUR%20LA%20POLITIQUE%20MONETAIRE%20DANS%20L%27UMOA%20-%20DECEMBRE%202026.pdf"),
    "rpm_2026-06.pdf": ("Rapport sur la politique monétaire dans l'UMOA, juin 2026", "https://www.bceao.int/sites/default/files/2026-07/RAPPORT_SUR_LA_POLITIQUE_MONETAIRE_DANS_L-UMOA-JUIN_2026.pdf"),
    "prix_2025.pdf": ("Rapport annuel sur l'évolution des prix à la consommation dans l'UEMOA en 2025", "https://www.bceao.int/sites/default/files/2026-06/Rapport_annuel_sur%20l%27%C3%A9volution%20des%20prix%20%C3%A0%20la%20consommation%20dans%20l%27UEMOA%20en%202025.pdf"),
    "inclusion_2024.pdf": ("Rapport annuel sur la situation de l'inclusion financière dans l'UEMOA, 2024", "https://www.bceao.int/sites/default/files/2026-06/Rapport_Annuel_Inclusion_Financiere_2024.pdf"),
    "loi_bancaire_textes.pdf": ("Textes d'application de la loi portant réglementation bancaire", "https://www.bceao.int/sites/default/files/2018-03/textes-application-de-la-loi-portant-reglementation_bancaire.pdf"),
    "bms_2026-09.pdf": ("Bulletin mensuel des statistiques, septembre 2026", "https://www.bceao.int/sites/default/files/2026-11/Bulletin%20mensuel%20des%20statistiques%20-%20Septembre%202026.pdf"),
}

# Lines that are page furniture, not content (draft header, address footer)
NOISE = [r"Version du \d", r"Version prenant en compte", r"en vue de sa transmission", r"intégrant", r"observations des membres", r"du Gouvernement$", r"Pour validation",
         r"transmission aux Membres", r"^CPM$", r"Avenue Abdoulaye FADIGA", r"BP 3108", r"courrier\.bceao", r"Politique Mon[ée]taire dans l.UMOA\s*-", r"^Page \|", r"^Bulletin mensuel des statistiques", r"^[—\-–_ ]+$"]

def clean(page):
    keep = []
    for line in page.splitlines():
        s = line.strip()
        if not s or any(re.search(p, s) for p in NOISE) or re.fullmatch(r"\d{1,3}", s):
            continue
        keep.append(re.sub(r"\s{2,}", " ", s))
    return " ".join(keep)

def passages(text, size=170, overlap=40):
    # windows of about 170 words with a small overlap, so a sentence is never lost between two passages
    w = text.split()
    out, i = [], 0
    while i < len(w):
        piece = w[i:i + size]
        if len(piece) >= 40 or not out:  # drop the tiny leftover at the end of a page
            out.append(" ".join(piece))
        i += size - overlap
    return out

chunks = []
for fname, (title, url) in SOURCES.items():
    raw = subprocess.run(["pdftotext", str(DOCS / fname), "-"], capture_output=True, text=True).stdout
    for pno, page in enumerate(raw.split("\f"), start=1):
        text = clean(page)
        if len(text.split()) < 60:  # skip near-empty pages (covers, tables of contents)
            continue
        for p in passages(text):
            toks = p.split()
            # skip passages that are mostly numbers (statistical tables): text search handles them badly,
            # and numbers come from the EDEN data tool instead
            if sum(any(ch.isdigit() for ch in t) for t in toks) / len(toks) > 0.35:
                continue
            chunks.append({"doc": fname, "title": title, "url": url, "page": pno, "text": p})

OUT.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
print(len(chunks), "passages from", len(SOURCES), "documents")
