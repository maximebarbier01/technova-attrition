"""Generate a local Power BI project and a grouped CSV from TechNova's EDA export."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["Département", "Poste", "Déplacements", "Heures supplémentaires",
          "Satisfaction", "Revenu mensuel", "Ancienneté"]
COUNTS = ["Effectif", "Sorties"]
BASE = "https://developer.microsoft.com/json-schemas/fabric/item/"


def aggregate(source):
    groups = Counter()
    seen = set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            employee = row["id_employee"]
            if not employee or employee in seen:
                raise ValueError("Identifiant absent ou dupliqué")
            seen.add(employee)
            pay = float(row["revenu_mensuel"])
            years = int(row["annees_dans_l_entreprise"])
            score = float(row["satisfaction_global"])
            left = int(row["a_quitte_l_entreprise"])
            if left not in (0, 1) or not 1 <= score <= 4 or years < 0 or not pay >= 0:
                raise ValueError("Valeur RH hors domaine")
            key = (row["departement"], row["poste"],
                   row["frequence_deplacement"].replace("Frequent", "Fréquent"),
                   {"0": "Non", "1": "Oui"}[row["heure_supplementaires"]],
                   "1 · Faible" if score <= 2 else "2 · Moyenne" if score <= 3 else "3 · Élevée",
                   "1 · < 3 000" if pay < 3000 else "2 · 3 000 à < 6 000" if pay < 6000 else "3 · ≥ 6 000",
                   "1 · < 2 ans" if years < 2 else "2 · 2 à 5 ans" if years <= 5 else "3 · 6 ans et +")
            if not all(key):
                raise ValueError("Dimension RH manquante")
            groups[key, left] += 1
    if not seen:
        raise ValueError("Source vide")
    return [(*key, groups[key, 0] + groups[key, 1], groups[key, 1])
            for key in sorted({key for key, _ in groups})]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def schema(name, version):
    return BASE + name + "/" + version + "/schema.json"


def model(folder, source):
    columns = [dict(name=k, dataType="string" if k in FIELDS else "int64",
                    sourceColumn=k, isHidden=k in COUNTS, summarizeBy="none")
               for k in FIELDS + COUNTS]
    measures = [
        ("Salariés", "SUM(RH[Effectif])", "#,0"),
        ("Départs", "SUM(RH[Sorties])", "#,0"),
        ("Taux de départ", "DIVIDE([Départs], [Salariés])", "0.0%"),
        ("Part des départs", "DIVIDE([Départs], CALCULATE([Départs], ALLSELECTED(RH)))", "0.0%")]
    query = [
        'let',
        f'    Source = Csv.Document(File.Contents("{source}"), [Delimiter=",", Encoding=65001]),',
        '    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),',
        '    Types = Table.TransformColumnTypes(Headers, {{"Effectif", Int64.Type}, {"Sorties", Int64.Type}})',
        'in Types']
    table = dict(name="RH", columns=columns,
                 measures=[dict(name=n, expression=e, formatString=f) for n, e, f in measures],
                 partitions=[dict(name="RH", mode="import", source=dict(type="m", expression=query))])
    write(folder / "definition.pbism", {"version": "1.0", "settings": {}})
    write(folder / "model.bim", dict(name="TechNova", compatibilityLevel=1600,
          model=dict(culture="fr-FR", defaultPowerBIDataSourceVersion="powerBI_V3",
                     sourceQueryCulture="fr-FR", tables=[table])))


def literal(value):
    return {"expr": {"Literal": {"Value": value}}}


def field(name):
    kind = "Column" if name in FIELDS else "Measure"
    return {"field": {kind: {"Expression": {"SourceRef": {"Entity": "RH"}}, "Property": name}},
            "queryRef": "RH." + name}


NAVY = "#102E46"
TEAL = "#00796E"
BLUE = "#3466A2"
WHITE = "#FFFFFF"
MIST = "#EDF3F6"


def color(hexcode):
    return {"solid": {"color": literal(f"'{hexcode}'")}}


def style(**props):
    return [{"properties": props}]


def visual(page, index, kind, title, rect, *, bg=WHITE, ink=NAVY, **roles):
    x, y, width, height = rect
    name = f"{page.name[-2:]}{index:018x}"
    container = {"background": style(show=literal("true"), color=color(bg),
                                     transparency=literal("0D"))}
    config = {"visualType": kind, "visualContainerObjects": container}
    if kind == "textbox":
        size = 21 if index == 0 else 11
        run = dict(value=title, textStyle=dict(fontSize=f"{size}pt", fontWeight="bold",
                                               color=ink, fontFamily="Segoe UI"))
        config["objects"] = {"general": style(paragraphs=[{"textRuns": [run]}])}
    else:
        config["query"] = {"queryState": {
            role: {"projections": [field(k) for k in keys]} for role, keys in roles.items()}}
        container["title"] = style(show=literal("true"), text=literal("'" + title.replace("'", "''") + "'"),
                                   fontSize=literal("13D"), bold=literal("true"),
                                   fontColor=color(ink if kind == "card" else NAVY))
        container["border"] = style(show=literal("true"), color=color("#DCE7EC"), radius=literal("10D"))
        off = literal("false")
        on = literal("true")
        if kind == "card":
            config["objects"] = {"categoryLabels": style(show=off),
                                 "labels": style(color=color(ink), fontSize=literal("32D"),
                                                 labelDisplayUnits=literal("1D"))}
        elif kind == "slicer":
            config["objects"] = {"header": style(show=off),
                                 "items": style(fontColor=color(NAVY), textSize=literal("11D"))}
        elif kind == "clusteredBarChart":
            config["objects"] = {
                "dataPoint": style(defaultColor=color(ink)),
                "labels": style(show=on, color=color(NAVY), fontSize=literal("11D"),
                                labelDisplayUnits=literal("1D"), labelPosition=literal("'OutsideEnd'")),
                "categoryAxis": style(showAxisTitle=off, labelColor=color(NAVY),
                                      fontSize=literal("11D"), maxMarginFactor=literal("45D")),
                "valueAxis": style(show=off, showAxisTitle=off, start=literal("0D"))}
            key = "Y" if roles["Category"] == ["Poste"] else "Category"
            config["query"]["sortDefinition"] = {"sort": [{
                "field": field(roles[key][0])["field"],
                "direction": "Descending" if key == "Y" else "Ascending"}]}
        elif kind == "tableEx":
            config["objects"] = {
                "grid": style(gridVertical=off, gridHorizontal=off, rowPadding=literal("5D")),
                "columnHeaders": style(backColor=color(NAVY), fontColor=color(WHITE),
                                       fontSize=literal("11D")),
                "values": style(backColorPrimary=color(WHITE), backColorSecondary=color("#EFF7F7"),
                                fontColorPrimary=color(NAVY), fontColorSecondary=color(NAVY),
                                fontSize=literal("11D"))}
            config["query"]["sortDefinition"] = {"sort": [
                {"field": field("Départs")["field"], "direction": "Descending"}]}
    write(page / "visuals" / name / "visual.json", {
        "$schema": schema("report/definition/visualContainer", "2.1.0"), "name": name,
        "position": dict(x=x, y=y, width=width, height=height, z=index, tabOrder=index),
        "visual": config})


def report(folder):
    write(folder / "definition.pbir", {"version": "4.0", "datasetReference": {
        "byPath": {"path": "../TechNova.SemanticModel"}}})
    definition = folder / "definition"
    write(definition / "version.json", {
        "$schema": schema("report/definition/versionMetadata", "1.0.0"),
        "version": "2.0.0"})
    write(definition / "report.json", {
        "$schema": schema("report/definition/report", "2.0.0"),
        "themeCollection": {"baseTheme": {"name": "CY24SU06", "type": "SharedResources",
            "reportVersionAtImport": "5.55"}}})
    pages = definition / "pages"
    names = ["Pilotage RH", "Conditions de travail", "Priorités RH"]
    ids = [f"{i:020x}" for i in range(1, 4)]
    write(pages / "pages.json", {"$schema": schema("report/definition/pagesMetadata", "1.0.0"),
                                 "pageOrder": ids, "activePageName": ids[0]})
    for i, label in enumerate(names):
        page = pages / ids[i]
        write(page / "page.json", {"$schema": schema("report/definition/page", "1.4.0"),
              "name": page.name, "displayName": label, "displayOption": "FitToPage",
              "width": 1440, "height": 810,
              "objects": {"background": style(color=color(MIST), transparency=literal("0D"))}})
        visual(page, 0, "textbox", f"   TechNova     /     {label}", (0, 0, 1150, 64),
               bg=NAVY, ink=WHITE)
        visual(page, 10, "textbox", f"     ANALYSE RH       •       0{i+1}   /   03",
               (1150, 0, 290, 64), bg=TEAL, ink=WHITE)
        for j, (metric, caption, ink, bg) in enumerate([
                ("Salariés", "Effectif étudié", NAVY, WHITE),
                ("Départs", "Départs observés", BLUE, WHITE),
                ("Taux de départ", "Taux de départ", WHITE, TEAL)]):
            visual(page, j+1, "card", caption, (24+j*344, 82, 328, 144),
                   ink=ink, bg=bg, Values=[metric])
        visual(page, 4, "slicer", "Département", (1056, 82, 360, 144), Values=["Département"])
        notes = [
            "Lecture   /   Le nombre de départs dépend de la taille des équipes. Comparez aussi les taux par métier.",
            "Lecture   /   Chaque barre indique la part des salariés partis dans le groupe. Ces écarts ne prouvent pas un lien de cause à effet.",
            "Vigilance   /   Vérifiez les effectifs avant de comparer les taux. La part des départs se rapporte au total de la sélection."]
        visual(page, 11, "textbox", notes[i], (24, 758, 1392, 42), bg=MIST, ink=NAVY)
        if i == 2:
            visual(page, 5, "tableEx", "Départs par métier et fréquence des déplacements",
                   (24, 246, 906, 496), Values=["Poste", "Déplacements", "Salariés",
                   "Départs", "Taux de départ", "Part des départs"])
            visual(page, 6, "clusteredBarChart", "Taux de départ par ancienneté",
                   (946, 246, 470, 496), ink=TEAL, Category=["Ancienneté"],
                   Y=["Taux de départ"], Tooltips=["Salariés", "Départs"])
        else:
            charts = [
                ("Poste", "Départs", "Départs par métier", (24, 246, 688, 496), BLUE),
                ("Poste", "Taux de départ", "Taux de départ par métier", (728, 246, 688, 496), TEAL)
            ] if not i else [
                (dim, "Taux de départ", "Taux de départ par " + caption,
                 (24+j%2*704, 246+j//2*256, 688, 240), TEAL if j%2 == 0 else BLUE)
                for j, (dim, caption) in enumerate([
                    ("Satisfaction", "niveau de satisfaction"),
                    ("Heures supplémentaires", "recours aux heures supplémentaires"),
                    ("Revenu mensuel", "tranche de revenu mensuel"),
                    ("Déplacements", "fréquence de déplacement")])]
            for j, (dim, metric, title, rect, ink) in enumerate(charts):
                visual(page, j+5, "clusteredBarChart", title, rect, ink=ink,
                       Category=[dim], Y=[metric], Tooltips=["Salariés"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--refresh", action="store_true", help="Actualiser uniquement rh.csv")
    parser.add_argument("--windows-path", help="Dossier Windows correspondant à la destination WSL")
    args = parser.parse_args()
    rows = aggregate(ROOT / "data/interim/data_eda.csv")
    dest = args.destination.resolve()
    if not args.refresh:
        dest.mkdir(parents=True, exist_ok=False)
    elif not (dest / "TechNova.pbip").is_file():
        parser.error("Projet TechNova introuvable")
    csv_path = dest / "rh.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS + COUNTS)
        writer.writerows(rows)
    if args.refresh:
        return
    source = args.windows_path + "/rh.csv" if args.windows_path else str(csv_path)
    model(dest / "TechNova.SemanticModel", source.replace("/", chr(92)))
    report(dest / "TechNova.Report")
    write(dest / "TechNova.pbip", {"$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json", "version": "1.0",
          "artifacts": [{"report": {"path": "TechNova.Report"}}], "settings": {"enableAutoRecovery": True}})
    print(dest, sum(r[-2] for r in rows), "salariés,", sum(r[-1] for r in rows), "départs")


if __name__ == "__main__":
    main()
