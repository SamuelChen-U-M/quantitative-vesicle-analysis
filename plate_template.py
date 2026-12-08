#!/usr/bin/env python3
"""Write the Excel plate-map template read by the Cytation 5 naming system.

    python plate_template.py plate_map_384.xlsx          # 384-well (default)
    python plate_template.py plate_map_96.xlsx --wells 96

Sheets
------
Read me       what to fill in, and the rules
Condition     one name per well; a blank well is not used     (read by the app)
Condition 2   optional second factor, e.g. a concentration    (read by the app)
Replicate     a whole number per well, 1 or more               (read by the app)
Check         a live plate showing, well by well, whether the layers agree
Example       a filled-in corner of a plate                     (never read)

The app finds each grid by its own 1..N / A..P labels rather than by fixed cell
addresses, so adding a note above a grid does not break the import. Sheet names
must stay exactly as written.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from cytation_metadata import PLATE_FORMATS, row_letters

FONT = "Arial"
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")       # soft yellow: fill these in
HEADER_FILL = PatternFill("solid", fgColor="D9D9D9")
EXAMPLE_FILL = PatternFill("solid", fgColor="E2EFDA")
OK_FILL = PatternFill("solid", fgColor="C6EFCE")
BAD_FILL = PatternFill("solid", fgColor="FFC7CE")
THIN = Side(style="thin", color="A6A6A6")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

#: The grid's top-left label cell. Row 1 holds the title, row 2 the legend.
GRID_TOP = 4       # header row (1..N); plate row A is on GRID_TOP + 1
GRID_LEFT = 1      # column A holds the row letters; plate column 1 is column B


def _font(**kwargs) -> Font:
    return Font(name=FONT, **kwargs)


def _draw_grid(sheet, title: str, legend: str, n_rows: int, n_columns: int,
               fill: PatternFill, cell_width: float = 11.0) -> None:
    """Title, legend, and an empty labelled plate grid."""
    sheet["A1"] = title
    sheet["A1"].font = _font(bold=True, size=14)
    sheet["A2"] = legend
    sheet["A2"].font = _font(italic=True, size=10, color="595959")

    corner = sheet.cell(row=GRID_TOP, column=GRID_LEFT, value="Row / Col")
    corner.font = _font(bold=True, size=9)
    corner.fill = HEADER_FILL
    corner.border = BOX
    corner.alignment = Alignment(horizontal="center", vertical="center")

    for number in range(1, n_columns + 1):
        cell = sheet.cell(row=GRID_TOP, column=GRID_LEFT + number, value=number)
        cell.font = _font(bold=True)
        cell.fill = HEADER_FILL
        cell.border = BOX
        cell.alignment = Alignment(horizontal="center")
        sheet.column_dimensions[get_column_letter(GRID_LEFT + number)].width = cell_width

    for index, letter in enumerate(row_letters(n_rows)):
        row = GRID_TOP + 1 + index
        label = sheet.cell(row=row, column=GRID_LEFT, value=letter)
        label.font = _font(bold=True)
        label.fill = HEADER_FILL
        label.border = BOX
        label.alignment = Alignment(horizontal="center")
        for number in range(1, n_columns + 1):
            cell = sheet.cell(row=row, column=GRID_LEFT + number)
            cell.fill = fill
            cell.border = BOX
            cell.font = _font(size=10)
            cell.alignment = Alignment(horizontal="center", vertical="center",
                                       shrink_to_fit=True)

    sheet.column_dimensions[get_column_letter(GRID_LEFT)].width = 10
    sheet.freeze_panes = sheet.cell(row=GRID_TOP + 1, column=GRID_LEFT + 1)
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    sheet.sheet_properties.pageSetUpPr.fitToPage = True


def _grid_range(n_rows: int, n_columns: int) -> str:
    first = f"{get_column_letter(GRID_LEFT + 1)}{GRID_TOP + 1}"
    last = f"{get_column_letter(GRID_LEFT + n_columns)}{GRID_TOP + n_rows}"
    return f"{first}:{last}"


def write_plate_template(path: Path, plate_format: int = 384) -> Path:
    """Write a blank plate-map workbook for ``plate_format`` wells."""
    n_rows, n_columns = PLATE_FORMATS[int(plate_format)]
    last_row = row_letters(n_rows)[-1]
    grid = _grid_range(n_rows, n_columns)

    book = Workbook()

    # ---- Read me ------------------------------------------------------
    readme = book.active
    readme.title = "Read me"
    lines = [
        (f"Plate map template - {plate_format}-well plate (rows A-{last_row}, columns 1-{n_columns})",
         _font(bold=True, size=14)),
        ("", None),
        ("What to fill in", _font(bold=True, size=11)),
        ("Condition   - the condition name for each well that holds a sample. Leave a well blank if it is not used.", None),
        ("Condition 2 - optional second factor for the same well (for example a concentration or a treatment time).", None),
        ("Replicate   - a whole number, 1 or more, for every well that has a Condition.", None),
        ("Only the yellow cells are read. Keep the sheet names exactly as they are.", _font(bold=True)),
        ("", None),
        ("How replicates work", _font(bold=True, size=11)),
        ("Wells with the same Condition but different Replicate numbers are independent replicates:", None),
        ("they are counted separately when error bars and statistics are computed.", None),
        ("Wells with the same Condition AND the same Replicate number are pooled as one replicate", None),
        ("(use this for technical replicate wells from a single preparation).", None),
        ("", None),
        ("Before importing", _font(bold=True, size=11)),
        ("Open the Check sheet. Every used well should read OK. Anything red is a well filled in one", None),
        ("sheet but not another - usually a typing slip.", None),
        ("", None),
        ("Importing", _font(bold=True, size=11)),
        ("In Quantitative Vesicle Analysis, Step 1: choose the Cytation 5 naming system, then Import Plate Map",
         None),
        ("and select this file. The Example sheet is never read.", None),
        ("", None),
        ("Pasting instead of importing", _font(bold=True, size=11)),
        ("You can also copy a whole grid here (including the 1..N and A..P labels) and paste it into the", None),
        ("plate-map grid in Step 1 with Ctrl+V / Cmd+V. The labels tell the app where the block belongs.", None),
    ]
    for index, (text, font) in enumerate(lines, start=1):
        cell = readme.cell(row=index, column=1, value=text)
        cell.font = font or _font(size=10)
    readme.column_dimensions["A"].width = 110

    # ---- Condition / Condition 2 / Replicate --------------------------
    condition = book.create_sheet("Condition")
    _draw_grid(condition, "Condition",
               "One condition name per used well. Blank = well not used. "
               "Example: CAPS_deltaCCS-SBP", n_rows, n_columns, INPUT_FILL, 13.0)

    condition_2 = book.create_sheet("Condition 2")
    _draw_grid(condition_2, "Condition 2 (optional)",
               "A second factor for the same well, e.g. 10 uM or 2hr. "
               "Leave the whole sheet blank if you do not need it.",
               n_rows, n_columns, INPUT_FILL, 11.0)

    replicate = book.create_sheet("Replicate")
    _draw_grid(replicate, "Replicate",
               "A whole number (1, 2, 3 ...) for every well that has a Condition.",
               n_rows, n_columns, INPUT_FILL, 7.0)
    validation = DataValidation(
        type="whole", operator="greaterThanOrEqual", formula1="1", allow_blank=True,
        showErrorMessage=True, errorTitle="Replicate",
        error="Enter a whole number, 1 or more.",
        showInputMessage=True, promptTitle="Replicate",
        prompt="Whole number, 1 or more. Same condition + different number = independent replicate.",
    )
    replicate.add_data_validation(validation)
    validation.add(grid)

    # ---- Check -----------------------------------------------------------
    check = book.create_sheet("Check")
    _draw_grid(check, "Check",
               "Live, well by well. OK = the layers agree. Red = filled in one sheet but not "
               "another. Blank = unused well.", n_rows, n_columns,
               PatternFill(fill_type=None), 13.0)
    for index in range(n_rows):
        row = GRID_TOP + 1 + index
        for number in range(1, n_columns + 1):
            column = get_column_letter(GRID_LEFT + number)
            c = f"Condition!{column}{row}"
            c2 = f"'Condition 2'!{column}{row}"
            r = f"Replicate!{column}{row}"
            # Each IF only evaluates its inner test when the outer one passed, so
            # a text replicate never reaches INT() and cannot raise #VALUE!.
            formula = (
                f'=IF(AND({c}="",{r}="",{c2}=""),"",'
                f'IF({c}="","no condition",'
                f'IF({r}="","no replicate",'
                f'IF(NOT(ISNUMBER({r})),"bad replicate",'
                f'IF(OR({r}<1,{r}<>INT({r})),"bad replicate","OK")))))'
            )
            cell = check.cell(row=row, column=GRID_LEFT + number, value=formula)
            cell.font = _font(size=9)

    check.conditional_formatting.add(
        grid, CellIsRule(operator="equal", formula=['"OK"'], fill=OK_FILL))
    first_cell = f"{get_column_letter(GRID_LEFT + 1)}{GRID_TOP + 1}"
    check.conditional_formatting.add(
        grid, FormulaRule(formula=[f'AND({first_cell}<>"",{first_cell}<>"OK")'], fill=BAD_FILL))

    summary_row = GRID_TOP + n_rows + 2
    summary = [
        ("Wells OK", f'=COUNTIF({grid},"OK")'),
        ("No condition (replicate or condition 2 given)", f'=COUNTIF({grid},"no condition")'),
        ("No replicate (condition given)", f'=COUNTIF({grid},"no replicate")'),
        ("Replicate not a whole number of 1 or more", f'=COUNTIF({grid},"bad replicate")'),
        ("Wells needing attention", f"=SUM(C{summary_row + 1}:C{summary_row + 3})"),
    ]
    for offset, (label, formula) in enumerate(summary):
        label_cell = check.cell(row=summary_row + offset, column=1, value=label)
        label_cell.font = _font(bold=(offset == len(summary) - 1), size=10)
        check.merge_cells(start_row=summary_row + offset, start_column=1,
                          end_row=summary_row + offset, end_column=2)
        value = check.cell(row=summary_row + offset, column=3, value=formula)
        value.font = _font(bold=True, size=10)
        value.alignment = Alignment(horizontal="center")
        value.border = BOX
    attention = f"C{summary_row + len(summary) - 1}"
    check.conditional_formatting.add(
        attention, CellIsRule(operator="greaterThan", formula=["0"], fill=BAD_FILL))
    check.conditional_formatting.add(
        attention, CellIsRule(operator="equal", formula=["0"], fill=OK_FILL))

    # ---- Example ---------------------------------------------------------
    example = book.create_sheet("Example")
    example["A1"] = "Example - never read by the app"
    example["A1"].font = _font(bold=True, size=14)
    example["A2"] = ("Three conditions in triplicate across row B, and a dose series in row C. "
                     "Copy the pattern, not these cells.")
    example["A2"].font = _font(italic=True, size=10, color="595959")

    sample = {
        "Condition": {
            "B": ["CAPS", "CAPS", "CAPS", "CAPS_WT", "CAPS_WT", "CAPS_WT",
                  "Blank", "Blank", "Blank"],
            "C": ["CAPS"] * 9,
        },
        "Condition 2": {
            "B": [""] * 9,
            "C": ["0 uM"] * 3 + ["10 uM"] * 3 + ["50 uM"] * 3,
        },
        "Replicate": {
            "B": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "C": [1, 2, 3, 1, 2, 3, 1, 2, 3],
        },
    }
    top = 4
    for block, (layer, rows) in enumerate(sample.items()):
        origin = top + block * 6
        head = example.cell(row=origin, column=1, value=layer)
        head.font = _font(bold=True)
        for number in range(1, 10):
            cell = example.cell(row=origin, column=1 + number, value=number)
            cell.font = _font(bold=True)
            cell.fill = HEADER_FILL
            cell.border = BOX
            cell.alignment = Alignment(horizontal="center")
        for offset, letter in enumerate(["A", "B", "C", "D"]):
            label = example.cell(row=origin + 1 + offset, column=1, value=letter)
            label.font = _font(bold=True)
            label.fill = HEADER_FILL
            label.border = BOX
            label.alignment = Alignment(horizontal="center")
            values = rows.get(letter, [""] * 9)
            for number in range(1, 10):
                value = values[number - 1] if number - 1 < len(values) else ""
                cell = example.cell(row=origin + 1 + offset, column=1 + number,
                                    value=value if value != "" else None)
                cell.fill = EXAMPLE_FILL if value != "" else PatternFill(fill_type=None)
                cell.border = BOX
                cell.font = _font(size=10)
                cell.alignment = Alignment(horizontal="center", shrink_to_fit=True)
    example.column_dimensions["A"].width = 12
    for number in range(2, 11):
        example.column_dimensions[get_column_letter(number)].width = 11

    # Open on the first sheet a person fills in.
    book.active = book.sheetnames.index("Condition")
    for sheet in book.worksheets:
        sheet.sheet_view.tabSelected = sheet.title == "Condition"

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="Where to write the .xlsx template")
    parser.add_argument("--wells", type=int, choices=sorted(PLATE_FORMATS), default=384)
    args = parser.parse_args()
    print(f"Wrote {write_plate_template(Path(args.output), args.wells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
