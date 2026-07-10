"""Convert FINDINGS.md to PDF using markdown + fpdf2 with Unicode support."""
import markdown
import re
import os
from fpdf import FPDF
from html.parser import HTMLParser

FINDINGS_PATH = "FINDINGS.md"
OUTPUT_PATH = "FINDINGS.pdf"
REPORTS_DIR = "reports/plots"

# Windows system font directory
FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


class MarkdownPDF(FPDF):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Register a Unicode TrueType font (DejaVu or fall back to Arial)
        self._register_unicode_fonts()

    def _register_unicode_fonts(self):
        # Try common Windows Unicode fonts
        arial = os.path.join(FONT_DIR, "arial.ttf")
        arialb = os.path.join(FONT_DIR, "arialbd.ttf")
        ariali = os.path.join(FONT_DIR, "ariali.ttf")
        arialbi = os.path.join(FONT_DIR, "arialbi.ttf")
        if os.path.exists(arial):
            self.add_font("UniFont", "", arial, uni=True)
            self.add_font("UniFont", "B", arialb if os.path.exists(arialb) else arial, uni=True)
            self.add_font("UniFont", "I", ariali if os.path.exists(ariali) else arial, uni=True)
            self.add_font("UniFont", "BI", arialbi if os.path.exists(arialbi) else arial, uni=True)
            self.font_family_name = "UniFont"
        else:
            # Fallback to built-in Helvetica with character replacement
            self.font_family_name = "Helvetica"

    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font(self.font_family_name, "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")


class MDParser(HTMLParser):
    """Parse HTML produced by markdown and render to FPDF."""

    def __init__(self, pdf: MarkdownPDF):
        super().__init__()
        self.pdf = pdf
        self.font = pdf.font_family_name
        self.style_stack = []
        self.current_text = ""
        self.in_table = False
        self.table_rows = []
        self.current_row = []
        self.current_cell = ""
        self.in_th = False
        self.in_td = False
        self.in_li = False
        self.list_depth = 0
        self.in_code = False
        self.in_em = False
        self.in_strong = False
        self.pending_images = []

    def _flush_text(self):
        t = self.current_text
        self.current_text = ""
        return t

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == "h1":
            self._flush_text()
            self.style_stack.append("h1")
        elif tag == "h2":
            self._flush_text()
            self.style_stack.append("h2")
        elif tag == "h3":
            self._flush_text()
            self.style_stack.append("h3")
        elif tag == "h4":
            self._flush_text()
            self.style_stack.append("h4")
        elif tag == "p":
            self._flush_text()
        elif tag == "strong":
            self.in_strong = True
        elif tag == "em":
            self.in_em = True
        elif tag == "code":
            self.in_code = True
        elif tag == "table":
            self.in_table = True
            self.table_rows = []
        elif tag == "tr":
            self.current_row = []
        elif tag == "th":
            self.in_th = True
            self.current_cell = ""
        elif tag == "td":
            self.in_td = True
            self.current_cell = ""
        elif tag == "ul" or tag == "ol":
            self.list_depth += 1
        elif tag == "li":
            self.in_li = True
            self.current_text = ""
        elif tag == "img":
            src = attrs_dict.get("src", "")
            alt = attrs_dict.get("alt", "")
            self.pending_images.append((src, alt))
        elif tag == "hr":
            self.pdf.ln(3)
            self.pdf.set_draw_color(180, 180, 180)
            self.pdf.line(10, self.pdf.get_y(), self.pdf.w - 10, self.pdf.get_y())
            self.pdf.ln(3)

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3", "h4"):
            text = self._flush_text()
            if self.style_stack and self.style_stack[-1] == tag:
                self.style_stack.pop()
            sizes = {"h1": 20, "h2": 16, "h3": 13, "h4": 11}
            self.pdf.ln(4)
            self.pdf.set_font(self.font, "B", sizes.get(tag, 12))
            self.pdf.multi_cell(0, 8, text, align="L")
            self.pdf.ln(2)
        elif tag == "p":
            text = self._flush_text()
            if text.strip():
                self.pdf.set_font(self.font, "", 10)
                self.pdf.multi_cell(0, 5, text, align="L")
                self.pdf.ln(2)
            # Render any pending images after the paragraph
            for src, alt in self.pending_images:
                self._render_image(src, alt)
            self.pending_images = []
        elif tag == "strong":
            self.in_strong = False
        elif tag == "em":
            self.in_em = False
        elif tag == "code":
            self.in_code = False
        elif tag == "th":
            self.in_th = False
            self.current_row.append(self.current_cell.strip())
        elif tag == "td":
            self.in_td = False
            self.current_row.append(self.current_cell.strip())
        elif tag == "tr":
            if self.current_row:
                self.table_rows.append(self.current_row)
        elif tag == "table":
            self.in_table = False
            self._render_table()
        elif tag == "li":
            text = self._flush_text()
            indent = 10 + (self.list_depth - 1) * 5
            self.pdf.set_font(self.font, "", 10)
            self.pdf.set_x(indent)
            self.pdf.multi_cell(0, 5, f"  •  {text}", align="L")
            self.in_li = False
        elif tag in ("ul", "ol"):
            self.list_depth = max(0, self.list_depth - 1)
            if self.list_depth == 0:
                self.pdf.ln(2)

    def handle_data(self, data):
        if self.in_th or self.in_td:
            self.current_cell += data
        else:
            self.current_text += data

    def _render_image(self, src, alt):
        img_path = os.path.join(os.path.dirname(FINDINGS_PATH), src)
        if os.path.exists(img_path):
            self.pdf.ln(3)
            if alt:
                self.pdf.set_font(self.font, "I", 9)
                self.pdf.multi_cell(0, 5, alt, align="L")
                self.pdf.ln(1)
            try:
                page_w = self.pdf.w - 20
                self.pdf.image(img_path, x=10, w=min(page_w, 180))
            except Exception as e:
                self.pdf.set_font(self.font, "I", 9)
                self.pdf.multi_cell(0, 5, f"[Image: {alt or src} -- could not embed: {e}]", align="L")
            self.pdf.ln(3)
        else:
            self.pdf.set_font(self.font, "I", 9)
            self.pdf.multi_cell(0, 5, f"[Image not found: {src}]", align="L")
            self.pdf.ln(2)

    def _calc_row_height(self, row, col_w, line_h=5):
        """Calculate the height needed for a row without rendering."""
        max_h = line_h
        for cell in row:
            # Use split_only to count lines without drawing
            lines = self.pdf.multi_cell(col_w, line_h, cell, border=0,
                                        split_only=True)
            cell_h = len(lines) * line_h
            if cell_h > max_h:
                max_h = cell_h
        return max_h

    def _render_table(self):
        if not self.table_rows:
            return
        self.pdf.ln(2)
        num_cols = max(len(r) for r in self.table_rows)
        usable = self.pdf.w - 20
        col_w = usable / num_cols
        line_h = 5
        page_bottom = self.pdf.h - self.pdf.b_margin

        for i, row in enumerate(self.table_rows):
            # Pad row to num_cols if needed
            while len(row) < num_cols:
                row.append("")

            is_header = (i == 0)
            if is_header:
                self.pdf.set_font(self.font, "B", 9)
                self.pdf.set_fill_color(230, 230, 230)
            else:
                self.pdf.set_font(self.font, "", 9)

            # Pre-calculate row height
            row_h = self._calc_row_height(row, col_w, line_h)

            # Check if this row fits on the current page
            if self.pdf.get_y() + row_h > page_bottom:
                self.pdf.add_page()
                # Re-render header on new page if we're mid-table
                if not is_header and self.table_rows:
                    header_row = self.table_rows[0]
                    while len(header_row) < num_cols:
                        header_row.append("")
                    self.pdf.set_font(self.font, "B", 9)
                    self.pdf.set_fill_color(230, 230, 230)
                    hdr_h = self._calc_row_height(header_row, col_w, line_h)
                    y_start = self.pdf.get_y()
                    for j, cell in enumerate(header_row):
                        x = 10 + j * col_w
                        self.pdf.set_xy(x, y_start)
                        self.pdf.multi_cell(col_w, line_h, cell, border=1,
                                            fill=True, align="L")
                    self.pdf.set_y(y_start + hdr_h)
                    # Restore font for data row
                    self.pdf.set_font(self.font, "", 9)

            # Render the row: draw each cell at fixed position
            y_start = self.pdf.get_y()
            for j, cell in enumerate(row):
                x = 10 + j * col_w
                self.pdf.set_xy(x, y_start)
                self.pdf.multi_cell(col_w, line_h, cell, border=1,
                                    fill=is_header, align="L")

            # Advance Y to bottom of tallest cell
            self.pdf.set_y(y_start + row_h)

        self.pdf.ln(3)


def convert():
    with open(FINDINGS_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()

    html = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

    pdf = MarkdownPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    parser = MDParser(pdf)
    parser.feed(html)

    pdf.output(OUTPUT_PATH)
    print(f"PDF saved to {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    convert()
