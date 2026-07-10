"""Convert PAPER.md to PDF, reusing the same converter logic."""
import sys
import os

# Patch the paths before importing the converter module
import convert_to_pdf

convert_to_pdf.FINDINGS_PATH = "PAPER.md"
convert_to_pdf.OUTPUT_PATH = "PAPER.pdf"

if __name__ == "__main__":
    convert_to_pdf.convert()
