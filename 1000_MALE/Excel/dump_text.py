import docx
import sys

sys.stdout.reconfigure(encoding='utf-8')

doc = docx.Document('Multimedia DB_Nhóm 12.docx')
with open('report_full_text.txt', 'w', encoding='utf-8') as f:
    for i, p in enumerate(doc.paragraphs):
        f.write(f"[{i}] {p.text}\n")
print("Saved to report_full_text.txt")
