import docx
import sys
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding='utf-8')

doc = docx.Document('Multimedia DB_Nhóm 12.docx')
for i, p in enumerate(doc.paragraphs):
    if 'oMath' in p._p.xml:
        root = ET.fromstring(p._p.xml)
        math_texts = [''.join(t.itertext()) for t in root.findall('.//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath')]
        print(f"P[{i}]: text='{p.text}' | math={math_texts}")
