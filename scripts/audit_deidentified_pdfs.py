"""
scripts/audit_deidentified_pdfs.py
Scans generated PDFs for any institutional, supervisor, department, or group identifiers.
"""

import pypdf

pdfs = [
    'Maridul_Walia_Hybrid_Threat_Analysis_Source_Code.pdf',
    'Maridul_Walia_Statement_of_Particulars_SoP.pdf',
    'Maridul_Walia_Statement_of_Further_Particulars_SoFP.pdf',
    'Maridul_Walia_Hybrid_Threat_Analysis_Final_Report.pdf'
]

keywords = [
    'Chitkara', 'CUIET', 'Preeti', 'Saini', 'G22B', 'Department of', 'Supervisor', 'chitkara.edu.in',
    'bachelor of engineering', 'irop', 'academic session', 'academic year 2026',
    '2310991897', '2310991932', '2310991854', '2310991880', 'Roll No', 'Roll Number'
]

print('=' * 75)
print('AUDITING GENERATED PDFS FOR FORBIDDEN IDENTIFIERS')
print('=' * 75)

total_violations = 0
for pdf in pdfs:
    reader = pypdf.PdfReader(pdf)
    print(f'\nScanning: {pdf} ({len(reader.pages)} pages)')
    pdf_violations = 0
    for page_idx, page in enumerate(reader.pages):
        txt = (page.extract_text() or '').lower()
        for kw in keywords:
            if kw.lower() in txt:
                print(f'  [VIOLATION] Page {page_idx+1}: Found \"{kw}\"')
                pdf_violations += 1
                total_violations += 1
    if pdf_violations == 0:
        print('  [PASSED] Zero forbidden identifiers found.')

print('\n' + '=' * 75)
print(f'AUDIT COMPLETE: Total Violations = {total_violations}')
print('=' * 75)

