import pymupdf

doc = pymupdf.open("pythonBOOK.pdf")
print("Total pages:", len(doc))

for number in range(min(10, len(doc))):
    print(f"--- Page {number + 1} ---")
    print(doc[number].get_text())
