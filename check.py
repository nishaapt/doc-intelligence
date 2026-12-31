import pymupdf

doc = pymupdf.open("pythonBOOK.pdf")
low = []
for number, page in enumerate(doc, start=1):
    if len(page.get_text().strip()) < 100 and page.get_images():
        low.append(number)

print("Total pages:", len(doc))
print("Picture pages with very little text:", len(low))
print(low)
