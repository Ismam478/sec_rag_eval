from unstructured.partition.pdf import partition_pdf
from unstructured.cleaners.core import clean
from pathlib import Path


here = Path(__file__).parent
FILE_PATH = here.parent / "data" / "apple_10_k_file.pdf"

def load_document(file_path:str):
    """
    Loads a PDF document and returns a list of unstructured elements.
    """

    elements = partition_pdf(file_path, languages=["en"],
                            strategy="hi_res", 
                            infer_table_structure=True)

    cleaned_elements = []
    for element in elements:
        element = element.to_dict()

        if not element["type"] in ("UncategorizedText", "Header", "Footer"):
            element["text"] = clean(element["text"])
            cleaned_elements.append(element)

    return cleaned_elements

if __name__ == "__main__":
    cleaned_elements = load_document(FILE_PATH)

    for e in cleaned_elements:
        print("\n")
        print(e)




