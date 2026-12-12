import chromadb
from openai import OpenAI
import uuid
import json
from dotenv import load_dotenv, find_dotenv
from unstructured.staging.base import elements_from_dicts
from unstructured.chunking.title import chunk_by_title

load_dotenv(find_dotenv(), override=True)

def table_summarizer(table_text_as_html:str, context: str = "", page: int | None = None):
    """
    Summarizes a table given its HTML representation.
    """

    client = OpenAI()

    prompt = f"""Text just before the table (it may contain the table's title or units):
    <context>
    {context[-400:]}
    </context>

    <table page="{page}">
    {table_text_as_html}
    </table>

    Write the description in exactly this format:
    What it is: one plain sentence saying what this table shows and what it is used for
    (for example: "Apple's cash flow statement: cash coming in and going out from operating, investing and financing activities").
    Years and units: the fiscal years shown in the columns, and the units.
    Main items: the 8 to 10 most important row names, written out in full. Never write "and more".
    Also contains: any other notable items in the table, such as supplemental disclosures.
    Questions: five to eight short questions a reader might ask that this table answers,
    covering different parts of the table (top, middle and bottom).
    Do not copy numbers from the cells"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You write search descriptions for tables. Your description is stored in a search index. Later, people ask questions, and your text decides whether this table is found. Use only what appears in the table or the context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=500
    )

    summary = response.choices[0].message.content.strip()
    
    return summary

def dicts_to_elements_chunks(list_of_dict):
    """
    Converts a list of dictionaries to Unstructured elements and then chunks them by title.
    """

    elements = elements_from_dicts(list_of_dict)
    cleaned_elements_chunk = chunk_by_title(
        elements,
        multipage_sections = True,
        combine_text_under_n_chars = 500,
        max_characters = 1500
    )

    return cleaned_elements_chunk


def push_parent_child_raw(cleaned_elements_chunk):
    """
    Splits semantic chunks into sentence-level children, embeds the children, 
    and links them back to the full parent text.
    """
    try:
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        child_collection =  chroma_client.create_collection("Child_Collection")
    except Exception as e:
        print("Collection already exists. To create a new one, delete the existing collection.")
        

    open_ai = OpenAI()

    parent_store = {}

    c_ids = []
    c_documents = []
    c_metadatas = []
    c_embeddings = []

    previous_text = []

    for chunk in cleaned_elements_chunk:
        chunk = chunk.to_dict()
        parent_id = str(uuid.uuid4())

        if chunk["type"] in ("Table", "TableChunk"):
            parent_text = chunk["metadata"]["text_as_html"] or ""
            child_sentences = [table_summarizer(parent_text, previous_text[-1] if previous_text else "", chunk["metadata"]["page_number"])]
            child_type = "Table"
            parent_store[parent_id] = {
                "type": "Table",
                "text" : parent_text,
                "page_number" : chunk["metadata"]["page_number"] or 0,
                "file_name" : chunk["metadata"]["filename"] or "unknown"
            }
        
        else:
            parent_text = chunk["text"]
            previous_text.append(parent_text)
            child_sentences = parent_text.split(". ")
            child_type = "Text"

            parent_store[parent_id] = {
                "type": "Text",
                "text" : parent_text,
                "page_number" : chunk["metadata"]["page_number"] or 0,
                "file_name" : chunk["metadata"]["filename"] or "unknown"
            }

        for sentence in child_sentences:
            clean_sentence = sentence.strip()

            if len(clean_sentence) < 15:
                continue

            response = open_ai.embeddings.create(
                input=clean_sentence,
                model="text-embedding-3-small"
            )

            c_ids.append(str(uuid.uuid4()))
            c_documents.append(clean_sentence)
            c_metadatas.append({"parent_id" : parent_id, "child_type": child_type})
            c_embeddings.append(response.data[0].embedding)

    child_collection.add(
        ids=c_ids,
        documents=c_documents,
        metadatas=c_metadatas,
        embeddings=c_embeddings
    )

    with open ("parent_store.json", "w") as f:
        json.dump(parent_store, f, indent=4)

    return child_collection